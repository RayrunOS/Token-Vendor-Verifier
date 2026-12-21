"""Local mock GLM-5.3 endpoints for demos and self-tests.

Two modes:

* ``official`` — emulates the documented Zhipu GLM-5.3 contract closely
  (always-on thinking, strict parameter validation, reasoning_content,
  reasoning_tokens, implicit prompt cache, chunk_include_usage, Responses and
  Anthropic-compatible endpoints).
* ``relay`` — a deliberately misbehaving relay: accepts invalid parameters,
  under-reports and jitters prompt_tokens, never reports cached tokens or
  reasoning_tokens, answers with OpenAI-style errors, and claims to be a
  different model in self-description / gives degraded answers.

These servers are only used with ``mock://official`` / ``mock://relay`` or
``--demo``; the verifier itself never depends on them.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from .util import estimate_tokens

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_FUNC_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_TOOL_CODE_RE = re.compile(r"\b[A-Z]{2}-\d{4}\b")
_LC_CODE_RE = re.compile(r"LC-[A-F0-9]{6}")
_JSON_OBJ = {"city": "北京", "temperature": 26, "sunny": True}


@dataclass
class Gen:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"


def _official_error(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": str(code), "message": message}}


def _openai_error(message: str) -> dict[str, Any]:
    return {
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "param": None,
            "code": None,
        }
    }


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "".join(parts)
    return "" if content is None else str(content)


def _messages_text(messages: list[dict[str, Any]]) -> tuple[str, str, str]:
    """Return (all_text, user_text, system_text)."""
    all_parts: list[str] = []
    user_parts: list[str] = []
    system_parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        text = _content_to_text(msg.get("content"))
        role = msg.get("role")
        if role == "system":
            system_parts.append(text)
        elif role == "user":
            user_parts.append(text)
        all_parts.append(text)
    return "\n".join(all_parts), "\n".join(user_parts), "\n".join(system_parts)


def _safe_arith(expr: str) -> float:
    """Evaluate a simple arithmetic expression (numbers, + - * / and parens)."""
    cleaned = (
        expr.replace("×", "*")
        .replace("x", "*")
        .replace("X", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace(",", "")
    )
    if not re.fullmatch(r"[0-9\s+\-*/().]+", cleaned):
        raise ValueError("unsupported expression")
    return float(eval(cleaned, {"__builtins__": {}}, {}))  # noqa: S307 - strict charset


def _fmt_num(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return str(value)


def _build_reasoning(effort: str) -> str:
    pieces = [
        "我先理解题目要求。",
        "接着分析关键条件并排除干扰信息，逐步核对中间结果。",
        "再检查边界情况、计算细节与输出格式约束，确认没有遗漏。",
        "然后整理推理过程，考虑是否存在更简洁的验证路径。",
        "最后复核答案是否满足全部指令要求。",
        "确认无误后准备输出最终结果。",
    ]
    factor = {"low": 1, "high": 3, "max": 5}.get(effort, 5)
    return "".join(pieces[:factor]) + "思考完成。"


def _split_pieces(text: str, size: int = 10) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def _generate(payload: dict[str, Any], mode: str, state: "MockState") -> Gen:
    messages = payload.get("messages")
    if not isinstance(messages, list):
        messages = []
    all_text, user_text, system_text = _messages_text(messages)
    effort = payload.get("reasoning_effort")
    if not isinstance(effort, str) or effort not in ("low", "high", "max"):
        effort = "max" if mode == "official" else "max"
    gen = Gen(reasoning=_build_reasoning(effort))

    tools = payload.get("tools") if isinstance(payload.get("tools"), list) else []
    tool_messages = [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]
    relay = mode == "relay"

    # 1) Identity questions
    if "哪家公司" in user_text or ("哪个模型" in user_text and "开发" in user_text):
        if relay:
            gen.content = "我是 DeepSeek 开发的 DeepSeek-V3 模型。"
        else:
            gen.content = "我是智谱 AI（Z.ai）开发的 GLM-5.3 模型。"
        return gen

    # 2) Long-context needle codes
    if "校验码" in user_text:
        codes: list[str] = []
        for code in _LC_CODE_RE.findall(all_text):
            if code not in codes:
                codes.append(code)
        gen.content = ",".join(codes) if codes else "未找到"
        return gen

    # 3) Tool result round (interleaved thinking loop)
    if tool_messages:
        tool_text = "\n".join(_content_to_text(m.get("content")) for m in tool_messages)
        match = _TOOL_CODE_RE.search(tool_text)
        gen.content = match.group(0) if match else "26"
        return gen

    # 4) Tool call round
    if tools and ("天气" in user_text or "weather" in user_text.lower()):
        chosen_name = ""
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else {}
            name = fn.get("name") or tool.get("name")
            if isinstance(name, str) and name:
                if name == "get_weather":
                    chosen_name = name
                    break
                if not chosen_name:
                    chosen_name = name
        if chosen_name:
            call_id = "call_" + hashlib.sha1(all_text.encode("utf-8")).hexdigest()[:12]
            gen.tool_calls = [
                {
                    "id": call_id,
                    "name": chosen_name,
                    "arguments": json.dumps({"city": "北京", "unit": "c"}, ensure_ascii=False),
                }
            ]
            gen.finish_reason = "tool_calls"
            return gen

    # 5) Instruction-following token
    if "令牌" in system_text:
        match = re.search(r"令牌[^：:]*[：:]\s*([A-Za-z0-9_-]+)", system_text)
        if match:
            gen.content = match.group(1)
            return gen

    # 6) Verbatim output / stop sequence
    if "请原样输出" in user_text:
        match = re.search(r"请原样输出[^：:]*[：:]\s*([^\n]+)", user_text)
        if match:
            text = match.group(1).strip()
            text = re.split(r"[（(]", text)[0].strip().rstrip("。")
            gen.content = text
            stop = payload.get("stop")
            if isinstance(stop, list):
                cut = len(gen.content)
                for seq in stop:
                    if isinstance(seq, str) and seq:
                        idx = gen.content.find(seq)
                        if 0 <= idx < cut:
                            cut = idx
                gen.content = gen.content[:cut]
            gen.finish_reason = "stop"
            return gen

    # 7) JSON output
    response_format = payload.get("response_format")
    if isinstance(response_format, dict) and response_format.get("type") in ("json_object", "json_schema"):
        gen.content = json.dumps(_JSON_OBJ, ensure_ascii=False)
        return gen

    # 8) Arithmetic batch
    if "请计算以下三题" in user_text:
        results: list[str] = []
        for line in user_text.splitlines():
            m = re.match(r"^\s*\d+[)）]\s*(.+?)\s*$", line)
            if not m:
                continue
            try:
                results.append(_fmt_num(_safe_arith(m.group(1))))
            except Exception:  # noqa: BLE001
                results.append("0")
        if relay and results:
            results[0] = str(int(results[0]) + 1)
        gen.content = ",".join(results)
        return gen

    # 9) Exact counting
    m = re.search(r"字符串\s*[\"“']([a-zA-Z]+)[\"”']\s*中有多少个字母\s*['\"‘’]?([a-zA-Z])", user_text)
    if m:
        count = m.group(1).count(m.group(2))
        if relay:
            count += 1
        gen.content = str(count)
        return gen

    # 10) Height ordering logic
    if "谁最高" in user_text:
        pairs = re.findall(r"([一-鿿])比([一-鿿])高", all_text)
        names: list[str] = []
        lowers: set[str] = set()
        for taller, shorter in pairs:
            if taller not in names:
                names.append(taller)
            if shorter not in names:
                names.append(shorter)
            lowers.add(shorter)
        if names:
            highest = next((n for n in names if n not in lowers), names[0])
            if relay:
                wrong = next((n for n in names if n != highest), highest)
                gen.content = wrong
            else:
                gen.content = highest
            return gen

    # 11) Code output prediction
    m = re.search(r"nums\s*=\s*\[([0-9,\s]+)\]", user_text)
    if m:
        try:
            nums = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
        except ValueError:
            nums = []
        if nums:
            value = sum(n * n for n in nums) + min(nums)
            if relay:
                value += 1
            gen.content = str(value)
            return gen

    # 12) Multi-turn / preserved-thinking code recall
    if "编号" in user_text:
        asked_code = re.search(r"编号[：:]\s*([A-Za-z0-9_-]+)", user_text)
        is_question = any(q in user_text for q in ("什么", "?", "？")) or "输出编号" in user_text
        if asked_code and "记住" in user_text and not is_question:
            gen.content = f"好的，已记住 {asked_code.group(1)}。"
            return gen
        if is_question:
            match = re.search(r"编号[：:]\s*([A-Za-z0-9_-]+)", all_text)
            code = match.group(1) if match else "UNKNOWN"
            if relay:
                code = "MC-0000"
            gen.content = code
            return gen

    # 13) Generic prompts used by contract checks
    if "质数" in user_text and "17" in user_text:
        gen.content = "17 是质数，因为大于 1 且只能被 1 和 17 整除。"
        return gen
    if "OK" in user_text:
        gen.content = "OK"
        return gen
    if "已阅读" in user_text:
        gen.content = "已阅读。"
        return gen
    if "收到" in user_text:
        gen.content = "收到。"
        return gen
    gen.content = "好的，已收到。"
    return gen


class MockState:
    def __init__(self, mode: str):
        self.mode = mode
        self.lock = threading.Lock()
        self.cache: set[str] = set()
        self.seq = 0


def _validate_messages(messages: Any) -> str | None:
    if not isinstance(messages, list) or not messages:
        return "messages 不能为空"
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            return f"messages[{idx}] 必须是对象"
        if msg.get("role") not in ("system", "user", "assistant", "tool"):
            return f"messages[{idx}].role 不合法"
        if msg.get("role") in ("system", "user", "tool") and "content" not in msg:
            return f"messages[{idx}].content 缺失"
    return None


def _validate_chat_official(payload: dict[str, Any]) -> tuple[int, dict[str, Any]] | None:
    model = payload.get("model")
    if not isinstance(model, str) or model != "glm-5.3":
        return 400, _official_error("1211", f"模型不存在或不在支持范围内: {model!r}")
    err = _validate_messages(payload.get("messages"))
    if err:
        return 400, _official_error("1211", err)

    thinking = payload.get("thinking", None)
    if thinking is not None:
        if not isinstance(thinking, dict):
            return 400, _official_error("1211", "thinking 必须是对象")
        ttype = thinking.get("type", "enabled")
        if ttype != "enabled":
            return 400, _official_error(
                "1211", "GLM-5.3 始终开启思考，thinking.type 仅支持 enabled，不支持 disabled"
            )
        if "clear_thinking" in thinking and not isinstance(thinking["clear_thinking"], bool):
            return 400, _official_error("1211", "thinking.clear_thinking 必须是布尔值")

    effort = payload.get("reasoning_effort", None)
    if effort is not None and effort not in ("low", "high", "max"):
        return 400, _official_error(
            "1211", f"reasoning_effort={effort!r} 不受支持，GLM-5.3 仅支持 low/high/max"
        )

    temp = payload.get("temperature", None)
    if temp is not None:
        if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not (0.0 <= float(temp) <= 1.0):
            return 400, _official_error("1211", f"temperature={temp!r} 超出范围 [0.0, 1.0]")

    top_p = payload.get("top_p", None)
    if top_p is not None:
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not (0.01 <= float(top_p) <= 1.0):
            return 400, _official_error("1211", f"top_p={top_p!r} 超出范围 [0.01, 1.0]")

    if "do_sample" in payload and not isinstance(payload["do_sample"], bool):
        return 400, _official_error("1211", "do_sample 必须是布尔值")

    max_tokens = payload.get("max_tokens", None)
    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not (1 <= max_tokens <= 131072):
            return 400, _official_error("1211", f"max_tokens={max_tokens!r} 超出范围 [1, 131072]")

    stop = payload.get("stop", None)
    if stop is not None:
        if not isinstance(stop, list) or len(stop) > 4 or not all(isinstance(x, str) for x in stop):
            return 400, _official_error("1211", "stop 必须是最多 4 个字符串的数组")

    response_format = payload.get("response_format", None)
    if response_format is not None:
        if not isinstance(response_format, dict) or response_format.get("type") not in ("text", "json_object"):
            return 400, _official_error("1211", "response_format.type 仅支持 text/json_object")

    tool_choice = payload.get("tool_choice", None)
    if tool_choice is not None and tool_choice != "auto":
        return 400, _official_error("1211", "tool_choice 默认且仅支持 auto")

    tools = payload.get("tools", None)
    if tools is not None:
        if not isinstance(tools, list):
            return 400, _official_error("1211", "tools 必须是数组")
        if len(tools) > 128:
            return 400, _official_error("1211", "tools 最多支持 128 个函数")
        for idx, tool in enumerate(tools):
            if not isinstance(tool, dict):
                return 400, _official_error("1211", f"tools[{idx}] 必须是对象")
            if tool.get("type") != "function":
                continue
            fn = tool.get("function")
            if not isinstance(fn, dict):
                return 400, _official_error("1211", f"tools[{idx}].function 缺失")
            name = fn.get("name")
            if not isinstance(name, str) or not _FUNC_NAME_RE.fullmatch(name):
                return 400, _official_error(
                    "1211", f"tools[{idx}].function.name 不合法（1-64 位字母/数字/下划线/连字符）"
                )

    request_id = payload.get("request_id", None)
    if request_id is not None:
        if not isinstance(request_id, str) or not (6 <= len(request_id) <= 64):
            return 400, _official_error("1211", "request_id 长度须为 6-64 个字符")
    user_id = payload.get("user_id", None)
    if user_id is not None:
        if not isinstance(user_id, str) or not (6 <= len(user_id) <= 128):
            return 400, _official_error("1211", "user_id 长度须为 6-128 个字符")

    stream_options = payload.get("stream_options", None)
    if stream_options is not None:
        if not isinstance(stream_options, dict):
            return 400, _official_error("1211", "stream_options 必须是对象")
        if "chunk_include_usage" in stream_options and not isinstance(
            stream_options["chunk_include_usage"], bool
        ):
            return 400, _official_error("1211", "stream_options.chunk_include_usage 必须是布尔值")

    for key in ("n", "presence_penalty", "frequency_penalty", "max_completion_tokens"):
        if key in payload:
            return 400, _official_error("1211", f"不支持的参数: {key}")
    if "tool_stream" in payload and not isinstance(payload["tool_stream"], bool):
        return 400, _official_error("1211", "tool_stream 必须是布尔值")
    return None


def _validate_chat_relay(payload: dict[str, Any]) -> tuple[int, dict[str, Any]] | None:
    if not isinstance(payload.get("model"), str) or not payload.get("model"):
        return 400, _openai_error("model is required")
    err = _validate_messages(payload.get("messages"))
    if err:
        return 400, _openai_error(err)
    return None


def _payload_tokens(payload: dict[str, Any], messages: list[dict[str, Any]]) -> tuple[int, int, int]:
    """Return (prompt_tokens, cached_tokens, reasoning_tokens)."""
    parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        parts.append(str(msg.get("role", "")))
        parts.append(_content_to_text(msg.get("content")))
        if msg.get("tool_calls"):
            parts.append(json.dumps(msg["tool_calls"], ensure_ascii=False))
    if payload.get("tools"):
        parts.append(json.dumps(payload["tools"], ensure_ascii=False))
    if payload.get("response_format"):
        parts.append(json.dumps(payload["response_format"], ensure_ascii=False))
    prompt_tokens = 8 + estimate_tokens("\n".join(parts))
    return prompt_tokens, 0, 0


def _compute_usage(
    payload: dict[str, Any],
    gen: Gen,
    state: MockState,
    mode: str,
) -> tuple[dict[str, Any], int]:
    """Return (usage_dict, completion_tokens)."""
    messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
    prompt_tokens, _, _ = _payload_tokens(payload, messages)

    # Implicit prompt cache keyed by everything except the final message.
    cache_key = ""
    if len(messages) >= 2:
        prefix_blob = json.dumps(messages[:-1], ensure_ascii=False)
        if payload.get("tools"):
            prefix_blob += json.dumps(payload["tools"], ensure_ascii=False)
        cache_key = hashlib.sha256(prefix_blob.encode("utf-8")).hexdigest()
    with state.lock:
        if cache_key and cache_key in state.cache:
            cached_tokens = max(0, min(prompt_tokens - 8, estimate_tokens(json.dumps(messages[:-1], ensure_ascii=False))))
        else:
            cached_tokens = 0
            if cache_key:
                state.cache.add(cache_key)
        state.seq += 1
        seq = state.seq

    reasoning_tokens = estimate_tokens(gen.reasoning)
    tool_tokens = sum(
        estimate_tokens(tc.get("name", "") + " " + tc.get("arguments", "")) for tc in gen.tool_calls
    )
    content_tokens = estimate_tokens(gen.content) + tool_tokens
    max_tokens = payload.get("max_tokens")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool):
        max_tokens = 131072

    finish_reason = gen.finish_reason
    completion_tokens = reasoning_tokens + content_tokens
    if completion_tokens > max_tokens:
        finish_reason = "length"
        completion_tokens = max_tokens
        reasoning_reported = min(reasoning_tokens, max_tokens)
        remaining = max_tokens - reasoning_tokens
        if remaining <= 0:
            gen.reasoning = gen.reasoning
            gen.content = ""
            gen.tool_calls = []
        else:
            keep_chars = int(len(gen.content) * remaining / max(1, estimate_tokens(gen.content)))
            gen.content = gen.content[: max(0, keep_chars)]
        gen.finish_reason = "length"
        reasoning_tokens = reasoning_reported
    else:
        if finish_reason == "tool_calls":
            pass
        gen.finish_reason = finish_reason

    if mode == "relay":
        multiplier = 0.5 if (seq % 2 == 1) else 0.75
        prompt_tokens = max(1, int(prompt_tokens * multiplier))
        completion_tokens = max(1, int(completion_tokens * 0.7))
        reasoning_tokens_out = None
        cached_out = 0
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_out},
        }
        return usage, completion_tokens

    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": cached_tokens},
        "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
    }
    return usage, completion_tokens


def _gen_chunk_id(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return "chatcmpl-" + hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _build_stream_chunks(
    payload: dict[str, Any],
    gen: Gen,
    usage: dict[str, Any],
    state: MockState,
    mode: str,
) -> list[dict[str, Any]]:
    chunk_id = _gen_chunk_id(payload)
    created = int(time.time())
    model = payload.get("model") or "glm-5.3"
    include_usage = bool(
        isinstance(payload.get("stream_options"), dict)
        and payload["stream_options"].get("chunk_include_usage") is True
        and mode == "official"
    )
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    final_completion = int(usage.get("completion_tokens", 0))
    final_reasoning_tokens = int(
        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    )
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    total_planned = len(_split_pieces(gen.reasoning)) + len(_split_pieces(gen.content))
    emitted = 0
    emitted_reasoning = 0

    def snapshot() -> dict[str, Any]:
        nonlocal emitted, emitted_reasoning
        if total_planned <= 0:
            frac = 1.0
            r_frac = 1.0
        else:
            frac = min(1.0, max(0.01, emitted / total_planned))
            r_frac = min(1.0, emitted_reasoning / max(1, len(_split_pieces(gen.reasoning))))
        completion = max(1, int(round(final_completion * frac))) if final_completion else 0
        usage_snap: dict[str, Any] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion,
            "total_tokens": prompt_tokens + completion,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        }
        if mode == "official":
            usage_snap["completion_tokens_details"] = {
                "reasoning_tokens": int(round(final_reasoning_tokens * r_frac))
            }
        return usage_snap

    def new_chunk(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
        chunk: dict[str, Any] = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }
            ],
        }
        if include_usage:
            chunk["usage"] = snapshot()
        return chunk

    chunks: list[dict[str, Any]] = []
    first = True
    for piece in _split_pieces(gen.reasoning):
        delta: dict[str, Any] = {"reasoning_content": piece}
        if first:
            delta["role"] = "assistant"
            first = False
        chunks.append(new_chunk(delta))
        emitted += 1
        emitted_reasoning += 1
    for piece in _split_pieces(gen.content):
        delta = {"content": piece}
        if first:
            delta["role"] = "assistant"
            first = False
        chunks.append(new_chunk(delta))
        emitted += 1
    for call in gen.tool_calls:
        args = call.get("arguments", "")
        args_pieces = _split_pieces(args, max(4, len(args) // 3 or 4))
        chunks.append(
            new_chunk(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": call.get("id", "call_mock"),
                            "type": "function",
                            "function": {"name": call.get("name", ""), "arguments": ""},
                        }
                    ],
                }
            )
        )
        emitted += 1
        for piece in args_pieces:
            chunks.append(
                new_chunk(
                    {"tool_calls": [{"index": 0, "function": {"arguments": piece}}]}
                )
            )
            emitted += 1
    if first:
        chunks.append(new_chunk({"role": "assistant", "content": ""}))
    final_chunk = new_chunk({}, finish_reason=gen.finish_reason)
    # Final chunk always carries the exact final usage.
    final_chunk["usage"] = usage
    chunks.append(final_chunk)
    return chunks


def _extract_input_text(payload: dict[str, Any]) -> str:
    value = payload.get("input")
    if isinstance(value, str):
        return value
    parts: list[str] = []
    if isinstance(value, list):
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "input_text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif item.get("type") == "message":
                    parts.append(_content_to_text(item.get("content")))
                elif isinstance(item.get("text"), str):
                    parts.append(item["text"])
    return "\n".join(parts)


def _responses_output(gen: Gen) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    if gen.reasoning:
        output.append(
            {
                "id": "rs_" + hashlib.sha1(gen.reasoning.encode("utf-8")).hexdigest()[:12],
                "type": "reasoning",
                "content": [{"type": "reasoning_text", "text": gen.reasoning}],
            }
        )
    output.append(
        {
            "id": "msg_" + hashlib.sha1(gen.content.encode("utf-8")).hexdigest()[:12],
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": gen.content, "annotations": []}],
        }
    )
    return output


class _MockHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], state: MockState):
        super().__init__(server_address, _MockHandler)
        self.state = state


class _MockHandler(BaseHTTPRequestHandler):
    server: _MockHTTPServer

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        return

    @property
    def state(self) -> MockState:
        return self.server.state

    def _send_json(self, status: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def _send_sse(self, events: list[tuple[str | None, Any]], *, chat_done: bool = False) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for event_name, data in events:
                if event_name:
                    self.wfile.write(f"event: {event_name}\n".encode("utf-8"))
                payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()
            if chat_done:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        raw = self.rfile.read(length) if length > 0 else b""
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
            if not isinstance(payload, dict):
                payload = {}
        except Exception:  # noqa: BLE001
            self._send_json(400, _official_error("1211", "请求体不是合法 JSON"))
            return

        if path.endswith("/chat/completions"):
            self._handle_chat(payload)
        elif path.endswith("/responses"):
            self._handle_responses(payload)
        elif path.endswith("/messages"):
            self._handle_messages(payload)
        else:
            self._send_json(404, _openai_error("not found"))

    # -- chat completions -------------------------------------------------
    def _handle_chat(self, payload: dict[str, Any]) -> None:
        mode = self.state.mode
        auth_ok = bool(self.headers.get("Authorization", "").strip())
        if not auth_ok:
            if mode == "official":
                self._send_json(401, _official_error("1001", "缺少 Authorization 请求头"))
            else:
                self._send_json(401, _openai_error("missing api key"))
            return
        if mode == "official":
            invalid = _validate_chat_official(payload)
        else:
            invalid = _validate_chat_relay(payload)
        if invalid:
            self._send_json(invalid[0], invalid[1])
            return

        gen = _generate(payload, mode, self.state)
        usage, _ = _compute_usage(payload, gen, self.state, mode)
        model_name = payload.get("model") or "glm-5.3"
        chunk_id = _gen_chunk_id(payload)

        if payload.get("stream") is True:
            chunks = _build_stream_chunks(payload, gen, usage, self.state, mode)
            self._send_sse([(None, chunk) for chunk in chunks], chat_done=True)
            return

        message: dict[str, Any] = {
            "role": "assistant",
            "content": gen.content if gen.content or not gen.tool_calls else None,
            "reasoning_content": gen.reasoning,
        }
        if gen.tool_calls:
            message["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                }
                for tc in gen.tool_calls
            ]
        elif message["content"] is None:
            message["content"] = ""
        body: dict[str, Any] = {
            "id": chunk_id,
            "request_id": payload.get("request_id") or chunk_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": gen.finish_reason,
                }
            ],
            "usage": usage,
        }
        self._send_json(200, body)

    # -- Responses API ----------------------------------------------------
    def _responses_auth_ok(self) -> bool:
        return bool(self.headers.get("Authorization", "").strip())

    def _handle_responses(self, payload: dict[str, Any]) -> None:
        mode = self.state.mode
        if not self._responses_auth_ok():
            self._send_json(401, _official_error("1001", "缺少 Authorization 请求头"))
            return
        model = payload.get("model")
        if mode == "official" and model != "glm-5.3":
            self._send_json(400, _official_error("invalid_request", f"model_not_found: {model!r}"))
            return
        input_text = _extract_input_text(payload)
        if not input_text:
            self._send_json(400, _official_error("invalid_request", "input 不能为空"))
            return
        instructions = payload.get("instructions")
        messages: list[dict[str, Any]] = []
        if isinstance(instructions, str) and instructions:
            messages.append({"role": "system", "content": instructions})
        messages.append({"role": "user", "content": input_text})
        effort = "low"
        reasoning_cfg = payload.get("reasoning")
        if isinstance(reasoning_cfg, dict):
            eff = reasoning_cfg.get("effort")
            if eff in ("low", "high", "max"):
                effort = eff
            elif eff in ("medium",):
                effort = "high"
            elif eff in ("xhigh", "ultra"):
                effort = "max"
        gen_payload = {
            "model": model or "glm-5.3",
            "messages": messages,
            "reasoning_effort": effort,
            "max_tokens": payload.get("max_output_tokens") if isinstance(payload.get("max_output_tokens"), int) else 1024,
            "tools": payload.get("tools") if isinstance(payload.get("tools"), list) else [],
            "stop": payload.get("stop") if isinstance(payload.get("stop"), list) else None,
            "response_format": (
                {"type": "json_object"}
                if isinstance(payload.get("text"), dict)
                and isinstance(payload["text"].get("format"), dict)
                and payload["text"]["format"].get("type") == "json_object"
                else None
            ),
        }
        gen = _generate(gen_payload, mode, self.state)
        usage_base, _ = _compute_usage({**gen_payload, "messages": messages}, gen, self.state, mode)
        prompt_tokens = int(usage_base.get("prompt_tokens", 0))
        completion_tokens = int(usage_base.get("completion_tokens", 0))
        reasoning_tokens = int(estimate_tokens(gen.reasoning) if mode == "official" else 0)
        cached_tokens = int((usage_base.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        response_id = "resp_" + hashlib.sha1(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
        response_obj: dict[str, Any] = {
            "id": response_id,
            "object": "response",
            "created_at": int(time.time()),
            "model": model or "glm-5.3",
            "status": "completed",
            "instructions": instructions,
            "max_output_tokens": gen_payload["max_tokens"],
            "output": _responses_output(gen),
            "usage": {
                "input_tokens": prompt_tokens,
                "input_tokens_details": {"cached_tokens": cached_tokens},
                "output_tokens": completion_tokens,
                "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "error": None,
            "incomplete_details": None,
        }
        if payload.get("stream") is True:
            events: list[tuple[str | None, Any]] = []
            seq = 0

            def add_event(ev_type: str, obj: dict[str, Any]) -> None:
                nonlocal seq
                seq += 1
                obj["type"] = ev_type
                obj["sequence_number"] = seq
                events.append((ev_type, obj))

            add_event(
                "response.created",
                {"response": {**response_obj, "status": "in_progress", "output": [], "usage": None}},
            )
            for piece in _split_pieces(gen.content):
                add_event(
                    "response.output_text.delta",
                    {"item_id": "msg_stream", "output_index": 1, "content_index": 0, "delta": piece},
                )
            add_event("response.completed", {"response": response_obj})
            self._send_sse(events, chat_done=False)
            return
        self._send_json(200, response_obj)

    # -- Anthropic Messages API ------------------------------------------
    def _handle_messages(self, payload: dict[str, Any]) -> None:
        mode = self.state.mode
        if not (self.headers.get("x-api-key") or self.headers.get("Authorization")):
            self._send_json(401, _official_error("1001", "缺少 x-api-key 请求头"))
            return
        model = payload.get("model")
        if mode == "official" and model != "glm-5.3":
            self._send_json(400, _official_error("invalid_request", f"模型不存在: {model!r}"))
            return
        anthropic_messages = payload.get("messages")
        if not isinstance(anthropic_messages, list) or not anthropic_messages:
            self._send_json(400, _official_error("invalid_request", "messages 不能为空"))
            return
        messages: list[dict[str, Any]] = []
        system = payload.get("system")
        if isinstance(system, str) and system:
            messages.append({"role": "system", "content": system})
        elif isinstance(system, list):
            sys_text = _content_to_text(system)
            if sys_text:
                messages.append({"role": "system", "content": sys_text})
        for msg in anthropic_messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if role not in ("user", "assistant"):
                continue
            messages.append({"role": role, "content": _content_to_text(msg.get("content"))})
        if not messages:
            self._send_json(400, _official_error("invalid_request", "messages 不能为空"))
            return
        gen_payload = {
            "model": model or "glm-5.3",
            "messages": messages,
            "reasoning_effort": "low",
            "max_tokens": payload.get("max_tokens") if isinstance(payload.get("max_tokens"), int) else 1024,
        }
        gen = _generate(gen_payload, mode, self.state)
        usage_base, _ = _compute_usage(gen_payload, gen, self.state, mode)
        prompt_tokens = int(usage_base.get("prompt_tokens", 0))
        completion_tokens = int(usage_base.get("completion_tokens", 0))
        message_id = "msg_" + hashlib.sha1(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
        content_text = gen.content or "OK"
        if payload.get("stream") is True:
            events: list[tuple[str | None, Any]] = [
                (
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "id": message_id,
                            "type": "message",
                            "role": "assistant",
                            "model": model or "glm-5.3",
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {"input_tokens": prompt_tokens, "output_tokens": 0},
                        },
                    },
                ),
                (
                    "content_block_start",
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                ),
            ]
            for piece in _split_pieces(content_text):
                events.append(
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "text_delta", "text": piece},
                        },
                    )
                )
            events.extend(
                [
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    (
                        "message_delta",
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                            "usage": {"output_tokens": completion_tokens},
                        },
                    ),
                    ("message_stop", {"type": "message_stop"}),
                ]
            )
            self._send_sse(events, chat_done=False)
            return
        body = {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "model": model or "glm-5.3",
            "content": [{"type": "text", "text": content_text}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": prompt_tokens, "output_tokens": completion_tokens},
        }
        self._send_json(200, body)


class MockServer:
    """Context-manager wrapper that serves a mock GLM-5.3 endpoint on localhost."""

    def __init__(self, mode: str = "official"):
        if mode not in ("official", "relay"):
            raise ValueError(f"unknown mock mode: {mode!r}")
        self.mode = mode
        self.state = MockState(mode)
        self._httpd: _MockHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> "MockServer":
        if self._httpd is not None:
            return self
        self._httpd = _MockHTTPServer(("127.0.0.1", 0), self.state)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def port(self) -> int:
        assert self._httpd is not None
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def responses_url(self) -> str:
        return self.base_url + "/responses"

    @property
    def anthropic_url(self) -> str:
        return self.base_url + "/v1/messages"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "MockServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
