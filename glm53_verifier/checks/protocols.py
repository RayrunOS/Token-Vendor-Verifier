"""OpenAI Responses API and Anthropic Messages compatibility probes."""

from __future__ import annotations

from typing import Any

from ..client import HttpResult
from ..util import truncate
from .base import (
    CheckContext,
    CheckSpec,
    Outcome,
    fail,
    ok,
    skip,
    warn,
)

GROUP = "protocols"


def _unavailable(ctx: CheckContext, r: HttpResult, name: str) -> Outcome | None:
    if r.transport_error:
        return fail(f"{name} 探测失败：{truncate(r.transport_error, 160)}")
    if r.status in (404, 405, 501):
        msg = f"{name} 端点不可用（HTTP {r.status}，{r.url}）"
        if ctx.settings.get("strict_protocols"):
            return fail(msg + "（--strict-protocols 要求实现）")
        return skip(msg + "；未启用 --strict-protocols，已跳过")
    return None


def _base_evidence(r: HttpResult) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "http": r.status,
        "url": r.url,
        "latency_ms": round(r.latency_ms, 1),
        "error": truncate(r.text, 200) if not (200 <= r.status < 300) else None,
    }
    if r.events:
        ev["event_types"] = [
            ev_json.get("type")
            for ev in r.events
            for ev_json in [ev.json]
            if isinstance(ev_json, dict)
        ][:20]
        ev["sse_done"] = r.sse_done
    if isinstance(r.json_body, dict):
        ev["body_preview"] = truncate(str(r.json_body), 400)
    return ev


def check_responses_basic(ctx: CheckContext) -> Outcome:
    payload = {
        "model": ctx.model,
        "input": "请只回复 OK。",
        "max_output_tokens": 256,
        "reasoning": {"effort": "low"},
    }
    r = ctx.client.post_raw(
        ctx.client.responses_url, payload, auth="bearer", stream=False, timeout=ctx.client.timeout
    )
    unavailable = _unavailable(ctx, r, "Responses API")
    if unavailable is not None:
        return unavailable
    if r.status != 200:
        return fail(
            f"Responses API 返回 HTTP {r.status}：{truncate(r.text, 200)}",
            evidence=_base_evidence(r),
        )
    body = r.json_body
    if not isinstance(body, dict):
        return fail("Responses API 响应不是 JSON 对象", evidence=_base_evidence(r))
    issues: list[str] = []
    soft: list[str] = []
    if body.get("object") != "response":
        issues.append(f'object={body.get("object")!r}（预期 "response"）')
    if body.get("status") != "completed":
        issues.append(f'status={body.get("status")!r}（预期 "completed"）')
    model = body.get("model")
    if isinstance(model, str) and model and not (model == ctx.model or "glm" in model.lower()):
        issues.append(f"model={model!r} 与 GLM-5.3 不符")
    output = body.get("output")
    text_parts: list[str] = []
    if not isinstance(output, list) or not output:
        issues.append("output 缺失或为空")
    else:
        for item in output:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "message":
                content = item.get("content")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            text_parts.append(part["text"])
    text = "".join(text_parts)
    if not text.strip():
        issues.append("output 中没有非空文本内容")
    usage = body.get("usage")
    if not isinstance(usage, dict):
        issues.append("usage 缺失")
    else:
        it = usage.get("input_tokens")
        ot = usage.get("output_tokens")
        if not isinstance(it, int) or isinstance(it, bool) or it <= 0:
            issues.append(f"usage.input_tokens 非法: {it!r}")
        if not isinstance(ot, int) or isinstance(ot, bool) or ot <= 0:
            issues.append(f"usage.output_tokens 非法: {ot!r}")
        total = usage.get("total_tokens")
        if isinstance(total, int) and isinstance(it, int) and isinstance(ot, int) and total != it + ot:
            soft.append("usage.total_tokens != input_tokens + output_tokens")
    evidence = {
        **_base_evidence(r),
        "id": body.get("id"),
        "object": body.get("object"),
        "status": body.get("status"),
        "model": model,
        "content": truncate(text, 200),
        "usage": usage if isinstance(usage, dict) else None,
        "issues": issues + soft,
    }
    if issues:
        return fail("Responses API 基本响应不符合规范：" + "；".join(issues[:4]), evidence=evidence)
    if soft:
        return warn("Responses API 基本响应合规，但存在偏差：" + "；".join(soft), evidence=evidence)
    return ok("Responses API 基本请求成功，object/status/output/usage 均合规", evidence=evidence)


def check_responses_stream(ctx: CheckContext) -> Outcome:
    payload = {
        "model": ctx.model,
        "input": "请只回复 OK。",
        "stream": True,
        "max_output_tokens": 256,
        "reasoning": {"effort": "low"},
    }
    r = ctx.client.post_raw(
        ctx.client.responses_url, payload, auth="bearer", stream=True, timeout=ctx.client.timeout
    )
    unavailable = _unavailable(ctx, r, "Responses API（流式）")
    if unavailable is not None:
        return unavailable
    if r.status != 200:
        return fail(
            f"Responses 流式请求返回 HTTP {r.status}：{truncate(r.text, 200)}",
            evidence=_base_evidence(r),
        )
    if r.parse_errors:
        return fail("Responses SSE 解析错误：" + "; ".join(r.parse_errors[:3]), evidence=_base_evidence(r))
    events = [ev.json for ev in r.events if isinstance(ev.json, dict)]
    types = [ev.get("type") for ev in events]
    hard: list[str] = []
    soft: list[str] = []
    if "response.completed" not in types:
        hard.append("缺少 response.completed 事件")
    deltas: list[str] = []
    for ev in events:
        if ev.get("type") == "response.output_text.delta" and isinstance(ev.get("delta"), str):
            deltas.append(ev["delta"])
    text = "".join(deltas)
    completed: dict[str, Any] | None = None
    for ev in events:
        if ev.get("type") == "response.completed" and isinstance(ev.get("response"), dict):
            completed = ev["response"]
            break
    if completed is not None:
        if not text:
            for item in completed.get("output") or []:
                if isinstance(item, dict) and item.get("type") == "message":
                    for part in item.get("content") or []:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            text += part["text"]
        usage = completed.get("usage")
        if not isinstance(usage, dict) or not isinstance(usage.get("input_tokens"), int) or not isinstance(
            usage.get("output_tokens"), int
        ):
            hard.append("response.completed 缺少完整 usage")
    if not text.strip():
        hard.append("流中没有非空文本增量/输出")
    if r.sse_done:
        soft.append("发送了 data: [DONE]（智谱文档说明 Responses 流式结束不发送 [DONE]）")
    evidence = {
        **_base_evidence(r),
        "event_types": types[:20],
        "content": truncate(text, 200),
    }
    if hard:
        return fail("Responses 流式响应不符合规范：" + "；".join(hard[:3]), evidence=evidence)
    if soft:
        return warn("Responses 流式响应合规，但存在偏差：" + "；".join(soft), evidence=evidence)
    return ok(f"Responses 流式事件合规（{len(events)} 个事件，含 response.completed）", evidence=evidence)


def check_messages_basic(ctx: CheckContext) -> Outcome:
    payload = {
        "model": ctx.model,
        "max_tokens": 256,
        "messages": [{"role": "user", "content": "请只回复 OK。"}],
    }
    r = ctx.client.post_raw(
        ctx.client.anthropic_url, payload, auth="anthropic", stream=False, timeout=ctx.client.timeout
    )
    unavailable = _unavailable(ctx, r, "Anthropic Messages API")
    if unavailable is not None:
        return unavailable
    if r.status != 200:
        return fail(
            f"Anthropic Messages API 返回 HTTP {r.status}：{truncate(r.text, 200)}",
            evidence=_base_evidence(r),
        )
    body = r.json_body
    if not isinstance(body, dict):
        return fail("Messages API 响应不是 JSON 对象", evidence=_base_evidence(r))
    issues: list[str] = []
    if body.get("type") != "message":
        issues.append(f'type={body.get("type")!r}（预期 "message"）')
    if body.get("role") != "assistant":
        issues.append(f'role={body.get("role")!r}（预期 "assistant"）')
    model = body.get("model")
    if isinstance(model, str) and model and not (model == ctx.model or "glm" in model.lower()):
        issues.append(f"model={model!r} 与 GLM-5.3 不符")
    text_parts: list[str] = []
    content = body.get("content")
    if not isinstance(content, list):
        issues.append("content 不是数组")
    else:
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
    text = "".join(text_parts)
    if not text.strip():
        issues.append("content 中没有非空文本块")
    usage = body.get("usage")
    if not isinstance(usage, dict):
        issues.append("usage 缺失")
    else:
        it, ot = usage.get("input_tokens"), usage.get("output_tokens")
        if not isinstance(it, int) or isinstance(it, bool) or it <= 0:
            issues.append(f"usage.input_tokens 非法: {it!r}")
        if not isinstance(ot, int) or isinstance(ot, bool) or ot <= 0:
            issues.append(f"usage.output_tokens 非法: {ot!r}")
    evidence = {
        **_base_evidence(r),
        "id": body.get("id"),
        "type": body.get("type"),
        "role": body.get("role"),
        "model": model,
        "stop_reason": body.get("stop_reason"),
        "content": truncate(text, 200),
        "usage": usage if isinstance(usage, dict) else None,
        "issues": issues,
    }
    if issues:
        return fail("Anthropic Messages API 响应不符合规范：" + "；".join(issues[:4]), evidence=evidence)
    return ok("Anthropic Messages API 基本请求成功，type/content/usage 均合规", evidence=evidence)


def check_messages_stream(ctx: CheckContext) -> Outcome:
    payload = {
        "model": ctx.model,
        "max_tokens": 256,
        "stream": True,
        "messages": [{"role": "user", "content": "请只回复 OK。"}],
    }
    r = ctx.client.post_raw(
        ctx.client.anthropic_url, payload, auth="anthropic", stream=True, timeout=ctx.client.timeout
    )
    unavailable = _unavailable(ctx, r, "Anthropic Messages API（流式）")
    if unavailable is not None:
        return unavailable
    if r.status != 200:
        return fail(
            f"Messages 流式请求返回 HTTP {r.status}：{truncate(r.text, 200)}",
            evidence=_base_evidence(r),
        )
    if r.parse_errors:
        return fail("Messages SSE 解析错误：" + "; ".join(r.parse_errors[:3]), evidence=_base_evidence(r))
    events = [ev.json for ev in r.events if isinstance(ev.json, dict)]
    types = [ev.get("type") for ev in events]
    hard: list[str] = []
    soft: list[str] = []
    for required in ("message_start", "content_block_delta", "message_stop"):
        if required not in types:
            hard.append(f"缺少 {required} 事件")
    text_parts: list[str] = []
    for ev in events:
        if ev.get("type") == "content_block_delta":
            delta = ev.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("text"), str):
                text_parts.append(delta["text"])
    text = "".join(text_parts)
    if not text.strip():
        hard.append("流中没有非空文本增量")
    saw_input = False
    saw_output = False
    for ev in events:
        if ev.get("type") == "message_start":
            msg = ev.get("message")
            if isinstance(msg, dict):
                usage = msg.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("input_tokens"), int):
                    saw_input = True
        if ev.get("type") == "message_delta":
            usage = ev.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("output_tokens"), int):
                saw_output = True
    if not (saw_input and saw_output):
        soft.append("流式事件中缺少完整的 input_tokens/output_tokens usage")
    evidence = {
        **_base_evidence(r),
        "event_types": types[:20],
        "content": truncate(text, 200),
    }
    if hard:
        return fail("Anthropic Messages 流式响应不符合规范：" + "；".join(hard[:3]), evidence=evidence)
    if soft:
        return warn("Anthropic Messages 流式响应合规，但存在偏差：" + "；".join(soft), evidence=evidence)
    return ok(f"Anthropic Messages 流式事件合规（{len(events)} 个事件，含 message_stop）", evidence=evidence)


PROTOCOL_SPECS: list[CheckSpec] = [
    CheckSpec("protocols.responses.basic", GROUP, "OpenAI Responses API 基本请求", check_responses_basic),
    CheckSpec("protocols.responses.stream", GROUP, "OpenAI Responses API 流式", check_responses_stream),
    CheckSpec("protocols.messages.basic", GROUP, "Anthropic Messages API 基本请求", check_messages_basic),
    CheckSpec("protocols.messages.stream", GROUP, "Anthropic Messages API 流式", check_messages_stream),
]
