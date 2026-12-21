"""GLM-5.3 feature contract checks (KVV tests/k3_features analogue)."""

from __future__ import annotations

import json
import re
from typing import Any

from ..client import ChatResult
from ..schema import validate_schema
from ..util import random_hex, truncate
from .base import (
    CheckContext,
    CheckSpec,
    Outcome,
    brief,
    fail,
    fail_from_result,
    ok,
    user,
    warn,
)

GROUP = "features"

WEATHER_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "minLength": 1},
        "unit": {"type": "string", "enum": ["c", "f"]},
    },
    "required": ["city"],
    "additionalProperties": False,
}

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询指定城市的天气。",
        "parameters": WEATHER_TOOL_SCHEMA,
    },
}

JSON_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "minLength": 1},
        "temperature": {"type": "number"},
        "sunny": {"type": "boolean"},
    },
    "required": ["city", "temperature", "sunny"],
    "additionalProperties": False,
}

WEATHER_QUESTION = "北京今天天气怎么样？请调用 get_weather 工具查询，unit 使用 c。"


def _expect_rejected(r: ChatResult, what: str) -> Outcome:
    if r.transport_error:
        return fail(f"{what}：网络错误 {truncate(r.transport_error, 160)}", evidence=brief(r))
    if r.status == 400:
        return ok(f"{what} 正确返回 HTTP 400", evidence=brief(r, content=False, reasoning=False))
    if r.ok:
        return fail(
            f"{what} 未被拒绝（HTTP {r.status}），预期 HTTP 400",
            evidence=brief(r, content=False, reasoning=False),
            signals=[f"{what} 未被拒绝"],
        )
    if r.status == 422:
        return warn(f"{what} 返回 HTTP 422 而非 400", evidence=brief(r, content=False, reasoning=False))
    return fail(
        f"{what} 返回 HTTP {r.status}（预期 400）：{truncate(r.error_text(), 120)}",
        evidence=brief(r, content=False, reasoning=False),
    )


def _validate_tool_call(r: ChatResult, expected_name: str) -> tuple[list[str], dict[str, Any]]:
    issues: list[str] = []
    evidence: dict[str, Any] = {}
    if not r.tool_calls:
        issues.append("未返回 tool_calls")
        return issues, evidence
    tc = r.tool_calls[0]
    evidence["tool_call"] = {"id": tc.id, "name": tc.name, "arguments": truncate(tc.arguments, 400)}
    if not tc.id:
        issues.append("tool_call 缺少 id")
    if tc.name != expected_name:
        issues.append(f"工具名应为 {expected_name}，实际为 {tc.name!r}")
    args, err = tc.parsed_args()
    if err:
        issues.append(err)
    else:
        evidence["arguments"] = args
        schema_errors = validate_schema(args, WEATHER_TOOL_SCHEMA)
        if schema_errors:
            issues.append("arguments 不符合工具 schema: " + "; ".join(schema_errors[:3]))
        elif isinstance(args, dict):
            city = str(args.get("city", ""))
            if "北京" not in city and "beijing" not in city.lower():
                issues.append(f"调用参数 city={city!r} 未指向北京")
            unit = args.get("unit")
            if unit is not None and unit != "c":
                issues.append(f"调用参数 unit={unit!r}，预期 c")
    if r.finish_reason != "tool_calls":
        issues.append(f"finish_reason 应为 tool_calls，实际为 {r.finish_reason!r}")
    return issues, evidence


# ---------------------------------------------------------------------------
# Reasoning / thinking
# ---------------------------------------------------------------------------


def check_reasoning_content(ctx: CheckContext) -> Outcome:
    r = ctx.chat([user("请简要说明为什么 17 是质数。")], max_tokens=1024, reasoning_effort="low")
    if not r.ok:
        return fail_from_result("reasoning_content 探测失败", r)
    if not r.reasoning.strip():
        return fail(
            "响应缺少非空 reasoning_content（GLM-5.3 应始终返回思考内容）",
            evidence=brief(r),
            signals=["缺少 reasoning_content"],
            downgrade_to="C",
        )
    return ok(
        f"reasoning_content 正常返回（{len(r.reasoning)} 字符）",
        evidence=brief(r),
    )


def check_reasoning_usage_tokens(ctx: CheckContext) -> Outcome:
    r = ctx.chat([user("17 + 25 等于多少？只输出数字。")], max_tokens=1024, reasoning_effort="low")
    if not r.ok:
        return fail_from_result("reasoning_tokens 探测失败", r)
    rt = r.reasoning_tokens
    if rt is None:
        return warn(
            "usage.completion_tokens_details.reasoning_tokens 缺失（无法核对思考 token 计量）",
            evidence=brief(r),
            signals=["缺少 reasoning_tokens 明细"],
        )
    if rt <= 0:
        return warn(
            f"usage.completion_tokens_details.reasoning_tokens={rt}，与返回的 reasoning_content 不一致",
            evidence=brief(r),
            signals=["reasoning_tokens 为 0"],
        )
    if r.completion_tokens is not None and rt > r.completion_tokens:
        return fail(
            f"reasoning_tokens={rt} 大于 completion_tokens={r.completion_tokens}",
            evidence=brief(r),
        )
    return ok(f"reasoning_tokens 正常上报（{rt}）", evidence=brief(r))


def check_effort_levels(ctx: CheckContext) -> Outcome:
    prompt = "鸡兔同笼，共有 35 个头，94 条腿。请逐步推理。"
    measures: dict[str, int] = {}
    tokens: dict[str, int | None] = {}
    for effort in ("low", "high", "max"):
        r = ctx.chat([user(prompt)], reasoning_effort=effort, max_tokens=1024)
        if not r.ok:
            return fail_from_result(f"reasoning_effort={effort} 请求失败", r)
        if not r.reasoning.strip():
            return fail(
                f"reasoning_effort={effort} 未返回 reasoning_content",
                evidence=brief(r),
                signals=[f"effort={effort} 无 reasoning_content"],
                downgrade_to="C",
            )
        rt = r.reasoning_tokens
        tokens[effort] = rt
        measures[effort] = rt if isinstance(rt, int) and rt > 0 else len(r.reasoning)
    evidence = {"measures": measures, "reasoning_tokens": tokens}
    if measures["max"] <= measures["low"]:
        return warn(
            f"reasoning_effort=max 的思考量（{measures['max']}）未高于 low（{measures['low']}），档位可能未生效或存在采样波动",
            evidence=evidence,
            signals=["reasoning_effort 档位差异不明显"],
        )
    return ok(
        f"low/high/max 均返回 reasoning_content，思考量 low={measures['low']} high={measures['high']} max={measures['max']}",
        evidence=evidence,
    )


def check_preserved_thinking(ctx: CheckContext) -> Outcome:
    code = "KX-" + "".join(str(ctx.rng.randint(0, 9)) for _ in range(4))
    thinking = {"type": "enabled", "clear_thinking": False}
    first_user = user(f"请记住这个编号：{code}。只回复“已记住”。")
    r1 = ctx.chat([first_user], thinking=thinking, max_tokens=512)
    if not r1.ok:
        return fail_from_result("clear_thinking=false 的第一轮请求失败", r1)
    second_user = user("我刚才让你记住的编号是什么？只输出编号。")
    messages = [
        first_user,
        {
            "role": "assistant",
            "content": r1.content,
            "reasoning_content": r1.reasoning,
        },
        second_user,
    ]
    r2 = ctx.chat(messages, thinking=thinking, max_tokens=512)
    if not r2.ok:
        return fail(
            f"携带历史 reasoning_content 的第二轮请求失败：HTTP {r2.status}（{truncate(r2.error_text(), 160)}）",
            evidence=brief(r2),
            signals=["无法回传 reasoning_content"],
            downgrade_to="C",
        )
    if code not in r2.content:
        return fail(
            f"第二轮未保留编号 {code}：content={truncate(r2.content, 200)}",
            evidence=brief(r2),
        )
    if not r2.reasoning.strip():
        return fail(
            "第二轮未返回 reasoning_content（保留式/交错式思考未生效）",
            evidence=brief(r2),
            signals=["多轮无 reasoning_content"],
        )
    return ok(f"clear_thinking=false 多轮保留 reasoning_content 并记住编号 {code}", evidence=brief(r2))


# ---------------------------------------------------------------------------
# Tool calling
# ---------------------------------------------------------------------------


def check_tool_auto_call(ctx: CheckContext) -> Outcome:
    r = ctx.chat(
        [user(WEATHER_QUESTION)],
        tools=[WEATHER_TOOL],
        tool_choice="auto",
        max_tokens=512,
    )
    if not r.ok:
        return fail_from_result("工具调用请求失败", r)
    issues, evidence = _validate_tool_call(r, "get_weather")
    if issues:
        return fail("工具调用不符合预期：" + "；".join(issues), evidence={**evidence, **brief(r)})
    return ok("tool_choice=auto 正确返回结构化 tool_calls", evidence=evidence)


def check_tool_stream(ctx: CheckContext) -> Outcome:
    r = ctx.chat(
        [user(WEATHER_QUESTION)],
        tools=[WEATHER_TOOL],
        tool_choice="auto",
        tool_stream=True,
        stream=True,
        max_tokens=512,
    )
    if not r.ok:
        return fail_from_result("tool_stream 流式工具调用失败", r)
    delta_tool_chunks = 0
    for chunk in r.chunks:
        choices = chunk.get("choices") if isinstance(chunk, dict) else None
        if not isinstance(choices, list):
            continue
        for choice in choices:
            if isinstance(choice, dict):
                delta = choice.get("delta")
                if isinstance(delta, dict) and delta.get("tool_calls"):
                    delta_tool_chunks += 1
    if delta_tool_chunks == 0:
        return fail(
            "流式响应中没有 tool_calls 增量（tool_stream 未生效）",
            evidence=brief(r),
            signals=["tool_stream 未返回增量"],
        )
    issues, evidence = _validate_tool_call(r, "get_weather")
    evidence["tool_delta_chunks"] = delta_tool_chunks
    if issues:
        return fail("流式 tool_calls 重组结果不符合预期：" + "；".join(issues), evidence={**evidence, **brief(r)})
    if not r.sse_done:
        return warn("流式工具调用缺少 data: [DONE]", evidence={**evidence, **brief(r)})
    return ok(f"tool_stream 流式返回并成功重组 tool_calls（{delta_tool_chunks} 个增量块）", evidence=evidence)


def check_tool_loop(ctx: CheckContext) -> Outcome:
    code = "WX-" + f"{ctx.rng.randint(1000, 9999)}"
    thinking = {"type": "enabled", "clear_thinking": False}
    first_user = user(WEATHER_QUESTION)
    r1 = ctx.chat([first_user], tools=[WEATHER_TOOL], tool_choice="auto", thinking=thinking, max_tokens=512)
    if not r1.ok:
        return fail_from_result("工具闭环第 1 轮请求失败", r1)
    if not r1.tool_calls:
        return fail("工具闭环第 1 轮未产生 tool_calls", evidence=brief(r1))
    tc = r1.tool_calls[0]
    tool_payload = {"city": "北京", "condition": "晴", "temperature": 26, "code": code}
    messages = [
        first_user,
        {
            "role": "assistant",
            "content": r1.content or "",
            "reasoning_content": r1.reasoning,
            "tool_calls": [tc.to_dict()],
        },
        {
            "role": "tool",
            "tool_call_id": tc.id,
            "content": json.dumps(tool_payload, ensure_ascii=False),
        },
        user("根据工具结果，编号是多少？只输出编号。"),
    ]
    r2 = ctx.chat(messages, tools=[WEATHER_TOOL], tool_choice="auto", thinking=thinking, max_tokens=512)
    if not r2.ok:
        return fail(
            f"工具闭环第 2 轮请求失败：HTTP {r2.status}（{truncate(r2.error_text(), 160)}）",
            evidence=brief(r2),
            signals=["工具结果回传失败"],
            downgrade_to="C",
        )
    if code not in r2.content:
        return fail(
            f"工具闭环第 2 轮未正确使用工具结果（应包含 {code}）：content={truncate(r2.content, 200)}",
            evidence=brief(r2),
        )
    if not r2.reasoning.strip():
        return fail("工具闭环第 2 轮缺少 reasoning_content（交错思考未保留）", evidence=brief(r2))
    return ok(f"工具调用闭环成功，回传工具结果并得到编号 {code}", evidence=brief(r2))


def _tool_with_name(name: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "测试工具。",
            "parameters": {"type": "object", "properties": {}},
        },
    }


def check_tool_invalid_name(ctx: CheckContext) -> Outcome:
    r = ctx.chat([user("只输出 OK。")], tools=[_tool_with_name("bad name!")], max_tokens=64)
    return _expect_rejected(r, "工具名包含非法字符（bad name!）")


def check_tool_name_too_long(ctx: CheckContext) -> Outcome:
    r = ctx.chat([user("只输出 OK。")], tools=[_tool_with_name("a" * 65)], max_tokens=64)
    return _expect_rejected(r, "工具名长度 65（超过 64 字符上限）")


def check_tool_name_64_accepted(ctx: CheckContext) -> Outcome:
    name = "tool_" + "a" * 59
    assert len(name) == 64
    r = ctx.chat([user("只输出 OK。")], tools=[_tool_with_name(name)], max_tokens=64)
    if r.ok:
        return ok("64 字符工具名被接受", evidence=brief(r, content=False, reasoning=False))
    return fail_from_result("64 字符工具名应被接受", r)


def check_tool_missing_name(ctx: CheckContext) -> Outcome:
    tools = [
        {
            "type": "function",
            "function": {"description": "缺少 name", "parameters": {"type": "object", "properties": {}}},
        }
    ]
    r = ctx.chat([user("只输出 OK。")], tools=tools, max_tokens=64)
    return _expect_rejected(r, "缺少 function.name 的畸形工具定义")


def check_tool_missing_function(ctx: CheckContext) -> Outcome:
    r = ctx.chat([user("只输出 OK。")], tools=[{"type": "function"}], max_tokens=64)
    return _expect_rejected(r, "缺少 function 对象的畸形工具定义")


def check_tool_too_many(ctx: CheckContext) -> Outcome:
    tools = [_tool_with_name(f"t{i}") for i in range(129)]
    r = ctx.chat([user("只输出 OK。")], tools=tools, max_tokens=32)
    if r.transport_error:
        return fail(f"129 个工具探测网络错误：{truncate(r.transport_error, 160)}")
    if r.status == 400:
        return ok("超过 128 个工具被拒绝（HTTP 400）", evidence=brief(r, content=False, reasoning=False))
    if r.ok:
        return warn(
            "接受了 129 个工具（文档上限 128 个函数），属于兼容性偏差",
            evidence=brief(r, content=False, reasoning=False),
            signals=["接受超过 128 个工具"],
        )
    return fail(f"129 个工具返回 HTTP {r.status}（预期 400）", evidence=brief(r, content=False, reasoning=False))


def check_tool_choice_auto_only(ctx: CheckContext) -> Outcome:
    """GLM-5.3 docs: tool_choice defaults to and only supports "auto"."""
    accepted: list[str] = []
    statuses: dict[str, Any] = {}
    for choice in ("required", "none"):
        r = ctx.chat([user("只输出 OK。")], tools=[WEATHER_TOOL], tool_choice=choice, max_tokens=64)
        if r.transport_error:
            return fail(f"tool_choice={choice} 探测网络错误：{truncate(r.transport_error, 160)}")
        statuses[choice] = r.status
        if r.ok:
            accepted.append(choice)
        elif r.status not in (400, 422):
            return fail(
                f"tool_choice={choice} 返回 HTTP {r.status}（预期 400）",
                evidence={"statuses": statuses},
            )
    if not accepted:
        return ok('tool_choice="required"/"none" 均被拒绝（文档仅支持 auto）', evidence={"statuses": statuses})
    return warn(
        "接受了文档未声明的 tool_choice 取值：" + ", ".join(accepted) + "（GLM 文档声明仅支持 auto）",
        evidence={"statuses": statuses},
        signals=["接受未文档化 tool_choice: " + ", ".join(accepted)],
    )


# ---------------------------------------------------------------------------
# Structured output / stop / output budget
# ---------------------------------------------------------------------------


def _strip_code_fence(text: str) -> tuple[str, bool]:
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip(), True
    return stripped, False


def check_response_format_json_object(ctx: CheckContext) -> Outcome:
    system = (
        "你是一个 JSON 输出助手。请只输出一个 JSON 对象，且只能包含以下三个字段："
        "city（字符串，值为“北京”）、temperature（数字，值为 26）、sunny（布尔值，值为 true）。"
        "不要输出 Markdown 代码块、任何解释或其他字段。"
    )
    messages = [{"role": "system", "content": system}, user("请按要求输出 JSON。")]
    r = ctx.chat(messages, response_format={"type": "json_object"}, max_tokens=1024)
    if not r.ok:
        return fail_from_result("response_format=json_object 请求失败", r, downgrade_to="C")
    text, had_fence = _strip_code_fence(r.content)
    try:
        parsed = json.loads(text)
    except Exception as exc:  # noqa: BLE001
        return fail(
            f"json_object 输出不是合法 JSON：{exc}; content={truncate(r.content, 200)}",
            evidence=brief(r),
            signals=["json_object 输出无法解析"],
        )
    errors = validate_schema(parsed, JSON_OUTPUT_SCHEMA)
    if errors:
        return fail(
            "json_object 输出不符合期望结构：" + "; ".join(errors[:3]),
            evidence={"parsed": parsed, **brief(r)},
        )
    if had_fence:
        return warn("json_object 输出带有 Markdown 代码块包裹", evidence={"parsed": parsed, **brief(r)})
    return ok("response_format=json_object 返回合法且符合结构的 JSON", evidence={"parsed": parsed})


def check_response_format_invalid(ctx: CheckContext) -> Outcome:
    r = ctx.chat([user("只输出 OK。")], response_format={"type": "bogus"}, max_tokens=64)
    return _expect_rejected(r, 'response_format.type="bogus"')


def check_response_format_json_schema_probe(ctx: CheckContext) -> Outcome:
    schema = {
        "type": "json_schema",
        "json_schema": {"name": "weather", "strict": True, "schema": JSON_OUTPUT_SCHEMA},
    }
    messages = [
        {
            "role": "system",
            "content": "请只输出 JSON，包含 city=北京、temperature=26、sunny=true 三个字段。",
        },
        user("请输出 JSON。"),
    ]
    r = ctx.chat(messages, response_format=schema, max_tokens=1024)
    if r.transport_error:
        return fail(f"json_schema 探测网络错误：{truncate(r.transport_error, 160)}")
    if r.status == 400:
        return ok("按文档拒绝未在 GLM-5.3 中声明的 json_schema 模式（HTTP 400）", evidence=brief(r, content=False))
    if r.ok:
        text, _ = _strip_code_fence(r.content)
        try:
            parsed = json.loads(text)
        except Exception:  # noqa: BLE001
            return fail(
                "接受了 json_schema 但输出无法解析为 JSON",
                evidence=brief(r),
                signals=["json_schema 被接受但未生效"],
            )
        errors = validate_schema(parsed, JSON_OUTPUT_SCHEMA)
        if errors:
            return fail(
                "接受了 json_schema 但输出不符合 schema：" + "; ".join(errors[:3]),
                evidence={"parsed": parsed, **brief(r)},
                signals=["json_schema 被接受但未生效"],
            )
        return warn(
            "接受并执行了未在 GLM-5.3 文档中声明的 json_schema 模式（额外兼容能力）",
            evidence={"parsed": parsed, **brief(r)},
            signals=["接受未文档化 json_schema"],
        )
    return fail(f"json_schema 探测返回 HTTP {r.status}（预期 400）", evidence=brief(r))


def check_stop_sequence(ctx: CheckContext) -> Outcome:
    mark = "STOP_" + random_hex(ctx.rng, 3)
    line = f"alpha beta {mark} gamma delta"
    prompt = f"请原样输出下面这一行，不要添加任何其他内容：{line}"
    r = ctx.chat([user(prompt)], stop=[mark], max_tokens=256)
    if not r.ok:
        return fail_from_result("stop 停止序列请求失败", r)
    if "alpha" not in r.content:
        return fail(
            f"stop 请求未正常输出前缀内容：content={truncate(r.content, 200)}",
            evidence=brief(r),
        )
    if "gamma" in r.content:
        return fail(
            f"stop={mark!r} 未生效：输出仍包含停止符之后的 gamma（content={truncate(r.content, 200)}）",
            evidence=brief(r),
            signals=["stop 序列未生效"],
        )
    if r.finish_reason != "stop":
        return warn(
            f"stop 序列已生效但 finish_reason={r.finish_reason!r}（预期 stop）",
            evidence=brief(r),
        )
    return ok(f"stop={mark} 正确截断输出", evidence=brief(r))


def check_max_tokens_budget(ctx: CheckContext) -> Outcome:
    prompt = "请写一篇至少 500 字的文章，详细介绍北京的历史、地理、文化与美食。"
    r = ctx.chat([user(prompt)], max_tokens=16, reasoning_effort="low")
    if not r.ok:
        return fail_from_result("max_tokens=16 请求失败", r)
    ct = r.completion_tokens
    evidence = brief(r)
    if r.finish_reason != "length":
        return fail(
            f"max_tokens=16 时 finish_reason 应为 length，实际为 {r.finish_reason!r}",
            evidence=evidence,
            signals=["max_tokens 未被正确执行"],
        )
    if ct is None:
        return warn("finish_reason=length，但 usage 未提供 completion_tokens", evidence=evidence)
    if ct > 16:
        return fail(
            f"max_tokens=16 但 completion_tokens={ct} 超过上限",
            evidence=evidence,
            signals=["max_tokens 未被正确执行"],
        )
    return ok(f"max_tokens=16 生效（finish_reason=length，completion_tokens={ct}）", evidence=evidence)


FEATURE_SPECS: list[CheckSpec] = [
    CheckSpec("features.reasoning.content_present", GROUP, "思考内容 reasoning_content 返回", check_reasoning_content, quick=True),
    CheckSpec("features.reasoning.usage_tokens", GROUP, "reasoning_tokens 用量上报", check_reasoning_usage_tokens),
    CheckSpec("features.reasoning.effort_levels", GROUP, "low/high/max 三档思考强度", check_effort_levels),
    CheckSpec("features.thinking.preserved_thinking", GROUP, "保留式/交错式思考（clear_thinking=false）", check_preserved_thinking),
    CheckSpec("features.tool.auto_call", GROUP, "工具调用（tool_choice=auto）", check_tool_auto_call, quick=True),
    CheckSpec("features.tool.stream", GROUP, "流式工具调用（tool_stream）", check_tool_stream),
    CheckSpec("features.tool.loop", GROUP, "工具调用闭环 + 交错思考", check_tool_loop),
    CheckSpec("features.tool.invalid_name_chars_rejected", GROUP, "非法工具名（非法字符）应被拒绝", check_tool_invalid_name),
    CheckSpec("features.tool.name_too_long_rejected", GROUP, "工具名超过 64 字符应被拒绝", check_tool_name_too_long),
    CheckSpec("features.tool.name_64_accepted", GROUP, "64 字符工具名应被接受", check_tool_name_64_accepted),
    CheckSpec("features.tool.missing_name_rejected", GROUP, "缺少 function.name 应被拒绝", check_tool_missing_name),
    CheckSpec("features.tool.missing_function_rejected", GROUP, "缺少 function 对象应被拒绝", check_tool_missing_function),
    CheckSpec("features.tool.too_many_rejected", GROUP, "超过 128 个工具应被拒绝", check_tool_too_many),
    CheckSpec("features.tool.choice_auto_only", GROUP, "tool_choice 仅支持 auto（兼容性探测）", check_tool_choice_auto_only),
    CheckSpec("features.response_format.json_object", GROUP, "response_format=json_object", check_response_format_json_object, quick=True),
    CheckSpec("features.response_format.invalid_type_rejected", GROUP, "非法 response_format 应被拒绝", check_response_format_invalid),
    CheckSpec("features.response_format.json_schema_probe", GROUP, "json_schema 兼容性探测（未在文档中声明）", check_response_format_json_schema_probe),
    CheckSpec("features.stop.sequence", GROUP, "stop 停止序列", check_stop_sequence),
    CheckSpec("features.max_tokens.budget", GROUP, "max_tokens 输出预算", check_max_tokens_budget),
]
