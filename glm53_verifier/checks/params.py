"""GLM-5.3 parameter & thinking contract checks (KVV tests/params analogue)."""

from __future__ import annotations

from typing import Any

from ..client import ChatResult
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

GROUP = "params"

BASE_MAX_TOKENS = 512


def _say_ok(ctx: CheckContext, **kwargs: Any) -> ChatResult:
    kwargs.setdefault("max_tokens", BASE_MAX_TOKENS)
    return ctx.chat([user("只输出 OK。")], **kwargs)


def _accept(r: ChatResult, what: str, show: bool = False) -> Outcome:
    if r.ok:
        return ok(f"{what} 被接受（HTTP {r.status}）", evidence=brief(r, content=show, reasoning=show))
    return fail_from_result(f"{what} 应被接受", r)


def _reject(
    r: ChatResult,
    what: str,
    *,
    expected: str = "HTTP 400",
    downgrade_to: str | None = None,
) -> Outcome:
    if r.transport_error:
        return fail(f"{what}：网络错误 {r.transport_error[:160]}", evidence=brief(r))
    if r.status == 400:
        return ok(f"{what} 正确返回 {expected}", evidence=brief(r, content=False, reasoning=False))
    if r.ok:
        return fail(
            f"{what} 未被拒绝（返回 HTTP {r.status}），预期 {expected}",
            evidence=brief(r, content=False, reasoning=False),
            signals=[f"{what} 未被拒绝"],
            downgrade_to=downgrade_to,
        )
    if r.status == 422 and expected == "HTTP 400":
        return warn(
            f"{what} 返回 HTTP 422 而非文档约定的 HTTP 400",
            evidence=brief(r, content=False, reasoning=False),
        )
    msg = r.error_text()
    return fail(
        f"{what}：返回 HTTP {r.status}（预期 {expected}）{('：' + msg[:120]) if msg else ''}",
        evidence=brief(r, content=False, reasoning=False),
    )


# ---------------------------------------------------------------------------
# Valid / baseline requests
# ---------------------------------------------------------------------------


def check_baseline(ctx: CheckContext) -> Outcome:
    r = _say_ok(ctx)
    if not r.ok:
        return fail_from_result("最小合法请求失败", r)
    body = r.json_body if isinstance(r.json_body, dict) else {}
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return fail("响应缺少 choices", evidence=brief(r))
    choice = choices[0] if isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    if message.get("role") != "assistant":
        return fail("choices[0].message.role 不是 assistant", evidence=brief(r))
    if not (isinstance(message.get("content"), str) or isinstance(message.get("reasoning_content"), str)):
        return fail("choices[0].message 缺少 content/reasoning_content", evidence=brief(r))
    if not isinstance(body.get("usage"), dict):
        return fail("响应缺少 usage", evidence=brief(r))
    return ok("最小合法请求成功，响应结构完整", evidence=brief(r))


def _make_accept_check(param: str, value: Any, title: str, label: str) -> Any:
    def _fn(ctx: CheckContext) -> Outcome:
        r = _say_ok(ctx, **{param: value})
        return _accept(r, label)

    _fn.__name__ = f"check_{param}_{label}"
    return _fn


def _make_reject_check(param: str, value: Any, label: str, downgrade: str | None = None) -> Any:
    def _fn(ctx: CheckContext) -> Outcome:
        r = _say_ok(ctx, **{param: value})
        return _reject(r, label, downgrade_to=downgrade)

    return _fn


def _thinking_disabled(ctx: CheckContext) -> Outcome:
    r = _say_ok(ctx, thinking={"type": "disabled"})
    out = _reject(
        r,
        "thinking.type=disabled",
        downgrade_to="C",
    )
    if out.status == "fail":
        out.signals = ["接受了 thinking.type=disabled（GLM-5.3 应始终开启思考）"]
    return out


def _thinking_invalid(ctx: CheckContext) -> Outcome:
    r = _say_ok(ctx, thinking={"type": "adaptive"})
    return _reject(r, 'thinking.type="adaptive"（非法枚举）', downgrade_to="C")


def _model_unknown(ctx: CheckContext) -> Outcome:
    r = _say_ok(ctx, model="glm-5.3-unknown-probe")
    if r.transport_error:
        return fail(f"未知模型探测失败：网络错误 {r.transport_error[:160]}", evidence=brief(r))
    if r.status in (400, 404):
        return ok(f"未知模型返回 HTTP {r.status}", evidence=brief(r, content=False, reasoning=False))
    if r.ok:
        return fail(
            f"未知模型 glm-5.3-unknown-probe 被接受（HTTP {r.status}），疑似任意模型名都被映射转发",
            evidence=brief(r, content=False, reasoning=False),
            signals=["未知模型名未被拒绝"],
            downgrade_to="C",
        )
    return fail(
        f"未知模型返回 HTTP {r.status}（预期 400/404）",
        evidence=brief(r, content=False, reasoning=False),
    )


def _stop_max_items(ctx: CheckContext) -> Outcome:
    r = _say_ok(ctx, stop=["A", "B", "C", "D", "E"])
    if r.transport_error:
        return fail("stop 超限探测网络错误", evidence=brief(r))
    if r.status == 400:
        return ok("超过 4 个 stop 序列被拒绝（HTTP 400）", evidence=brief(r, content=False, reasoning=False))
    if r.ok:
        return warn(
            "接受了 5 个 stop 序列（文档 maxItems=4），属于兼容性偏差",
            evidence=brief(r, content=False, reasoning=False),
            signals=["接受超过 4 个 stop 序列"],
        )
    return fail(f"stop 超限返回 HTTP {r.status}（预期 400）", evidence=brief(r, content=False, reasoning=False))


def _legacy_params(ctx: CheckContext) -> Outcome:
    probes = [
        ("n", 2),
        ("presence_penalty", 0.5),
        ("frequency_penalty", 0.5),
        ("max_completion_tokens", 64),
    ]
    accepted: list[str] = []
    statuses: dict[str, Any] = {}
    for key, value in probes:
        r = _say_ok(ctx, **{key: value})
        if r.transport_error:
            return fail(f"未文档化参数 {key} 探测网络错误", evidence=brief(r))
        statuses[key] = r.status
        if r.ok:
            accepted.append(f"{key}={value}")
        elif r.status not in (400, 422):
            return fail(
                f"未文档化参数 {key}={value} 返回 HTTP {r.status}（预期 400）",
                evidence={"statuses": statuses},
            )
    if not accepted:
        return ok(
            "n / presence_penalty / frequency_penalty / max_completion_tokens 均被拒绝（HTTP 400）",
            evidence={"statuses": statuses},
        )
    return warn(
        "接受了未在 GLM-5.3 文档中声明的 OpenAI 采样参数：" + ", ".join(accepted),
        evidence={"statuses": statuses},
        signals=["接受未文档化采样参数: " + ", ".join(accepted)],
    )


def _request_id_short(ctx: CheckContext) -> Outcome:
    r = _say_ok(ctx, request_id="abc")
    if r.transport_error:
        return fail("request_id 长度探测网络错误", evidence=brief(r))
    if r.status == 400:
        return ok("request_id 过短（<6 字符）被拒绝（HTTP 400）", evidence=brief(r, content=False, reasoning=False))
    if r.ok:
        return warn(
            "接受了长度为 3 的 request_id（文档要求 6-64 字符）",
            evidence=brief(r, content=False, reasoning=False),
            signals=["accepts short request_id"],
        )
    return fail(f"request_id 过短返回 HTTP {r.status}（预期 400）", evidence=brief(r, content=False, reasoning=False))


PARAM_SPECS: list[CheckSpec] = [
    CheckSpec("params.request.baseline", GROUP, "最小合法请求（thinking=enabled, effort=low）", check_baseline, quick=True, kind="accept"),
    CheckSpec("params.temperature.accepted", GROUP, "temperature=1.0 应被接受", _make_accept_check("temperature", 1.0, "", "temperature=1.0"), kind="accept"),
    CheckSpec("params.temperature.above_range", GROUP, "temperature=1.5 应被拒绝", _make_reject_check("temperature", 1.5, "temperature=1.5（超出 [0,1]）"), quick=True, kind="reject"),
    CheckSpec("params.temperature.below_range", GROUP, "temperature=-0.1 应被拒绝", _make_reject_check("temperature", -0.1, "temperature=-0.1（超出 [0,1]）"), kind="reject"),
    CheckSpec("params.top_p.accepted", GROUP, "top_p=0.95 应被接受", _make_accept_check("top_p", 0.95, "", "top_p=0.95"), kind="accept"),
    CheckSpec("params.top_p.above_range", GROUP, "top_p=1.5 应被拒绝", _make_reject_check("top_p", 1.5, "top_p=1.5（超出 [0.01,1]）"), kind="reject"),
    CheckSpec("params.top_p.below_range", GROUP, "top_p=0 应被拒绝", _make_reject_check("top_p", 0, "top_p=0（低于 0.01）"), kind="reject"),
    CheckSpec("params.do_sample.accepted", GROUP, "do_sample=false 应被接受", _make_accept_check("do_sample", False, "", "do_sample=false"), kind="accept"),
    CheckSpec("params.thinking.enabled_accepted", GROUP, "thinking.type=enabled 应被接受", _make_accept_check("thinking", {"type": "enabled"}, "", 'thinking.type="enabled"'), kind="accept"),
    CheckSpec("params.thinking.disabled_rejected", GROUP, "GLM-5.3 必须拒绝 thinking.type=disabled", _thinking_disabled, quick=True, kind="reject"),
    CheckSpec("params.thinking.invalid_type_rejected", GROUP, "非法 thinking.type 应被拒绝", _thinking_invalid, kind="reject"),
    CheckSpec("params.effort.low_accepted", GROUP, "reasoning_effort=low 应被接受", _make_accept_check("reasoning_effort", "low", "", "reasoning_effort=low"), kind="accept"),
    CheckSpec("params.effort.high_accepted", GROUP, "reasoning_effort=high 应被接受", _make_accept_check("reasoning_effort", "high", "", "reasoning_effort=high"), kind="accept"),
    CheckSpec("params.effort.max_accepted", GROUP, "reasoning_effort=max 应被接受", _make_accept_check("reasoning_effort", "max", "", "reasoning_effort=max"), kind="accept"),
    CheckSpec("params.effort.medium_rejected", GROUP, "reasoning_effort=medium 应被拒绝（仅 GLM-5.2 支持）", _make_reject_check("reasoning_effort", "medium", "reasoning_effort=medium", "C"), quick=True, kind="reject"),
    CheckSpec("params.effort.xhigh_rejected", GROUP, "reasoning_effort=xhigh 应被拒绝", _make_reject_check("reasoning_effort", "xhigh", "reasoning_effort=xhigh", "C"), kind="reject"),
    CheckSpec("params.effort.none_rejected", GROUP, "reasoning_effort=none 应被拒绝", _make_reject_check("reasoning_effort", "none", "reasoning_effort=none", "C"), kind="reject"),
    CheckSpec("params.effort.minimal_rejected", GROUP, "reasoning_effort=minimal 应被拒绝", _make_reject_check("reasoning_effort", "minimal", "reasoning_effort=minimal", "C"), kind="reject"),
    CheckSpec("params.effort.unknown_rejected", GROUP, "未知 reasoning_effort 应被拒绝", _make_reject_check("reasoning_effort", "ultra", "reasoning_effort=ultra", "C"), kind="reject"),
    CheckSpec("params.max_tokens.zero_rejected", GROUP, "max_tokens=0 应被拒绝", _make_reject_check("max_tokens", 0, "max_tokens=0"), kind="reject"),
    CheckSpec("params.max_tokens.negative_rejected", GROUP, "max_tokens=-1 应被拒绝", _make_reject_check("max_tokens", -1, "max_tokens=-1"), kind="reject"),
    CheckSpec("params.max_tokens.over_limit_rejected", GROUP, "max_tokens=131073 应被拒绝（上限 131072）", _make_reject_check("max_tokens", 131073, "max_tokens=131073（超过 128K 上限）"), kind="reject"),
    CheckSpec("params.model.unknown_rejected", GROUP, "未知模型名应被拒绝", _model_unknown, quick=True, kind="reject"),
    CheckSpec("params.stop.max_items_rejected", GROUP, "超过 4 个 stop 序列应被拒绝", _stop_max_items, kind="compat"),
    CheckSpec("params.unsupported.legacy_params", GROUP, "未文档化 OpenAI 采样参数应被拒绝", _legacy_params, kind="compat"),
    CheckSpec("params.request_id.short_rejected", GROUP, "过短 request_id 应被拒绝", _request_id_short, kind="compat"),
]
