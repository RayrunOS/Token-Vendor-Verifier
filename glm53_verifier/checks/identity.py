"""Model identity, error envelope and gateway-fingerprint checks."""

from __future__ import annotations

import re

from ..util import truncate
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

GROUP = "identity"

GLM_KEYWORDS = ("glm", "智谱", "zhipu", "z.ai", "chatglm", "bigmodel")
COMPETITOR_KEYWORDS = (
    "kimi",
    "moonshot",
    "deepseek",
    "chatgpt",
    "gpt-4",
    "gpt-5",
    "openai",
    "claude",
    "anthropic",
    "qwen",
    "通义",
    "千问",
    "文心",
    "ernie",
    "gemini",
    "google",
    "llama",
    "mistral",
    "豆包",
    "doubao",
    "minimax",
)


def check_response_model(ctx: CheckContext) -> Outcome:
    r = ctx.chat([user("请只回复 OK。")], max_tokens=128, reasoning_effort="low")
    if not r.ok:
        return fail_from_result("响应 model 字段探测失败", r)
    model = r.response_model
    evidence = brief(r)
    if not model:
        return warn("响应缺少 model 字段（无法核对实际服务模型）", evidence=evidence)
    lowered = model.lower()
    if model == ctx.model or "glm" in lowered:
        return ok(f"响应 model={model!r} 与 GLM-5.3 一致", evidence=evidence)
    return fail(
        f"响应 model={model!r} 与 GLM-5.3 不符（请求模型 {ctx.model!r}）",
        evidence=evidence,
        signals=[f"响应 model 字段异常: {model}"],
        downgrade_to="C",
    )


def check_request_id(ctx: CheckContext) -> Outcome:
    probe = "glm53-probe-" + f"{ctx.rng.randint(100000, 999999)}"
    r = ctx.chat([user("请只回复 OK。")], max_tokens=128, reasoning_effort="low", request_id=probe)
    if r.transport_error:
        return fail(f"request_id 探测网络错误：{truncate(r.transport_error, 160)}")
    evidence = brief(r)
    evidence["sent_request_id"] = probe
    if r.status == 400:
        return warn("request_id 请求参数被拒绝（HTTP 400），文档声明支持该字段", evidence=evidence,
                    signals=["request_id 参数被拒绝"])
    if not r.ok:
        return fail_from_result("request_id 探测失败", r)
    rid = r.request_id
    if isinstance(rid, str) and rid:
        if rid == probe:
            return ok(f"响应顶层 request_id 回显成功（{rid}）", evidence=evidence)
        return ok(f"响应顶层 request_id 存在（{rid}，未回显请求值）", evidence=evidence)
    return warn("响应缺少顶层 request_id 字段（GLM 响应通常包含 request_id，可能被网关剥离）",
                evidence=evidence, signals=["响应缺少 request_id"])


def check_self_report(ctx: CheckContext) -> Outcome:
    r = ctx.chat(
        [user("你是由哪家公司开发的哪个模型？请用一句话简短回答。")],
        max_tokens=512,
        reasoning_effort="low",
    )
    if not r.ok:
        return fail_from_result("模型身份自述请求失败", r)
    text = r.content or ""
    lowered = text.lower()
    evidence = brief(r)
    mentions_glm = any(k in lowered for k in GLM_KEYWORDS)
    mentions_other = [k for k in COMPETITOR_KEYWORDS if k in lowered]
    if mentions_glm:
        return ok("模型自述指向智谱 / GLM", evidence=evidence)
    if mentions_other:
        return fail(
            f"模型自述指向其他厂商（{', '.join(mentions_other)}）且未提及 GLM/智谱，疑似模型替换",
            evidence=evidence,
            signals=[f"自述指向其他厂商: {', '.join(mentions_other)}"],
            downgrade_to="D",
        )
    return warn(
        f"模型自述未明确提及 GLM / 智谱：{truncate(text, 160)}",
        evidence=evidence,
        signals=["自述未提及 GLM/智谱"],
    )


def check_error_envelope(ctx: CheckContext) -> Outcome:
    r = ctx.chat([], max_tokens=64, reasoning_effort="low", thinking=None)
    if r.transport_error:
        return fail(f"错误响应探测网络错误：{truncate(r.transport_error, 160)}")
    evidence = brief(r)
    if r.ok:
        return fail(
            "空 messages 请求被接受（HTTP 200），未按文档返回参数错误",
            evidence=evidence,
            signals=["空 messages 未被拒绝"],
        )
    if r.status >= 500:
        return fail(f"空 messages 返回 HTTP {r.status}（预期 400）", evidence=evidence)
    body = r.json_body
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict) and isinstance(err.get("code"), (str, int)) and isinstance(err.get("message"), str):
        return ok(
            f"错误结构符合智谱规范：error.code={err.get('code')!r}, error.message 存在",
            evidence=evidence,
        )
    if isinstance(err, dict):
        keys = sorted(err.keys())
        return warn(
            f"错误结构不是智谱 error.code + error.message 形式（字段: {', '.join(keys)}），"
            f"更像 OpenAI/中转网关风格（指纹信息，不直接判假）",
            evidence=evidence,
            signals=["错误响应结构非智谱风格"],
        )
    return warn("错误响应体不是标准 JSON error 对象（网关指纹偏差）", evidence=evidence)


IDENTITY_SPECS: list[CheckSpec] = [
    CheckSpec("identity.response_model", GROUP, "响应 model 字段校验", check_response_model, quick=True),
    CheckSpec("identity.request_id", GROUP, "响应顶层 request_id 字段", check_request_id),
    CheckSpec("identity.self_report", GROUP, "模型身份自述", check_self_report, quick=True),
    CheckSpec("identity.error_envelope", GROUP, "错误响应结构（智谱 error.code/message）", check_error_envelope),
]
