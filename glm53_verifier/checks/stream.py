"""Streaming SSE and REST response contract checks."""

from __future__ import annotations

from typing import Any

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

GROUP = "stream"

ALLOWED_FINISH_REASONS = {
    "stop",
    "length",
    "tool_calls",
    "sensitive",
    "network_error",
    "model_context_window_exceeded",
}


def _iter_choices(chunks: list[dict[str, Any]]):
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        choices = chunk.get("choices")
        if not isinstance(choices, list):
            continue
        for choice in choices:
            if isinstance(choice, dict):
                yield chunk, choice


def check_sse_format(ctx: CheckContext) -> Outcome:
    r = ctx.chat([user("请只回复 OK。")], stream=True, max_tokens=256, reasoning_effort="low")
    if not r.ok:
        return fail_from_result("流式请求失败", r)
    hard: list[str] = []
    soft: list[str] = []
    evidence = brief(r)
    if r.parse_errors:
        hard.append("SSE 解析错误: " + "; ".join(r.parse_errors[:3]))
    if not r.chunks:
        hard.append("未解析到任何 SSE 数据块")
    if not r.sse_done:
        hard.append("流未以 data: [DONE] 结束")
    if r.finish_reason is None:
        hard.append("流中缺少 finish_reason")
    elif r.finish_reason not in ALLOWED_FINISH_REASONS:
        hard.append(f"finish_reason={r.finish_reason!r} 不在允许的枚举中")
    if not (r.content or r.reasoning or r.tool_calls):
        hard.append("流中没有任何 delta 内容")

    saw_id = False
    saw_model = False
    saw_delta = False
    for chunk in r.chunks:
        if not isinstance(chunk, dict):
            hard.append("存在非对象的 SSE 数据块")
            continue
        if isinstance(chunk.get("id"), str) and chunk["id"]:
            saw_id = True
        if isinstance(chunk.get("model"), str) and chunk["model"]:
            saw_model = True
        obj = chunk.get("object")
        if obj is not None and obj != "chat.completion.chunk":
            soft.append(f"chunk.object={obj!r}（预期 chat.completion.chunk）")
        choices = chunk.get("choices")
        if choices is None:
            if chunk.get("usage") is None:
                hard.append("chunk 缺少 choices")
            continue
        if not isinstance(choices, list):
            hard.append("chunk.choices 不是数组")
            continue
        for choice in choices:
            if not isinstance(choice, dict):
                hard.append("choice 不是对象")
                continue
            delta = choice.get("delta")
            if delta is None:
                if choices and choice.get("finish_reason") is None and chunk.get("usage") is None:
                    hard.append("choice 缺少 delta")
                continue
            if not isinstance(delta, dict):
                hard.append("choice.delta 不是对象")
                continue
            if any(k in delta for k in ("content", "reasoning_content", "tool_calls", "role")):
                saw_delta = True
            fr = choice.get("finish_reason")
            if fr is not None and fr not in ALLOWED_FINISH_REASONS:
                hard.append(f"finish_reason={fr!r} 不在允许的枚举中")
    if not saw_id:
        soft.append("所有 chunk 均缺少 id")
    if not saw_model:
        soft.append("所有 chunk 均缺少 model")
    if not saw_delta:
        hard.append("没有任何包含 delta 的 chunk")

    evidence["chunk_count"] = len(r.chunks)
    evidence["done_seen"] = r.sse_done
    evidence["issues"] = hard + soft
    if hard:
        return fail("SSE 流格式不符合 GLM ChatCompletionChunk 规范：" + "；".join(hard[:4]), evidence=evidence)
    if soft:
        return warn("SSE 流基本合规，但存在偏差：" + "；".join(soft[:3]), evidence=evidence)
    return ok(f"SSE 流格式合规（{len(r.chunks)} 个 chunk，含 [DONE]）", evidence=evidence)


def check_stream_reasoning_then_content(ctx: CheckContext) -> Outcome:
    r = ctx.chat(
        [user("请简要说明为什么 17 是质数。只输出一句话。")],
        stream=True,
        max_tokens=512,
        reasoning_effort="low",
    )
    if not r.ok:
        return fail_from_result("流式思考探测失败", r)
    first_reasoning: int | None = None
    first_content: int | None = None
    reasoning_chunks = 0
    content_chunks = 0
    idx = 0
    for _, choice in _iter_choices(r.chunks):
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        if isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"]:
            reasoning_chunks += 1
            if first_reasoning is None:
                first_reasoning = idx
        if isinstance(delta.get("content"), str) and delta["content"]:
            content_chunks += 1
            if first_content is None:
                first_content = idx
        idx += 1
    evidence = {
        "reasoning_delta_chunks": reasoning_chunks,
        "content_delta_chunks": content_chunks,
        "first_reasoning_idx": first_reasoning,
        "first_content_idx": first_content,
        **brief(r),
    }
    if reasoning_chunks == 0:
        return fail(
            "流式响应没有任何 reasoning_content 增量（GLM-5.3 应流式返回思考内容）",
            evidence=evidence,
            signals=["流式缺少 reasoning_content"],
            downgrade_to="C",
        )
    if content_chunks == 0:
        return fail(
            f"流式响应没有任何 content 增量（finish_reason={r.finish_reason!r}）",
            evidence=evidence,
        )
    if first_reasoning is not None and first_content is not None and first_reasoning > first_content:
        return warn(
            "content 增量早于 reasoning_content 增量到达（不符合先思考后回答的常见顺序）",
            evidence=evidence,
        )
    return ok(
        f"流式返回 reasoning_content（{reasoning_chunks} 块）与 content（{content_chunks} 块）",
        evidence=evidence,
    )


def check_stream_usage_final(ctx: CheckContext) -> Outcome:
    r = ctx.chat([user("请只回复 OK。")], stream=True, max_tokens=256, reasoning_effort="low")
    if not r.ok:
        return fail_from_result("流式 usage 探测失败", r)
    evidence = brief(r)
    if not isinstance(r.usage, dict):
        return fail(
            "流式响应结束未返回 usage",
            evidence=evidence,
            signals=["流式缺少 usage"],
            downgrade_to="C",
        )
    p, c, t = r.prompt_tokens, r.completion_tokens, r.total_tokens
    if p is None or c is None or t is None:
        return fail(
            "usage 缺少整数字段 prompt_tokens / completion_tokens / total_tokens",
            evidence=evidence,
        )
    if t != p + c:
        return fail(f"usage.total_tokens({t}) != prompt_tokens({p}) + completion_tokens({c})", evidence=evidence)
    if p <= 0 or c <= 0:
        return fail(f"usage 数值异常：prompt_tokens={p}, completion_tokens={c}", evidence=evidence)
    if r.usage_source == "choice":
        return warn(
            "usage 位于 choices[].usage 而非顶层 usage（与 GLM 文档的 chunk 结构不一致）",
            evidence=evidence,
            signals=["usage 位置非 GLM 顶层结构"],
        )
    return ok(f"流式最终 usage 完整：prompt={p} completion={c} total={t}", evidence=evidence)


def check_stream_usage_details(ctx: CheckContext) -> Outcome:
    r = ctx.chat([user("请只回复 OK。")], stream=True, max_tokens=256, reasoning_effort="low")
    if not r.ok:
        return fail_from_result("流式 usage 明细探测失败", r)
    evidence = brief(r)
    if not isinstance(r.usage, dict):
        return fail("流式响应缺少 usage", evidence=evidence)
    missing: list[str] = []
    if r.cached_tokens is None:
        missing.append("prompt_tokens_details.cached_tokens")
    if r.reasoning_tokens is None:
        missing.append("completion_tokens_details.reasoning_tokens")
    if missing:
        return warn(
            "usage 缺少明细字段：" + ", ".join(missing),
            evidence=evidence,
            signals=["usage 明细缺失: " + ", ".join(missing)],
        )
    if r.reasoning_tokens == 0:
        return warn(
            "completion_tokens_details.reasoning_tokens=0，与返回的 reasoning_content 不一致",
            evidence=evidence,
            signals=["reasoning_tokens 为 0"],
        )
    if r.reasoning_tokens > (r.completion_tokens or 0):
        return fail(
            f"reasoning_tokens={r.reasoning_tokens} 大于 completion_tokens={r.completion_tokens}",
            evidence=evidence,
        )
    return ok(
        f"usage 明细完整：cached_tokens={r.cached_tokens}, reasoning_tokens={r.reasoning_tokens}",
        evidence=evidence,
    )


def check_chunk_include_usage(ctx: CheckContext) -> Outcome:
    r = ctx.chat(
        [user("请只回复 OK。")],
        stream=True,
        stream_options={"chunk_include_usage": True},
        max_tokens=256,
        reasoning_effort="low",
    )
    if not r.ok:
        if r.status == 400:
            return fail(
                "stream_options.chunk_include_usage=true 被拒绝（HTTP 400），不符合 GLM-5.3 文档",
                evidence=brief(r),
            )
        return fail_from_result("chunk_include_usage 请求失败", r)
    count = r.usage_chunk_count
    values: list[int] = []
    for chunk in r.chunks:
        if not isinstance(chunk, dict):
            continue
        usage = chunk.get("usage")
        if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
            values.append(usage["completion_tokens"])
    evidence = {"usage_chunks": count, "completion_sequence": values, **brief(r)}
    if count <= 0:
        return fail("流式响应未返回 usage", evidence=evidence, signals=["流式缺少 usage"])
    if count == 1:
        return warn(
            "仅在最终块返回 usage，未按 chunk_include_usage=true 逐块返回累计用量（文档说明取决于模型支持）",
            evidence=evidence,
            signals=["chunk_include_usage 未逐块返回"],
        )
    if any(values[i] > values[i + 1] for i in range(len(values) - 1)):
        return fail(f"逐块累计 usage 出现回退：{values}", evidence=evidence)
    return ok(f"chunk_include_usage=true 逐块返回累计 usage（{count} 个块）", evidence=evidence)


def check_rest_response_shape(ctx: CheckContext) -> Outcome:
    r = ctx.chat([user("请只回复 OK。")], max_tokens=256, reasoning_effort="low")
    if not r.ok:
        return fail_from_result("非流式响应探测失败", r)
    body = r.json_body
    evidence = brief(r)
    if not isinstance(body, dict):
        return fail("非流式响应体不是 JSON 对象", evidence=evidence)
    hard: list[str] = []
    soft: list[str] = []
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        hard.append("缺少非空 choices 数组")
    else:
        choice = choices[0] if isinstance(choices[0], dict) else {}
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        if message.get("role") != "assistant":
            hard.append("choices[0].message.role 不是 assistant")
        if not (
            isinstance(message.get("content"), str) or isinstance(message.get("reasoning_content"), str)
        ):
            hard.append("choices[0].message 缺少 content/reasoning_content")
        fr = choice.get("finish_reason")
        if fr not in ALLOWED_FINISH_REASONS:
            hard.append(f"finish_reason={fr!r} 不在允许枚举中")
    if not isinstance(body.get("id"), str) or not body.get("id"):
        hard.append("缺少 id")
    if not isinstance(body.get("created"), int) or isinstance(body.get("created"), bool):
        hard.append("缺少整型 created")
    if not isinstance(body.get("usage"), dict):
        hard.append("缺少 usage")
    obj = body.get("object")
    if obj is None:
        soft.append("缺少 object 字段")
    elif obj != "chat.completion":
        soft.append(f"object={obj!r}（预期 chat.completion）")
    evidence["issues"] = hard + soft
    if hard:
        return fail("非流式响应结构不符合 GLM ChatCompletion 规范：" + "；".join(hard[:4]), evidence=evidence)
    if soft:
        return warn("非流式响应结构基本合规，但存在偏差：" + "；".join(soft), evidence=evidence)
    return ok("非流式响应结构合规（choices/message/finish_reason/id/created/usage）", evidence=evidence)


def check_rest_usage_nonstream(ctx: CheckContext) -> Outcome:
    r = ctx.chat([user("请只回复 OK。")], max_tokens=256, reasoning_effort="low")
    if not r.ok:
        return fail_from_result("非流式 usage 探测失败", r)
    evidence = brief(r)
    if not isinstance(r.usage, dict):
        return fail("非流式响应缺少 usage", evidence=evidence)
    p, c, t = r.prompt_tokens, r.completion_tokens, r.total_tokens
    if p is None or c is None or t is None:
        return fail("usage 缺少整数字段 prompt_tokens / completion_tokens / total_tokens", evidence=evidence)
    if t != p + c:
        return fail(f"usage.total_tokens({t}) != prompt_tokens({p}) + completion_tokens({c})", evidence=evidence)
    if p <= 0 or c <= 0:
        return fail(f"usage 数值异常：prompt_tokens={p}, completion_tokens={c}", evidence=evidence)
    return ok(f"非流式 usage 完整：prompt={p} completion={c} total={t}", evidence=evidence)


STREAM_SPECS: list[CheckSpec] = [
    CheckSpec("stream.sse.format", GROUP, "SSE 流格式与 [DONE]", check_sse_format, quick=True),
    CheckSpec("stream.reasoning_then_content", GROUP, "流式 reasoning_content 先于 content", check_stream_reasoning_then_content),
    CheckSpec("stream.usage.final", GROUP, "流式最终 usage 完整性", check_stream_usage_final),
    CheckSpec("stream.usage.details", GROUP, "流式 usage 明细（cached_tokens / reasoning_tokens）", check_stream_usage_details),
    CheckSpec("stream.chunk_include_usage", GROUP, "stream_options.chunk_include_usage 逐块用量", check_chunk_include_usage),
    CheckSpec("rest.response.shape", GROUP, "非流式响应结构", check_rest_response_shape),
    CheckSpec("rest.usage.nonstream", GROUP, "非流式 usage 完整性", check_rest_usage_nonstream),
]
