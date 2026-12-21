"""Token metering consistency checks."""

from __future__ import annotations

import random

from ..util import make_filler_text
from .base import (
    CheckContext,
    CheckSpec,
    Outcome,
    brief,
    fail,
    fail_from_result,
    ok,
    skip,
    user,
    warn,
)

GROUP = "metering"


def check_repeat_stable(ctx: CheckContext) -> Outcome:
    messages = [user("请只回复 OK。")]
    r1 = ctx.chat(messages, max_tokens=256, reasoning_effort="low")
    r2 = ctx.chat(messages, max_tokens=256, reasoning_effort="low")
    if not r1.ok:
        return fail_from_result("第 1 次重复计量请求失败", r1)
    if not r2.ok:
        return fail_from_result("第 2 次重复计量请求失败", r2)
    p1, p2 = r1.prompt_tokens, r2.prompt_tokens
    evidence = {
        "first": brief(r1, content=False),
        "second": brief(r2, content=False),
        "prompt_tokens": [p1, p2],
    }
    if p1 is None or p2 is None:
        return fail("usage 缺少 prompt_tokens", evidence=evidence)
    if p1 == p2:
        return ok(f"两次相同请求 prompt_tokens 一致（{p1}）", evidence=evidence)
    diff = abs(p1 - p2) / max(1, max(p1, p2))
    if diff <= 0.05:
        return warn(f"两次相同请求 prompt_tokens 有轻微差异（{p1} vs {p2}）", evidence=evidence)
    return fail(
        f"两次相同请求 prompt_tokens 不一致：{p1} vs {p2}（偏差 {diff:.1%}）",
        evidence=evidence,
        signals=["相同请求 prompt_tokens 不稳定"],
        downgrade_to="C" if diff > 0.20 else None,
    )


def check_length_scaling(ctx: CheckContext) -> Outcome:
    rng = random.Random(ctx.seed ^ 0x5A5A)
    sizes = [0, 500, 1500]
    prompts = []
    for size in sizes:
        text = "请只回复 OK。"
        if size > 0:
            text += "\n\n" + make_filler_text(size, rng)
        prompts.append([user(text)])
    results = []
    for idx, messages in enumerate(prompts):
        r = ctx.chat(messages, max_tokens=64, reasoning_effort="low")
        if not r.ok:
            return fail_from_result(f"长度缩放第 {idx + 1} 个请求失败", r)
        results.append(r)
    values = [r.prompt_tokens for r in results]
    evidence = {
        "target_added_tokens": [0, 500, 1500],
        "prompt_tokens": values,
        "details": [brief(r, content=False, reasoning=False) for r in results],
    }
    if any(v is None for v in values):
        return fail("usage 缺少 prompt_tokens，无法核对长度缩放", evidence=evidence)
    p0, p1, p2 = values  # type: ignore[misc]
    d1 = p1 - p0
    d2 = p2 - p1
    if d1 <= 0 or d2 <= 0:
        return fail(
            f"prompt_tokens 未随输入长度单调增长：{p0} -> {p1} -> {p2}",
            evidence=evidence,
            signals=["prompt_tokens 未随输入长度增长"],
        )
    if d1 < 0.25 * 500 or d2 < 0.25 * 1000 or d1 > 3.0 * 500 or d2 > 3.0 * 1000:
        return fail(
            f"prompt_tokens 增量与输入长度明显不成比例：d1={d1}（~500 期望），d2={d2}（~1000 期望）",
            evidence=evidence,
            signals=["prompt_tokens 与输入长度不成比例"],
        )
    ratio = d2 / d1
    if not (1.2 <= ratio <= 4.0):
        return fail(
            f"prompt_tokens 增量比例异常：d2/d1={ratio:.2f}（预期约 2.0）",
            evidence=evidence,
            signals=["prompt_tokens 增量比例异常"],
        )
    return ok(
        f"prompt_tokens 随输入长度合理增长：{p0} -> {p1} -> {p2}（d1={d1}, d2={d2}）",
        evidence=evidence,
    )


def check_baseline_ratio(ctx: CheckContext) -> Outcome:
    if ctx.baseline is None:
        return skip("未配置官方对照基线（--baseline-base-url / --baseline-api-key），跳过官方对照")
    rng = random.Random(ctx.seed ^ 0xBEEF)
    sizes = [0, 800, 2000]
    ratios: list[float] = []
    probes: list[dict] = []
    for size in sizes:
        text = "请只回复 OK。"
        if size > 0:
            text += "\n\n" + make_filler_text(size, rng)
        messages = [user(text)]
        rv = ctx.chat(messages, max_tokens=64, reasoning_effort="low")
        if not rv.ok:
            return fail_from_result(f"中转侧长度 {size} 的请求失败", rv)
        rb = ctx.baseline_chat(messages, max_tokens=64, reasoning_effort="low")
        if not rb.ok:
            return skip(
                f"官方基线请求失败，无法对照：HTTP {rb.status} {rb.error_text()[:160]}",
                detail="请检查 --baseline-base-url / --baseline-api-key / --baseline-model",
            )
        vp, bp = rv.prompt_tokens, rb.prompt_tokens
        probes.append(
            {
                "added_tokens": size,
                "vendor_prompt_tokens": vp,
                "baseline_prompt_tokens": bp,
            }
        )
        if vp is None or bp is None or bp <= 0:
            return fail("usage 缺少 prompt_tokens，无法与官方基线对比", evidence={"probes": probes})
        ratios.append(vp / bp)
    evidence = {"probes": probes, "ratios": [round(r, 4) for r in ratios]}
    worst = max(abs(r - 1.0) for r in ratios)
    if all(0.9 <= r <= 1.1 for r in ratios):
        return ok(f"与官方基线 prompt_tokens 比值一致：{[round(r, 3) for r in ratios]}", evidence=evidence)
    if worst <= 0.15:
        return warn(f"与官方基线 prompt_tokens 存在偏差：{[round(r, 3) for r in ratios]}", evidence=evidence)
    return fail(
        f"与官方基线 prompt_tokens 比值偏离过大：{[round(r, 3) for r in ratios]}（允许范围 0.85~1.15）",
        evidence=evidence,
        signals=["Token 计量与官方基线偏差过大"],
        downgrade_to="C",
    )


METERING_SPECS: list[CheckSpec] = [
    CheckSpec("metering.repeat_stable", GROUP, "相同请求 prompt_tokens 稳定", check_repeat_stable),
    CheckSpec("metering.length_scaling", GROUP, "prompt_tokens 随输入长度缩放", check_length_scaling),
    CheckSpec("metering.baseline_ratio", GROUP, "与官方基线 prompt_tokens 比值（可选）", check_baseline_ratio),
]
