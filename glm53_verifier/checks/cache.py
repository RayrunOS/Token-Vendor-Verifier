"""Implicit prompt-cache behavior checks (GLM context caching)."""

from __future__ import annotations

import random
import time
import uuid

from .base import (
    CheckContext,
    CheckSpec,
    Outcome,
    brief,
    fail,
    fail_from_result,
    ok,
    system,
    user,
    warn,
)
from ..util import make_filler_text

GROUP = "cache"


def _long_prefix(ctx: CheckContext, tag: str) -> str:
    target = int(ctx.settings.get("cache_prefix_tokens", 9000))
    rng = random.Random()
    return (
        make_filler_text(target, rng)
        + f"\n<!-- run-nonce {uuid.uuid4().hex} tag={tag} -->\n"
    )


def _cache_probe(ctx: CheckContext) -> dict:
    if "cache_probe" in ctx.state:
        return ctx.state["cache_probe"]
    wait = float(ctx.settings.get("cache_wait", 3.0))
    prefix = _long_prefix(ctx, "probe")
    msgs1 = [system(prefix), user("请只回复：已阅读。")]
    msgs2 = [system(prefix), user("请只回复：收到。")]
    msgs3 = [system(prefix), user("请只回复：明白。")]
    info: dict = {
        "prefix": prefix,
        "msgs1": msgs1,
        "msgs2": msgs2,
        "msgs3": msgs3,
        "wait": wait,
        "prefix_tokens_target": int(ctx.settings.get("cache_prefix_tokens", 9000)),
        "r1": None,
        "r2": None,
        "r3": None,
    }
    r1 = ctx.chat(msgs1, max_tokens=64, reasoning_effort="low")
    info["r1"] = r1
    if r1.ok:
        if wait > 0:
            time.sleep(wait)
        r2 = ctx.chat(msgs2, max_tokens=64, reasoning_effort="low")
        info["r2"] = r2
        if r2.ok and not (r2.cached_tokens or 0) > 0:
            if wait > 0:
                time.sleep(wait)
            info["r3"] = ctx.chat(msgs3, max_tokens=64, reasoning_effort="low")
    ctx.state["cache_probe"] = info
    return info


def _baseline_cache(ctx: CheckContext, info: dict) -> dict | None:
    if ctx.baseline is None:
        return None
    if "baseline_cache" in info:
        return info["baseline_cache"]
    wait = float(info.get("wait", 0.0))
    b1 = ctx.baseline_chat(info["msgs1"], max_tokens=64, reasoning_effort="low")
    b2 = None
    if b1.ok:
        if wait > 0:
            time.sleep(wait)
        b2 = ctx.baseline_chat(info["msgs2"], max_tokens=64, reasoning_effort="low")
    result = {
        "warm_ok": b1.ok,
        "hit_ok": bool(b2 and b2.ok),
        "prompt_tokens": b2.prompt_tokens if b2 else None,
        "cached_tokens": b2.cached_tokens if b2 else None,
        "error": None if b1.ok else b1.error_text(),
    }
    info["baseline_cache"] = result
    return result


def check_cache_implicit_hit(ctx: CheckContext) -> Outcome:
    info = _cache_probe(ctx)
    r1 = info.get("r1")
    r2 = info.get("r2")
    r3 = info.get("r3")
    if r1 is None:
        return fail("缓存探测未执行")
    if not r1.ok:
        return fail_from_result("缓存预热请求失败", r1)
    candidates = [r for r in (r2, r3) if r is not None and r.ok]
    if not candidates:
        return fail_from_result("缓存复用请求失败", r2 or r1)
    best = max(candidates, key=lambda r: r.cached_tokens or 0)
    p1 = r1.prompt_tokens
    p2 = best.prompt_tokens
    cached = best.cached_tokens or 0
    ratio = (cached / p2) if (p2 and p2 > 0) else 0.0
    baseline = _baseline_cache(ctx, info)
    evidence = {
        "warm": brief(r1, content=False, reasoning=False),
        "hit": brief(best, content=False, reasoning=False),
        "prompt_tokens_warm": p1,
        "prompt_tokens_hit": p2,
        "cached_tokens": cached,
        "cache_ratio": round(ratio, 4),
        "prefix_tokens_target": info.get("prefix_tokens_target"),
        "baseline": baseline,
    }
    if cached > 0:
        if ratio < 0.25:
            return warn(
                f"第二次相同长前缀请求命中缓存，但 cached_tokens={cached}/{p2} 占比偏低（{ratio:.1%}）",
                evidence=evidence,
            )
        if baseline and baseline.get("hit_ok") and not (baseline.get("cached_tokens") or 0) > 0:
            # vendor hit while baseline didn't: still fine for vendor
            pass
        return ok(
            f"隐式缓存命中：cached_tokens={cached}/{p2}（{ratio:.1%}）",
            evidence=evidence,
        )
    if baseline is not None:
        if baseline.get("hit_ok") and (baseline.get("cached_tokens") or 0) > 0:
            return fail(
                f"第二次相同长前缀请求未见 cached_tokens（官方基线命中 {baseline.get('cached_tokens')}），"
                "疑似未透传或未实现上下文缓存",
                evidence=evidence,
                signals=["官方基线命中缓存而中转未命中"],
                downgrade_to="C",
            )
        if baseline.get("hit_ok"):
            return warn(
                "第二次相同长前缀请求与官方基线均未观察到缓存命中（可能受缓存时间窗口影响，建议间隔复测）",
                evidence=evidence,
            )
    return fail(
        "第二次相同长前缀请求未见 cached_tokens（usage.prompt_tokens_details.cached_tokens 为 0 或缺失），"
        "未观察到隐式上下文缓存",
        evidence=evidence,
        signals=["相同长前缀未命中缓存"],
    )


def check_cache_prompt_tokens_stable(ctx: CheckContext) -> Outcome:
    info = _cache_probe(ctx)
    r1 = info.get("r1")
    r2 = info.get("r2")
    if r1 is None or r2 is None:
        return fail("缓存探测未执行或请求失败", evidence={})
    if not r1.ok:
        return fail_from_result("缓存预热请求失败", r1)
    if not r2.ok:
        return fail_from_result("缓存复用请求失败", r2)
    p1, p2 = r1.prompt_tokens, r2.prompt_tokens
    evidence = {"prompt_tokens_warm": p1, "prompt_tokens_hit": p2, "cached_tokens": r2.cached_tokens}
    if p1 is None or p2 is None:
        return fail("usage 缺少 prompt_tokens，无法核对缓存计量", evidence=evidence)
    if p1 <= 0:
        return fail(f"prompt_tokens={p1} 异常", evidence=evidence)
    diff = abs(p2 - p1) / p1
    if diff <= 0.05:
        return ok(f"缓存请求前后 prompt_tokens 稳定（{p1} vs {p2}）", evidence=evidence)
    if diff <= 0.20:
        return warn(f"缓存请求前后 prompt_tokens 存在 {diff:.1%} 差异（{p1} vs {p2}）", evidence=evidence)
    return fail(
        f"缓存命中后 prompt_tokens 变化过大（{p1} -> {p2}，{diff:.1%}），"
        "疑似仅上报未缓存部分或计量不一致",
        evidence=evidence,
        signals=["缓存前后 prompt_tokens 不一致"],
        downgrade_to="C",
    )


def check_cache_prefix_sensitivity(ctx: CheckContext) -> Outcome:
    prefix = _long_prefix(ctx, "unique")
    r = ctx.chat(
        [system(prefix), user("请只回复：已阅读。")],
        max_tokens=64,
        reasoning_effort="low",
    )
    if not r.ok:
        return fail_from_result("全新前缀请求失败", r)
    p = r.prompt_tokens
    cached = r.cached_tokens
    evidence = brief(r, content=False, reasoning=False)
    if p is None:
        return fail("usage 缺少 prompt_tokens", evidence=evidence)
    if cached is None:
        return warn("usage 缺少 prompt_tokens_details.cached_tokens，无法核对缓存指标真实性", evidence=evidence)
    if cached > max(16, int(p * 0.10)):
        return warn(
            f"全新随机前缀首次请求报告 cached_tokens={cached}/{p}，疑似缓存命中指标不真实",
            evidence=evidence,
            signals=["全新前缀报告缓存命中（疑似伪造）"],
        )
    return ok(f"全新随机前缀 cached_tokens={cached}/{p}，符合预期", evidence=evidence)


def check_cache_stream_hit(ctx: CheckContext) -> Outcome:
    wait = float(ctx.settings.get("cache_wait", 3.0))
    prefix = _long_prefix(ctx, "stream")
    msgs_warm = [system(prefix), user("请只回复：已阅读。")]
    msgs_stream = [system(prefix), user("请只回复：收到。")]
    r1 = ctx.chat(msgs_warm, max_tokens=64, reasoning_effort="low")
    if not r1.ok:
        return fail_from_result("流式缓存预热请求失败", r1)
    if wait > 0:
        time.sleep(wait)
    r2 = ctx.chat(msgs_stream, stream=True, max_tokens=64, reasoning_effort="low")
    if not r2.ok:
        return fail_from_result("流式缓存请求失败", r2)
    cached = r2.cached_tokens or 0
    best = r2
    if cached <= 0:
        if wait > 0:
            time.sleep(wait)
        r3 = ctx.chat(
            [system(prefix), user("请只回复：明白。")],
            stream=True,
            max_tokens=64,
            reasoning_effort="low",
        )
        if r3.ok and (r3.cached_tokens or 0) > cached:
            best = r3
            cached = r3.cached_tokens or 0
    p = best.prompt_tokens
    ratio = (cached / p) if (p and p > 0) else 0.0
    evidence = {
        "warm_prompt_tokens": r1.prompt_tokens,
        "stream_prompt_tokens": p,
        "cached_tokens": cached,
        "cache_ratio": round(ratio, 4),
        "usage_source": best.usage_source,
        **brief(best, content=False, reasoning=False),
    }
    if cached > 0:
        if ratio < 0.25:
            return warn(
                f"流式请求命中缓存但占比偏低：cached_tokens={cached}/{p}（{ratio:.1%}）",
                evidence=evidence,
            )
        return ok(f"流式请求 usage 正确上报缓存命中：cached_tokens={cached}/{p}（{ratio:.1%}）", evidence=evidence)
    return fail(
        "流式请求未在 usage 中报告 cached_tokens（预热后的相同长前缀应命中缓存）",
        evidence=evidence,
        signals=["流式 usage 未上报缓存命中"],
    )


CACHE_SPECS: list[CheckSpec] = [
    CheckSpec("cache.implicit_hit", GROUP, "隐式上下文缓存命中", check_cache_implicit_hit),
    CheckSpec("cache.prompt_tokens_stable", GROUP, "缓存前后 prompt_tokens 稳定", check_cache_prompt_tokens_stable),
    CheckSpec("cache.prefix_sensitivity", GROUP, "全新前缀不应报告缓存命中", check_cache_prefix_sensitivity),
    CheckSpec("cache.stream_hit", GROUP, "流式响应缓存命中", check_cache_stream_hit),
]
