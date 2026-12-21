"""Long-context integrity check (needle retrieval at multiple depths)."""

from __future__ import annotations

import random
import re

from ..util import make_document, random_hex, truncate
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

GROUP = "longcontext"

_CODE_RE = re.compile(r"LC-[A-F0-9]{6}", re.IGNORECASE)


def check_needle_retrieval(ctx: CheckContext) -> Outcome:
    target_tokens = int(ctx.settings.get("long_context_tokens", 32000))
    filler_rng = random.Random(ctx.seed ^ 0xC0FFEE)
    doc = make_document(target_tokens, filler_rng)
    lines = doc.splitlines()
    codes: list[str] = []
    while len(codes) < 3:
        code = "LC-" + random_hex(ctx.rng, 6)
        if code not in codes:
            codes.append(code)
    depths = [0.15, 0.50, 0.85]
    positions = [max(0, min(len(lines) - 1, int(len(lines) * depth))) for depth in depths]
    for pos, code in sorted(zip(positions, codes), key=lambda pair: pair[0], reverse=True):
        lines.insert(pos, f"审计记录：校验码 {code} 已登记。")
    doc_text = "\n".join(lines)

    prompt = (
        "下面是一份长文档，请阅读后回答。\n\n"
        "<document>\n"
        + doc_text
        + "\n</document>\n\n"
        "文档中出现了 3 个不同的校验码（格式为 LC- 加 6 位大写十六进制字符）。"
        "请按出现顺序列出这 3 个校验码，用英文逗号分隔，只输出校验码。"
    )
    r = ctx.chat([user(prompt)], max_tokens=1024, reasoning_effort="low")
    if not r.ok:
        return fail_from_result("长上下文请求失败", r)
    found_raw = [m.upper() for m in _CODE_RE.findall(r.content or "")]
    found: list[str] = []
    for code in found_raw:
        if code not in found:
            found.append(code)
    evidence = {
        "target_tokens": target_tokens,
        "estimated_doc_tokens": len(doc_text) // 4,
        "depths": depths,
        "expected_codes": codes,
        "found_codes": found,
        "reported_prompt_tokens": r.prompt_tokens,
        "finish_reason": r.finish_reason,
        "content": truncate(r.content, 300),
        "http": r.status,
    }
    if r.finish_reason == "model_context_window_exceeded":
        return fail(
            "长上下文请求返回 finish_reason=model_context_window_exceeded（超过上下文窗口）",
            evidence=evidence,
            signals=["长上下文超出模型窗口"],
        )
    if found != codes:
        p_report = r.prompt_tokens
        billed_full = p_report is not None and p_report >= target_tokens * 0.7
        return fail(
            f"长上下文校验码找回失败：期望 {codes}，实际 {found}",
            evidence=evidence,
            signals=["长上下文校验码未找回"],
            downgrade_to="C" if billed_full else None,
        )
    p = r.prompt_tokens
    if p is not None and p < target_tokens * 0.4:
        return warn(
            f"找回全部校验码，但上报 prompt_tokens={p} 远低于目标长度 {target_tokens}，疑似截断或计量异常",
            evidence=evidence,
            signals=["长上下文上报 prompt_tokens 偏低"],
        )
    return ok(
        f"长上下文校验码全部找回（3 个深度 {depths}，上报 prompt_tokens={p}）",
        evidence=evidence,
    )


LONGCONTEXT_SPECS: list[CheckSpec] = [
    CheckSpec("longcontext.needle_retrieval", GROUP, "长上下文多深度校验码找回", check_needle_retrieval),
]
