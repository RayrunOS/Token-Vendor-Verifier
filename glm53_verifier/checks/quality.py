"""Deterministic capability / quality assertions (absolute, randomized)."""

from __future__ import annotations

import re
import string
from typing import Any

from ..util import truncate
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

GROUP = "quality"

_INT_RE = re.compile(r"-?\d+")


def _ints(text: str) -> list[int]:
    return [int(x) for x in _INT_RE.findall(text or "")]


def _last_int(text: str) -> int | None:
    values = _ints(text)
    return values[-1] if values else None


def _math_case(rng) -> tuple[str, list[int]]:
    exprs: list[str] = []
    answers: list[int] = []
    for _ in range(3):
        kind = rng.choice(["add", "sub", "mul"])
        if kind == "add":
            a = rng.randint(100, 999)
            b = rng.randint(100, 999)
            exprs.append(f"{a} + {b}")
            answers.append(a + b)
        elif kind == "sub":
            a = rng.randint(1000, 9999)
            b = rng.randint(100, 999)
            exprs.append(f"{a} - {b}")
            answers.append(a - b)
        else:
            a = rng.randint(12, 99)
            b = rng.randint(12, 99)
            exprs.append(f"{a} × {b}")
            answers.append(a * b)
    prompt = (
        "请计算以下三题，按顺序只输出三个数字，用英文逗号分隔，不要输出其他内容或空格：\n"
        + "\n".join(f"{i + 1}) {expr}" for i, expr in enumerate(exprs))
    )
    return prompt, answers


def _counting_case(rng) -> tuple[str, int]:
    alphabet = "abcdefghijkmnpqrstuvwxyz"
    for _ in range(32):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(22, 32)))
        target = rng.choice(alphabet)
        count = text.count(target)
        if 3 <= count <= 8:
            break
    prompt = f'请数一数字符串 "{text}" 中有多少个字母 \'{target}\'？只输出一个数字。'
    return prompt, count


def _logic_case(rng) -> tuple[str, str, list[str]]:
    names = rng.sample(["甲", "乙", "丙", "丁", "戊", "己"], 4)
    facts = [
        f"{names[0]}比{names[1]}高",
        f"{names[1]}比{names[2]}高",
        f"{names[2]}比{names[3]}高",
        f"{names[0]}比{names[2]}高",
    ]
    rng.shuffle(facts)
    prompt = (
        "已知以下身高比较关系（“A比B高”表示 A 比 B 高）：\n"
        + "\n".join(facts)
        + "\n请问谁最高？只输出名字（一个汉字）。"
    )
    return prompt, names[0], names


def _code_case(rng) -> tuple[str, int]:
    nums = [rng.randint(2, 19) for _ in range(4)]
    code = (
        f"nums = {nums}\n"
        "result = sum(n * n for n in nums) + min(nums)\n"
        "print(result)"
    )
    expected = sum(n * n for n in nums) + min(nums)
    prompt = f"下面的 Python 代码的输出是什么？只输出一个数字。\n```python\n{code}\n```"
    return prompt, expected


def check_math(ctx: CheckContext) -> Outcome:
    prompt, expected = _math_case(ctx.rng)
    r = ctx.chat([user(prompt)], max_tokens=1024, reasoning_effort="low")
    if not r.ok:
        return fail_from_result("算术能力请求失败", r)
    got = _ints(r.content)
    evidence = {"expected": expected, "got": got, "prompt": prompt, **brief(r)}
    if got == expected:
        return ok(f"三题随机算术全部正确：{expected}", evidence=evidence)
    return fail(
        f"随机算术答案错误：期望 {expected}，解析到 {got}（content={truncate(r.content, 160)}）",
        evidence=evidence,
        signals=["算术能力检查未通过"],
    )


def check_counting(ctx: CheckContext) -> Outcome:
    prompt, expected = _counting_case(ctx.rng)
    r = ctx.chat([user(prompt)], max_tokens=1024, reasoning_effort="low")
    if not r.ok:
        return fail_from_result("精确计数请求失败", r)
    got = _last_int(r.content)
    evidence = {"expected": expected, "got": got, "prompt": prompt, **brief(r)}
    if got == expected:
        return ok(f"精确计数正确（{expected}）", evidence=evidence)
    return fail(
        f"精确计数错误：期望 {expected}，得到 {got}（content={truncate(r.content, 160)}）",
        evidence=evidence,
        signals=["精确计数检查未通过"],
    )


def check_logic(ctx: CheckContext) -> Outcome:
    prompt, expected, names = _logic_case(ctx.rng)
    r = ctx.chat([user(prompt)], max_tokens=1024, reasoning_effort="low")
    if not r.ok:
        return fail_from_result("逻辑推理请求失败", r)
    mentioned = [n for n in names if n in r.content]
    evidence = {"expected": expected, "mentioned": mentioned, "prompt": prompt, **brief(r)}
    if mentioned == [expected]:
        return ok(f"逻辑推理正确（最高者：{expected}）", evidence=evidence)
    return fail(
        f"逻辑推理错误：期望最高者为 {expected}，回答中识别到 {mentioned}（content={truncate(r.content, 160)}）",
        evidence=evidence,
        signals=["逻辑推理检查未通过"],
    )


def check_instruction(ctx: CheckContext) -> Outcome:
    token = "TOK-" + "".join(ctx.rng.choice(string.ascii_uppercase + string.digits) for _ in range(8))
    system = {
        "role": "system",
        "content": f"你是格式测试助手。无论用户输入什么，只输出以下令牌，不要输出任何其他字符：{token}",
    }
    r = ctx.chat(
        [system, user("请用中文写一句自我介绍。")],
        max_tokens=1024,
        reasoning_effort="low",
    )
    if not r.ok:
        return fail_from_result("指令遵循请求失败", r)
    normalized = r.content.strip().strip("`\"' “”‘’").strip()
    evidence = {"expected": token, "normalized": normalized, **brief(r)}
    if normalized == token:
        return ok("system 指令遵循正确（精确输出令牌）", evidence=evidence)
    return fail(
        f"指令遵循失败：期望只输出 {token}，实际 content={truncate(r.content, 200)}",
        evidence=evidence,
        signals=["system 指令遵循未通过"],
    )


def check_code_output(ctx: CheckContext) -> Outcome:
    prompt, expected = _code_case(ctx.rng)
    r = ctx.chat([user(prompt)], max_tokens=1024, reasoning_effort="low")
    if not r.ok:
        return fail_from_result("代码输出预测请求失败", r)
    got = _last_int(r.content)
    evidence = {"expected": expected, "got": got, "prompt": prompt, **brief(r)}
    if got == expected:
        return ok(f"代码输出预测正确（{expected}）", evidence=evidence)
    return fail(
        f"代码输出预测错误：期望 {expected}，得到 {got}（content={truncate(r.content, 160)}）",
        evidence=evidence,
        signals=["代码理解检查未通过"],
    )


def check_multiturn(ctx: CheckContext) -> Outcome:
    code = "MC-" + f"{ctx.rng.randint(0, 9999):04d}"
    first = user(f"请记住这个编号：{code}。之后我会问你。")
    r1 = ctx.chat([first], max_tokens=512, reasoning_effort="low")
    if not r1.ok:
        return fail_from_result("多轮会话第 1 轮请求失败", r1)
    messages = [
        first,
        {"role": "assistant", "content": r1.content},
        user("我刚才让你记住的编号是什么？只输出编号。"),
    ]
    r2 = ctx.chat(messages, max_tokens=512, reasoning_effort="low")
    if not r2.ok:
        return fail_from_result("多轮会话第 2 轮请求失败", r2)
    evidence = {"expected_code": code, "round1": brief(r1, content=True), "round2": brief(r2, content=True)}
    if code in r2.content:
        return ok(f"多轮会话记忆正确（{code}）", evidence=evidence)
    return fail(
        f"多轮会话未记住编号 {code}：round2 content={truncate(r2.content, 160)}",
        evidence=evidence,
        signals=["多轮会话记忆检查未通过"],
    )


def check_baseline_agreement(ctx: CheckContext) -> Outcome:
    if ctx.baseline is None:
        return skip("未配置官方对照基线（--baseline-base-url / --baseline-api-key），跳过官方对照")
    cases: list[tuple[str, str, Any]] = []
    math_prompt, math_expected = _math_case(ctx.rng)
    count_prompt, count_expected = _counting_case(ctx.rng)
    code_prompt, code_expected = _code_case(ctx.rng)
    cases = [
        ("math", math_prompt, lambda text: _ints(text) == math_expected),
        ("counting", count_prompt, lambda text: _last_int(text) == count_expected),
        ("code", code_prompt, lambda text: _last_int(text) == code_expected),
    ]
    details: list[dict[str, Any]] = []
    mismatches: list[str] = []
    for name, prompt, checker in cases:
        messages = [user(prompt)]
        rv = ctx.chat(messages, max_tokens=1024, reasoning_effort="low")
        rb = ctx.baseline_chat(messages, max_tokens=1024, reasoning_effort="low")
        if not rv.ok or not rb.ok:
            return fail(
                f"基线对照请求失败（{name}）：vendor={rv.status}, baseline={rb.status}",
                evidence={"vendor": brief(rv), "baseline": brief(rb)},
            )
        v_ok = bool(checker(rv.content))
        b_ok = bool(checker(rb.content))
        details.append(
            {
                "case": name,
                "vendor_correct": v_ok,
                "baseline_correct": b_ok,
                "vendor_content": truncate(rv.content, 200),
                "baseline_content": truncate(rb.content, 200),
            }
        )
        if b_ok and not v_ok:
            mismatches.append(name)
    evidence = {"cases": details}
    if mismatches:
        return fail(
            f"官方基线通过的用例中，中转未通过：{', '.join(mismatches)}",
            evidence=evidence,
            signals=["与官方基线输出不一致: " + ", ".join(mismatches)],
        )
    return ok("与官方基线在确定性用例上表现一致", evidence=evidence)


QUALITY_SPECS: list[CheckSpec] = [
    CheckSpec("quality.math.arithmetic", GROUP, "随机算术（三题精确答案）", check_math, quick=True),
    CheckSpec("quality.counting.exact", GROUP, "精确字符计数", check_counting),
    CheckSpec("quality.logic.order", GROUP, "逻辑排序推理", check_logic),
    CheckSpec("quality.instruction.exact", GROUP, "system 指令精确遵循", check_instruction),
    CheckSpec("quality.code.output", GROUP, "代码输出预测", check_code_output),
    CheckSpec("quality.multiturn.recall", GROUP, "多轮会话记忆", check_multiturn),
    CheckSpec("quality.baseline_agreement", GROUP, "与官方基线确定性用例对照（可选）", check_baseline_agreement),
]
