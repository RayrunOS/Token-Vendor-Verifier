"""Scoring, grading and downgrade rules."""

from __future__ import annotations

from typing import Any

from .checks.base import CheckResult, STATUS_ERROR, STATUS_FAIL, STATUS_PASS, STATUS_SKIP, STATUS_WARN

GROUP_META: dict[str, dict[str, Any]] = {
    "params": {"title": "参数与思考契约", "weight": 15},
    "features": {"title": "GLM-5.3 专项能力", "weight": 20},
    "stream": {"title": "流式与接口契约", "weight": 10},
    "cache": {"title": "上下文缓存", "weight": 10},
    "metering": {"title": "Token 计量", "weight": 10},
    "identity": {"title": "身份特征", "weight": 5},
    "quality": {"title": "能力质量", "weight": 20},
    "longcontext": {"title": "长上下文", "weight": 5},
    "protocols": {"title": "协议兼容", "weight": 5},
}

GRADE_ORDER = {"A": 3, "B": 2, "C": 1, "D": 0}


def grade_from_score(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 65:
        return "C"
    return "D"


def cap_grade(grade: str, cap: str) -> str:
    if GRADE_ORDER.get(cap, 3) < GRADE_ORDER.get(grade, 3):
        return cap
    return grade


def _status_value(status: str) -> float | None:
    if status == STATUS_PASS:
        return 1.0
    if status == STATUS_WARN:
        return 0.5
    if status in (STATUS_FAIL, STATUS_ERROR):
        return 0.0
    return None  # skip


def compute_summary(results: list[CheckResult], preset: str = "") -> dict[str, Any]:
    counts = {STATUS_PASS: 0, STATUS_WARN: 0, STATUS_FAIL: 0, STATUS_SKIP: 0, STATUS_ERROR: 0}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1

    dimensions: list[dict[str, Any]] = []
    total_weight = 0.0
    weighted_score = 0.0
    for group, meta in GROUP_META.items():
        group_results = [r for r in results if r.group == group]
        executed = [r for r in group_results if _status_value(r.status) is not None]
        if not executed:
            if group_results:
                dimensions.append(
                    {
                        "id": group,
                        "title": meta["title"],
                        "weight": meta["weight"],
                        "score": None,
                        "counts": _count(group_results),
                        "skipped": True,
                    }
                )
            continue
        value_sum = sum(_status_value(r.status) or 0.0 for r in executed)
        score = 100.0 * value_sum / len(executed)
        weight = float(meta["weight"])
        total_weight += weight
        weighted_score += score * weight
        dimensions.append(
            {
                "id": group,
                "title": meta["title"],
                "weight": meta["weight"],
                "score": round(score, 1),
                "counts": _count(group_results),
                "skipped": False,
            }
        )

    overall = round(weighted_score / total_weight, 1) if total_weight > 0 else 0.0
    raw_grade = grade_from_score(overall) if total_weight > 0 else "D"
    grade = raw_grade
    downgrades: list[dict[str, str]] = []

    for r in results:
        if r.status in (STATUS_FAIL, STATUS_ERROR):
            if r.downgrade_to:
                cap = r.downgrade_to
                new_grade = cap_grade(grade, cap)
                if new_grade != grade:
                    downgrades.append(
                        {"check": r.id, "cap": cap, "reason": f"{r.title}：{r.message}"}
                    )
                grade = new_grade
            elif r.group == "params":
                new_grade = cap_grade(grade, "C")
                if new_grade != grade:
                    downgrades.append(
                        {
                            "check": r.id,
                            "cap": "C",
                            "reason": f"参数/思考契约不通过：{r.title}：{r.message}",
                        }
                    )
                grade = new_grade

    executed_all = [r for r in results if _status_value(r.status) is not None]
    if executed_all:
        failed = sum(1 for r in executed_all if r.status in (STATUS_FAIL, STATUS_ERROR))
        fail_rate = failed / len(executed_all)
        if fail_rate >= 0.5:
            new_grade = cap_grade(grade, "D")
            if new_grade != grade:
                downgrades.append(
                    {"check": "*", "cap": "D", "reason": f"大面积失败：{failed}/{len(executed_all)} 项未通过"}
                )
            grade = new_grade
        elif fail_rate >= 0.3:
            new_grade = cap_grade(grade, "C")
            if new_grade != grade:
                downgrades.append(
                    {"check": "*", "cap": "C", "reason": f"失败比例较高：{failed}/{len(executed_all)} 项未通过"}
                )
            grade = new_grade

    signals: list[str] = []
    seen: set[str] = set()
    for r in results:
        if r.status in (STATUS_FAIL, STATUS_ERROR, STATUS_WARN):
            for sig in r.signals:
                if sig not in seen:
                    seen.add(sig)
                    signals.append(sig)

    return {
        "score": overall,
        "raw_grade": raw_grade,
        "grade": grade,
        "preset": preset,
        "counts": {
            "pass": counts.get(STATUS_PASS, 0),
            "warn": counts.get(STATUS_WARN, 0),
            "fail": counts.get(STATUS_FAIL, 0),
            "skip": counts.get(STATUS_SKIP, 0),
            "error": counts.get(STATUS_ERROR, 0),
            "total": len(results),
        },
        "dimensions": dimensions,
        "downgrades": downgrades,
        "signals": signals,
    }


def _count(results: list[CheckResult]) -> dict[str, int]:
    out = {"pass": 0, "warn": 0, "fail": 0, "skip": 0, "error": 0}
    for r in results:
        out[r.status] = out.get(r.status, 0) + 1
    return out
