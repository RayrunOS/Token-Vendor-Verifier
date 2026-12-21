"""Report rendering (JSON + Markdown)."""

from __future__ import annotations

import json
from typing import Any

from .util import TOOL_NAME, VERSION, now_iso, truncate

STATUS_ICONS = {
    "pass": "✅",
    "warn": "⚠️",
    "fail": "❌",
    "skip": "⏭️",
    "error": "💥",
}

STATUS_LABELS = {
    "pass": "通过",
    "warn": "警告",
    "fail": "失败",
    "skip": "跳过",
    "error": "错误",
}


def build_report(
    results: list[dict[str, Any]],
    summary: dict[str, Any],
    target: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "tool": TOOL_NAME,
        "version": VERSION,
        "generated_at": now_iso(),
        "target": target,
        "summary": summary,
        "checks": results,
    }
    if extra:
        report.update(extra)
    return report


def report_to_json(report: dict[str, Any]) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2)


def _md_escape(text: Any, limit: int = 300) -> str:
    s = truncate(text, limit)
    return s.replace("|", "\\|")


def report_to_markdown(report: dict[str, Any]) -> str:
    summary = report.get("summary", {})
    target = report.get("target", {})
    checks = report.get("checks", [])
    lines: list[str] = []
    lines.append("# GLM-5.3 Vendor Verifier 检测报告")
    lines.append("")
    lines.append(f"- 工具：`{TOOL_NAME}` v{report.get('version', VERSION)}")
    lines.append(f"- 生成时间：{report.get('generated_at', '')}")
    lines.append(f"- 目标 Base URL：`{target.get('base_url', '')}`")
    lines.append(f"- 模型：`{target.get('model', '')}`")
    lines.append(f"- 检测预设：`{target.get('preset', '')}`")
    if target.get("baseline_configured"):
        lines.append(f"- 官方对照基线：已配置（模型 `{target.get('baseline_model', '')}`）")
    else:
        lines.append("- 官方对照基线：未配置")
    lines.append("")

    lines.append("## 结论")
    lines.append("")
    grade = summary.get("grade", "D")
    raw_grade = summary.get("raw_grade", grade)
    score = summary.get("score", 0.0)
    counts = summary.get("counts", {})
    if grade != raw_grade:
        lines.append(f"- 综合分：**{score}**（原始等级 {raw_grade}，经降级规则后最终等级 **{grade}**）")
    else:
        lines.append(f"- 综合分：**{score}**（等级 **{grade}**）")
    lines.append(
        f"- 用例统计：通过 {counts.get('pass', 0)} / 警告 {counts.get('warn', 0)} / "
        f"失败 {counts.get('fail', 0)} / 跳过 {counts.get('skip', 0)} / 错误 {counts.get('error', 0)}"
    )
    lines.append("")

    downgrades = summary.get("downgrades", [])
    if downgrades:
        lines.append("### 降级原因")
        lines.append("")
        for item in downgrades:
            lines.append(f"- 上限 **{item.get('cap')}**：{_md_escape(item.get('reason', ''), 400)}")
        lines.append("")

    signals = summary.get("signals", [])
    if signals:
        lines.append("### 异常信号")
        lines.append("")
        for sig in signals:
            lines.append(f"- {_md_escape(sig, 300)}")
        lines.append("")

    lines.append("## 维度得分")
    lines.append("")
    lines.append("| 维度 | 权重 | 得分 | 通过 | 警告 | 失败 | 跳过 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for dim in summary.get("dimensions", []):
        dcounts = dim.get("counts", {})
        score_text = "—" if dim.get("score") is None else f"{dim.get('score'):.1f}"
        lines.append(
            f"| {dim.get('title')} | {dim.get('weight')}% | {score_text} | "
            f"{dcounts.get('pass', 0)} | {dcounts.get('warn', 0)} | {dcounts.get('fail', 0) + dcounts.get('error', 0)} | "
            f"{dcounts.get('skip', 0)} |"
        )
    lines.append("")

    lines.append("## 检测明细")
    lines.append("")
    group_order: list[str] = []
    for chk in checks:
        if chk["group"] not in group_order:
            group_order.append(chk["group"])
    for group in group_order:
        group_checks = [c for c in checks if c["group"] == group]
        title = next(
            (d["title"] for d in summary.get("dimensions", []) if d["id"] == group),
            group,
        )
        lines.append(f"### {title} (`{group}`)")
        lines.append("")
        lines.append("| 状态 | 用例 | 结论 |")
        lines.append("| --- | --- | --- |")
        for chk in group_checks:
            icon = STATUS_ICONS.get(chk["status"], "•")
            label = STATUS_LABELS.get(chk["status"], chk["status"])
            lines.append(
                f"| {icon} {label} | `{chk['id']}` {_md_escape(chk.get('title', ''), 120)} | "
                f"{_md_escape(chk.get('message', ''), 300)} |"
            )
        lines.append("")
        for chk in group_checks:
            if chk["status"] in ("fail", "warn", "error"):
                detail = chk.get("detail")
                if detail:
                    lines.append(f"- `{chk['id']}` 详情：{_md_escape(detail, 500)}")
        lines.append("")

    lines.append("## 证据（失败/警告/错误用例）")
    lines.append("")
    for chk in checks:
        if chk["status"] not in ("fail", "warn", "error"):
            continue
        evidence_text = json.dumps(chk.get("evidence") or {}, ensure_ascii=False, indent=2)
        if len(evidence_text) > 3000:
            evidence_text = evidence_text[:2997] + "..."
        lines.append(f"<details><summary>{chk['id']} — {chk.get('title', '')}</summary>")
        lines.append("")
        lines.append("```json")
        lines.append(evidence_text)
        lines.append("```")
        lines.append("")
        lines.append("</details>")
        lines.append("")
    lines.append("")
    return "\n".join(lines)
