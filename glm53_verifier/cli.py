"""Command line entry point for the GLM-5.3 vendor verifier."""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from . import __version__
from .checks import ALL_SPECS, PRESET_NAMES, CheckContext, select_specs
from .client import GlmClient
from .mock import MockServer
from .report import (
    STATUS_ICONS,
    build_report,
    report_to_json,
    report_to_markdown,
)
from .runner import run_specs
from .scoring import compute_summary
from .util import TOOL_NAME, VERSION, load_dotenv, truncate

DEFAULT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"


def _env(*names: str, default: str = "") -> str:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


def sanitize_url(url: str) -> str:
    try:
        parts = urlsplit(url)
        if "@" in parts.netloc:
            host = parts.netloc.rsplit("@", 1)[1]
            return urlunsplit((parts.scheme, host, parts.path, parts.query, parts.fragment))
    except Exception:  # noqa: BLE001
        pass
    return url


def resolve_mock(url: str, servers: list[MockServer]) -> tuple[str, str | None, str | None, str | None]:
    """Return (real_base_url, responses_url, anthropic_url, mock_mode)."""
    if url.startswith("mock://"):
        mode = url.split("://", 1)[1].strip("/") or "official"
        if mode not in ("official", "relay"):
            raise ValueError(f"unknown mock mode: {mode!r} (expected official or relay)")
        server = MockServer(mode).start()
        servers.append(server)
        return server.base_url, server.responses_url, server.anthropic_url, mode
    return url.rstrip("/"), None, None, None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="glm53-verify",
        description="GLM-5.3 Vendor Verifier：对任意宣称提供 glm-5.3 的 API 端点做契约、能力与身份核验",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例：
  python3 verify.py --demo official --preset quick
  python3 verify.py --base-url https://relay.example.com/v1 --api-key sk-xxx --preset standard
  python3 verify.py --base-url https://relay.example.com/v1 --api-key sk-xxx \\
      --baseline-base-url https://open.bigmodel.cn/api/paas/v4 --baseline-api-key sk-yyy --preset full
""",
    )
    parser.add_argument("--base-url", default=None, help="目标 API Base URL（默认 $GLM53_BASE_URL 或智谱官方地址）")
    parser.add_argument("--api-key", default=None, help="目标 API Key（默认 $GLM53_API_KEY / $ZAI_API_KEY）")
    parser.add_argument("--model", default=None, help="目标模型名（默认 $GLM53_MODEL 或 glm-5.3）")
    parser.add_argument("--preset", choices=PRESET_NAMES, default="standard", help="检测预设（默认 standard）")
    parser.add_argument("--only", default=None, help="只运行指定用例：逗号分隔的用例 ID/前缀/分组，如 params.thinking,quality")
    parser.add_argument("--skip", default=None, help="跳过指定用例：逗号分隔的用例 ID/前缀/分组")
    parser.add_argument("--baseline-base-url", default=None, help="官方对照基线 Base URL（可选）")
    parser.add_argument("--baseline-api-key", default=None, help="官方对照基线 API Key（可选）")
    parser.add_argument("--baseline-model", default=None, help="官方对照基线模型名（默认与 --model 相同）")
    parser.add_argument("--responses-url", default=None, help="覆盖 Responses API 端点 URL")
    parser.add_argument("--anthropic-url", default=None, help="覆盖 Anthropic Messages 端点 URL")
    parser.add_argument("--demo", choices=["official", "relay"], default=None, help="使用内置 mock 演示（不访问网络）")
    parser.add_argument("--seed", type=int, default=None, help="随机种子（默认随机生成）")
    parser.add_argument("--timeout", type=float, default=300.0, help="单次请求超时秒数（默认 300）")
    parser.add_argument("--retries", type=int, default=2, help="429/5xx/网络错误重试次数（默认 2）")
    parser.add_argument("--pace", type=float, default=0.0, help="相邻请求最小间隔秒数（默认 0）")
    parser.add_argument("--cache-wait", type=float, default=3.0, help="缓存检查首次写入后的等待秒数（默认 3）")
    parser.add_argument("--cache-prefix-tokens", type=int, default=9000, help="缓存检查长前缀目标 token 数（默认 9000）")
    parser.add_argument("--long-context-tokens", type=int, default=32000, help="长上下文检查目标 token 数（默认 32000）")
    parser.add_argument("--strict-protocols", action="store_true", help="协议端点不存在时判失败（默认跳过）")
    parser.add_argument("--strict", action="store_true", help="警告也视为失败（影响退出码）")
    parser.add_argument("--json-report", "--json", dest="json_report", default=None, help="导出 JSON 报告路径")
    parser.add_argument("--markdown-report", "--markdown", dest="markdown_report", default=None, help="导出 Markdown 报告路径")
    parser.add_argument("--list", action="store_true", help="列出全部检测用例后退出")
    parser.add_argument("--quiet", action="store_true", help="不逐条打印用例进度")
    parser.add_argument("--version", action="store_true", help="打印版本号")
    return parser


def _print_list() -> None:
    print(f"{'ID':52s} {'GROUP':12s} TITLE")
    for spec in ALL_SPECS:
        flag = "*" if spec.quick else " "
        print(f"{flag} {spec.id:50s} {spec.group:12s} {spec.title}")


def main(argv: list[str] | None = None) -> int:
    load_dotenv(".env")
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.version:
        print(f"{TOOL_NAME} {VERSION}")
        return 0
    if args.list:
        _print_list()
        return 0

    if args.demo:
        base_input = f"mock://{args.demo}"
    else:
        base_input = args.base_url or _env("GLM53_BASE_URL", default=DEFAULT_BASE_URL)
    api_key = args.api_key or _env("GLM53_API_KEY", "ZAI_API_KEY", "ZHIPUAI_API_KEY", "ZHIPU_API_KEY")
    model = args.model or _env("GLM53_MODEL", default="glm-5.3")

    baseline_input = args.baseline_base_url or _env("GLM53_BASELINE_BASE_URL")
    baseline_key = args.baseline_api_key or _env("GLM53_BASELINE_API_KEY", "GLM53_API_KEY")
    baseline_model = args.baseline_model or _env("GLM53_BASELINE_MODEL", default=model)

    try:
        specs = select_specs(args.preset, only=args.only, skip=args.skip)
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    if not specs:
        print("错误：没有匹配的检测用例，请检查 --preset / --only / --skip 或使用 --list 查看用例 ID", file=sys.stderr)
        return 2

    servers: list[MockServer] = []
    try:
        try:
            real_base, mock_responses, mock_anthropic, target_mock = resolve_mock(base_input, servers)
        except ValueError as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 2
        is_mock_target = target_mock is not None
        if is_mock_target and not api_key:
            api_key = "mock-key"
        if not api_key and not is_mock_target:
            print(
                "错误：缺少目标 API Key。请通过 --api-key 或环境变量 GLM53_API_KEY / ZAI_API_KEY 提供；"
                "或使用 --demo official 预览。",
                file=sys.stderr,
            )
            return 2

        baseline_client: GlmClient | None = None
        baseline_real_base: str | None = None
        baseline_mock: str | None = None
        if baseline_input:
            try:
                baseline_real_base, b_resp, b_anth, baseline_mock = resolve_mock(baseline_input, servers)
            except ValueError as exc:
                print(f"错误：{exc}", file=sys.stderr)
                return 2
            if baseline_mock is not None and not baseline_key:
                baseline_key = "mock-key"
            if not baseline_key:
                print(
                    "错误：已提供 --baseline-base-url，但缺少官方基线 API Key"
                    "（--baseline-api-key 或环境变量 GLM53_BASELINE_API_KEY）。",
                    file=sys.stderr,
                )
                return 2
            baseline_client = GlmClient(
                baseline_real_base,
                baseline_key,
                baseline_model,
                timeout=args.timeout,
                max_retries=args.retries,
                pace=args.pace,
                responses_url=b_resp,
                anthropic_url=b_anth,
            )

        client = GlmClient(
            real_base,
            api_key,
            model,
            timeout=args.timeout,
            max_retries=args.retries,
            pace=args.pace,
            responses_url=args.responses_url or mock_responses,
            anthropic_url=args.anthropic_url or mock_anthropic,
        )

        seed = args.seed if args.seed is not None else random.SystemRandom().randint(0, 2**31 - 1)
        settings = {
            "seed": seed,
            "cache_wait": args.cache_wait,
            "cache_prefix_tokens": args.cache_prefix_tokens,
            "long_context_tokens": args.long_context_tokens,
            "strict_protocols": args.strict_protocols,
            "strict": args.strict,
            "pace": args.pace,
        }
        ctx = CheckContext(
            client=client,
            model=model,
            seed=seed,
            rng=random.Random(seed),
            settings=settings,
            baseline=baseline_client,
            baseline_model=baseline_model,
        )

        if not args.quiet:
            print(f"GLM-5.3 Vendor Verifier v{VERSION}")
            mock_note = f"（mock:{target_mock}）" if target_mock else ""
            print(f"目标: {sanitize_url(real_base)}{mock_note} | 模型: {model} | 预设: {args.preset} | seed: {seed}")
            if baseline_client is not None:
                print(f"官方对照: {sanitize_url(baseline_real_base or '')} | 模型: {baseline_model}")
            print()

        def on_result(index: int, total: int, result: Any) -> None:
            if args.quiet:
                return
            icon = STATUS_ICONS.get(result.status, "•")
            msg = truncate(result.message, 150)
            print(f"[{index:>2}/{total}] {icon} {result.id} — {msg}", flush=True)

        results = run_specs(specs, ctx, on_result=on_result)
        summary = compute_summary(results, preset=args.preset)
        target_info = {
            "base_url": sanitize_url(real_base),
            "model": model,
            "preset": args.preset,
            "seed": seed,
            "mock_mode": target_mock,
            "baseline_configured": baseline_client is not None,
            "baseline_base_url": sanitize_url(baseline_real_base) if baseline_real_base else None,
            "baseline_model": baseline_model if baseline_client is not None else None,
            "baseline_mock_mode": baseline_mock,
        }
        report = build_report(
            [r.to_dict() for r in results],
            summary,
            target_info,
            extra={"settings": {k: v for k, v in settings.items() if k != "seed"}},
        )

        counts = summary["counts"]
        print()
        print("=" * 64)
        if summary["grade"] != summary["raw_grade"]:
            print(
                f"综合分: {summary['score']}  最终等级: {summary['grade']}"
                f"（原始等级 {summary['raw_grade']}，已按降级规则调整）"
            )
        else:
            print(f"综合分: {summary['score']}  最终等级: {summary['grade']}")
        print(
            f"通过 {counts['pass']} | 警告 {counts['warn']} | 失败 {counts['fail']} | "
            f"跳过 {counts['skip']} | 错误 {counts['error']} | 合计 {counts['total']}"
        )
        print("维度得分:")
        for dim in summary["dimensions"]:
            score_text = "—" if dim["score"] is None else f"{dim['score']:.1f}"
            print(f"  {dim['title']:<14} {dim['weight']:>3}%  {score_text}")
        if summary["downgrades"]:
            print("降级原因:")
            for item in summary["downgrades"]:
                print(f"  - 上限 {item['cap']}: {truncate(item['reason'], 160)}")
        if summary["signals"]:
            print("异常信号:")
            for sig in summary["signals"][:20]:
                print(f"  - {truncate(sig, 160)}")
        print("=" * 64)

        if args.json_report:
            path = Path(args.json_report)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(report_to_json(report) + "\n", encoding="utf-8")
            print(f"JSON 报告已写入: {path}")
        if args.markdown_report:
            path = Path(args.markdown_report)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(report_to_markdown(report) + "\n", encoding="utf-8")
            print(f"Markdown 报告已写入: {path}")

        has_fail = (counts["fail"] + counts["error"]) > 0
        has_warn = counts["warn"] > 0
        if has_fail or (args.strict and has_warn):
            return 1
        return 0
    finally:
        for server in servers:
            server.stop()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
