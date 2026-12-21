"""Standalone parameter-constraint verifier (KVV verify_params.py analogue)."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

from .checks import CheckContext
from .checks.params import PARAM_SPECS
from .client import GlmClient
from .cli import DEFAULT_BASE_URL, resolve_mock
from .mock import MockServer
from .runner import run_specs
from .util import VERSION, load_dotenv, truncate

ICON = {"pass": "✓ PASS", "warn": "! WARN", "fail": "✗ FAIL", "skip": "- SKIP", "error": "✗ ERROR"}


def _env(*names: str, default: str = "") -> str:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="glm53-verify-params",
        description="校验 GLM-5.3 API 参数与思考契约（KVV verify_params.py 的 GLM-5.3 对应版本）",
    )
    parser.add_argument("--model", default=None, help="模型名（默认 $GLM53_MODEL 或 glm-5.3）")
    parser.add_argument("--base-url", default=None, help="API Base URL（默认 $GLM53_BASE_URL 或智谱官方地址）")
    parser.add_argument("--api-key", default=None, help="API Key（默认 $GLM53_API_KEY / $ZAI_API_KEY）")
    parser.add_argument("--demo", choices=["official", "relay"], default=None, help="使用内置 mock 演示")
    parser.add_argument("--only-reject", action="store_true", help="只测试应被拒绝的非法值")
    parser.add_argument("--only-accept", action="store_true", help="只测试应被接受的合法值")
    parser.add_argument("--json", dest="json_report", default=None, help="导出 JSON 结果路径")
    parser.add_argument("--timeout", type=float, default=300.0, help="单次请求超时秒数")
    parser.add_argument("--retries", type=int, default=2, help="重试次数")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--version", action="store_true", help="打印版本号")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv(".env")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        print(f"glm53-vendor-verifier {VERSION}")
        return 0

    if args.demo:
        base_input = f"mock://{args.demo}"
    else:
        base_input = args.base_url or _env("GLM53_BASE_URL", default=DEFAULT_BASE_URL)
    api_key = args.api_key or _env("GLM53_API_KEY", "ZAI_API_KEY", "ZHIPUAI_API_KEY", "ZHIPU_API_KEY")
    model = args.model or _env("GLM53_MODEL", default="glm-5.3")

    if args.only_reject and args.only_accept:
        print("错误：--only-reject 与 --only-accept 不能同时使用", file=sys.stderr)
        return 2
    if args.only_reject:
        kinds = {"reject"}
        mode_label = "reject-only"
    elif args.only_accept:
        kinds = {"accept"}
        mode_label = "accept-only"
    else:
        kinds = {"accept", "reject"}
        mode_label = "accept + reject"

    servers: list[MockServer] = []
    try:
        try:
            real_base, _, _, mock_mode = resolve_mock(base_input, servers)
        except ValueError as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 2
        if mock_mode and not api_key:
            api_key = "mock-key"
        if not api_key and not mock_mode:
            print(
                "错误：缺少目标 API Key。请通过 --api-key 或环境变量 GLM53_API_KEY / ZAI_API_KEY 提供。",
                file=sys.stderr,
            )
            return 2

        client = GlmClient(real_base, api_key, model, timeout=args.timeout, max_retries=args.retries)
        seed = args.seed if args.seed is not None else random.SystemRandom().randint(0, 2**31 - 1)
        ctx = CheckContext(
            client=client,
            model=model,
            seed=seed,
            rng=random.Random(seed),
            settings={"seed": seed, "strict": False},
        )

        print()
        print("=" * 64)
        print(f"GLM-5.3 API parameter constraint verification ({mode_label})")
        print(f"Model: {model}")
        print(f"Base URL: {real_base}" + (f" (mock:{mock_mode})" if mock_mode else ""))
        print("=" * 64)

        sections = []
        if "accept" in kinds:
            sections.append(("Valid / default requests (should be accepted)", [s for s in PARAM_SPECS if s.kind == "accept"]))
        if "reject" in kinds:
            sections.append(("Invalid values (should be rejected with HTTP 400)", [s for s in PARAM_SPECS if s.kind == "reject"]))

        all_results = []
        for idx, (title, specs) in enumerate(sections, start=1):
            print(f"\n[{idx}] {title}...")
            results = run_specs(specs, ctx)
            all_results.extend(results)
            for res in results:
                label = ICON.get(res.status, res.status)
                line = f"    {label}: {res.title} — {res.message}"
                print(truncate(line, 220))
                if res.status in ("fail", "error") and res.detail:
                    print(f"        detail: {truncate(res.detail, 200)}")
                if res.status in ("fail", "error") and res.evidence:
                    preview = truncate(json.dumps(res.evidence, ensure_ascii=False), 400)
                    print(f"        evidence: {preview}")

        total = len(all_results)
        passed = sum(1 for r in all_results if r.status == "pass")
        failed = sum(1 for r in all_results if r.status in ("fail", "error"))
        warned = sum(1 for r in all_results if r.status == "warn")
        all_passed = failed == 0 and warned == 0
        print()
        print("=" * 64)
        status = "✓ ALL PASSED" if all_passed else "✗ SOME FAILED"
        print(f"Result: {status} ({passed}/{total} passed, {warned} warned, {failed} failed)")
        print("=" * 64)
        print()

        if args.json_report:
            path = Path(args.json_report)
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "tool": "glm53-vendor-verifier-params",
                "version": VERSION,
                "model": model,
                "base_url": real_base,
                "mode": mode_label,
                "summary": {"total": total, "passed": passed, "warned": warned, "failed": failed},
                "checks": [r.to_dict() for r in all_results],
            }
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"JSON 报告已写入: {path}")

        return 0 if all_passed else 1
    finally:
        for server in servers:
            server.stop()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
