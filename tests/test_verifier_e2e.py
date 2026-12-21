import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from glm53_verifier import cli, param_cli


def run_main(mod, argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = mod.main(argv)
    return rc, buf.getvalue()


def load_report(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def failed_ids(report):
    return {c["id"] for c in report["checks"] if c["status"] != "pass"}


class VerifierE2ETests(unittest.TestCase):
    def test_official_quick_all_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = os.path.join(tmp, "quick.json")
            rc, out = run_main(
                cli,
                [
                    "--demo",
                    "official",
                    "--preset",
                    "quick",
                    "--cache-wait",
                    "0",
                    "--json-report",
                    report_path,
                ],
            )
            self.assertEqual(rc, 0, out)
            report = load_report(report_path)
            summary = report["summary"]
            self.assertEqual(summary["grade"], "A")
            self.assertEqual(summary["score"], 100.0)
            self.assertEqual(summary["counts"]["fail"], 0)
            self.assertEqual(summary["counts"]["warn"], 0)
            self.assertEqual(summary["counts"]["error"], 0)
            self.assertGreaterEqual(len(report["checks"]), 12)

    def test_official_full_all_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = os.path.join(tmp, "full.json")
            md_path = os.path.join(tmp, "full.md")
            rc, out = run_main(
                cli,
                [
                    "--demo",
                    "official",
                    "--preset",
                    "full",
                    "--cache-wait",
                    "0",
                    "--cache-prefix-tokens",
                    "2500",
                    "--long-context-tokens",
                    "3000",
                    "--json-report",
                    report_path,
                    "--markdown-report",
                    md_path,
                    "--quiet",
                ],
            )
            self.assertEqual(rc, 0, out)
            report = load_report(report_path)
            summary = report["summary"]
            self.assertEqual(summary["grade"], "A")
            self.assertEqual(summary["counts"]["fail"], 0)
            self.assertEqual(summary["counts"]["warn"], 0)
            self.assertEqual(summary["counts"]["error"], 0)
            # The two optional baseline checks are skipped when no baseline is configured.
            self.assertEqual(summary["counts"]["skip"], 2)
            by_id = {c["id"]: c for c in report["checks"]}
            for cid in (
                "stream.sse.format",
                "stream.usage.details",
                "stream.chunk_include_usage",
                "cache.implicit_hit",
                "cache.stream_hit",
                "metering.repeat_stable",
                "metering.length_scaling",
                "longcontext.needle_retrieval",
                "protocols.responses.basic",
                "protocols.responses.stream",
                "protocols.messages.basic",
                "protocols.messages.stream",
            ):
                self.assertEqual(by_id[cid]["status"], "pass", cid)
            md = Path(md_path).read_text(encoding="utf-8")
            self.assertIn("GLM-5.3 Vendor Verifier 检测报告", md)
            self.assertIn("## 结论", md)

    def test_relay_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = os.path.join(tmp, "relay.json")
            rc, out = run_main(
                cli,
                [
                    "--demo",
                    "relay",
                    "--preset",
                    "standard",
                    "--cache-wait",
                    "0",
                    "--cache-prefix-tokens",
                    "2500",
                    "--json-report",
                    report_path,
                    "--quiet",
                ],
            )
            self.assertEqual(rc, 1, out)
            report = load_report(report_path)
            summary = report["summary"]
            self.assertEqual(summary["grade"], "D")
            by_id = {c["id"]: c for c in report["checks"]}
            for cid in (
                "params.thinking.disabled_rejected",
                "params.effort.medium_rejected",
                "params.model.unknown_rejected",
                "features.tool.invalid_name_chars_rejected",
                "features.tool.missing_name_rejected",
                "cache.implicit_hit",
                "metering.repeat_stable",
                "identity.self_report",
                "quality.math.arithmetic",
                "quality.counting.exact",
                "quality.logic.order",
                "quality.code.output",
                "quality.multiturn.recall",
            ):
                self.assertEqual(by_id[cid]["status"], "fail", cid)
            self.assertEqual(by_id["features.tool.choice_auto_only"]["status"], "warn")
            self.assertTrue(summary["downgrades"] or summary["grade"] == "D")
            self.assertTrue(any("DeepSeek" in s or "deepseek" in s for s in summary["signals"]))

    def test_baseline_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = os.path.join(tmp, "baseline.json")
            rc, out = run_main(
                cli,
                [
                    "--demo",
                    "relay",
                    "--only",
                    "cache.implicit_hit,metering.baseline_ratio,quality.baseline_agreement",
                    "--cache-wait",
                    "0",
                    "--cache-prefix-tokens",
                    "2500",
                    "--baseline-base-url",
                    "mock://official",
                    "--baseline-api-key",
                    "mock-key",
                    "--json-report",
                    report_path,
                    "--quiet",
                ],
            )
            self.assertEqual(rc, 1, out)
            report = load_report(report_path)
            by_id = {c["id"]: c for c in report["checks"]}
            self.assertEqual(len(by_id), 3)
            self.assertTrue(all(c["status"] == "fail" for c in by_id.values()))
            cache_ev = by_id["cache.implicit_hit"]["evidence"]
            self.assertGreater(cache_ev["baseline"]["cached_tokens"], 0)
            self.assertIn("官方基线命中缓存而中转未命中", report["summary"]["signals"])

    def test_only_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = os.path.join(tmp, "only.json")
            rc, out = run_main(
                cli,
                [
                    "--demo",
                    "official",
                    "--only",
                    "params.request.baseline",
                    "--json-report",
                    report_path,
                    "--quiet",
                ],
            )
            self.assertEqual(rc, 0, out)
            report = load_report(report_path)
            self.assertEqual([c["id"] for c in report["checks"]], ["params.request.baseline"])

    def test_list_and_privacy(self):
        rc, out = run_main(cli, ["--list"])
        self.assertEqual(rc, 0)
        self.assertIn("params.thinking.disabled_rejected", out)
        self.assertIn("protocols.messages.stream", out)

        with tempfile.TemporaryDirectory() as tmp:
            json_path = os.path.join(tmp, "priv.json")
            md_path = os.path.join(tmp, "priv.md")
            secret = "SECRET-KEY-SHOULD-NOT-LEAK"
            rc, out = run_main(
                cli,
                [
                    "--demo",
                    "official",
                    "--only",
                    "identity.response_model",
                    "--api-key",
                    secret,
                    "--json-report",
                    json_path,
                    "--markdown-report",
                    md_path,
                    "--quiet",
                ],
            )
            self.assertEqual(rc, 0, out)
            self.assertNotIn(secret, Path(json_path).read_text(encoding="utf-8"))
            self.assertNotIn(secret, Path(md_path).read_text(encoding="utf-8"))

    def test_missing_api_key_non_mock(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("GLM53_", "ZAI_", "ZHIPU"))}
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("glm53_verifier.cli.load_dotenv", lambda *a, **k: None):
                rc, out = run_main(
                    cli,
                    ["--base-url", "http://127.0.0.1:9", "--preset", "quick"],
                )
        self.assertEqual(rc, 2)
        self.assertIn("缺少目标 API Key", out)

    def test_unknown_only_term_returns_2(self):
        rc, out = run_main(cli, ["--demo", "official", "--only", "does.not.exist"])
        self.assertEqual(rc, 2)
        self.assertIn("没有匹配的检测用例", out)


class ParamsCliTests(unittest.TestCase):
    def test_official_mock_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_path = os.path.join(tmp, "params.json")
            rc, out = run_main(
                param_cli,
                ["--demo", "official", "--json", json_path, "--seed", "1"],
            )
            self.assertEqual(rc, 0, out)
            self.assertIn("ALL PASSED", out)
            report = load_report(json_path)
            summary = report["summary"]
            self.assertEqual(summary["failed"], 0)
            self.assertEqual(summary["warned"], 0)
            self.assertEqual(summary["passed"], summary["total"])
            self.assertGreater(summary["total"], 15)

    def test_relay_mock_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_path = os.path.join(tmp, "params-relay.json")
            rc, out = run_main(param_cli, ["--demo", "relay", "--json", json_path])
            self.assertEqual(rc, 1, out)
            report = load_report(json_path)
            self.assertGreater(report["summary"]["failed"], 0)

    def test_only_reject_and_accept(self):
        rc, out = run_main(param_cli, ["--demo", "official", "--only-accept"])
        self.assertEqual(rc, 0, out)
        self.assertIn("accept-only", out)
        rc, out = run_main(param_cli, ["--demo", "official", "--only-reject"])
        self.assertEqual(rc, 0, out)
        self.assertIn("reject-only", out)


if __name__ == "__main__":
    unittest.main()
