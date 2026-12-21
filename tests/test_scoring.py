import unittest

from glm53_verifier.checks.base import (
    CheckResult,
    STATUS_ERROR,
    STATUS_FAIL,
    STATUS_PASS,
    STATUS_SKIP,
    STATUS_WARN,
)
from glm53_verifier.scoring import compute_summary, cap_grade, grade_from_score


def _r(cid, group, status, downgrade_to=None, message="msg", signals=None):
    return CheckResult(
        id=cid,
        group=group,
        title=cid,
        status=status,
        message=message,
        downgrade_to=downgrade_to,
        signals=signals or [],
    )


class ScoringTests(unittest.TestCase):
    def test_grade_thresholds(self):
        self.assertEqual(grade_from_score(90), "A")
        self.assertEqual(grade_from_score(89.9), "B")
        self.assertEqual(grade_from_score(80), "B")
        self.assertEqual(grade_from_score(65), "C")
        self.assertEqual(grade_from_score(64.9), "D")
        self.assertEqual(cap_grade("A", "C"), "C")
        self.assertEqual(cap_grade("D", "C"), "D")

    def test_all_pass_is_a(self):
        results = [
            _r("params.a", "params", STATUS_PASS),
            _r("features.a", "features", STATUS_PASS),
            _r("quality.a", "quality", STATUS_PASS),
        ]
        s = compute_summary(results)
        self.assertEqual(s["score"], 100.0)
        self.assertEqual(s["grade"], "A")
        self.assertEqual(s["downgrades"], [])

    def test_skipped_dimensions_are_renormalized(self):
        results = [
            _r("params.a", "params", STATUS_PASS),
            _r("features.a", "features", STATUS_FAIL),
            _r("protocols.a", "protocols", STATUS_SKIP),
        ]
        s = compute_summary(results)
        # only params (15) and features (20) are scored -> (100*15 + 0*20)/35
        self.assertAlmostEqual(s["score"], round(100 * 15 / 35, 1), places=1)
        self.assertEqual(s["counts"]["skip"], 1)

    def test_warn_counts_half(self):
        results = [
            _r("params.a", "params", STATUS_WARN),
            _r("params.b", "params", STATUS_PASS),
        ]
        s = compute_summary(results)
        self.assertEqual(s["score"], 75.0)

    def test_params_failure_caps_at_c(self):
        results = [
            _r("params.a", "params", STATUS_PASS),
            _r("params.b", "params", STATUS_PASS),
            _r("params.c", "params", STATUS_PASS),
            _r("params.d", "params", STATUS_FAIL, message="bad param"),
            _r("features.a", "features", STATUS_PASS),
            _r("features.b", "features", STATUS_PASS),
            _r("quality.a", "quality", STATUS_PASS),
            _r("quality.b", "quality", STATUS_PASS),
        ]
        s = compute_summary(results)
        self.assertEqual(s["raw_grade"], "A")
        self.assertEqual(s["grade"], "C")
        self.assertTrue(s["downgrades"])

    def test_identity_failure_caps_at_d(self):
        results = [_r("identity.self_report", "identity", STATUS_FAIL, downgrade_to="D")]
        s = compute_summary(results)
        self.assertEqual(s["grade"], "D")

    def test_large_failure_rate_caps_at_d(self):
        results = [
            _r("quality.a", "quality", STATUS_FAIL),
            _r("quality.b", "quality", STATUS_PASS),
            _r("quality.c", "quality", STATUS_ERROR),
        ]
        s = compute_summary(results)
        self.assertEqual(s["grade"], "D")

    def test_signals_collected_unique(self):
        results = [
            _r("a", "quality", STATUS_FAIL, signals=["sig1", "sig2"]),
            _r("b", "quality", STATUS_WARN, signals=["sig2", "sig3"]),
        ]
        s = compute_summary(results)
        self.assertEqual(s["signals"], ["sig1", "sig2", "sig3"])


if __name__ == "__main__":
    unittest.main()
