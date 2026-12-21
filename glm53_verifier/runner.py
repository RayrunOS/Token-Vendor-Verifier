"""Sequential check execution."""

from __future__ import annotations

import time
import traceback
from typing import Callable

from .checks.base import (
    CheckContext,
    CheckResult,
    CheckSpec,
    Outcome,
    STATUS_ERROR,
)


def run_specs(
    specs: list[CheckSpec],
    ctx: CheckContext,
    on_result: Callable[[int, int, CheckResult], None] | None = None,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    total = len(specs)
    for index, spec in enumerate(specs, start=1):
        started = time.perf_counter()
        try:
            outcome = spec.func(ctx)
            if not isinstance(outcome, Outcome):
                outcome = Outcome(STATUS_ERROR, f"检查返回了非法类型 {type(outcome).__name__}")
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001
            outcome = Outcome(
                STATUS_ERROR,
                f"{type(exc).__name__}: {exc}",
                detail=truncate_traceback(exc),
            )
        duration_ms = (time.perf_counter() - started) * 1000.0
        result = CheckResult(
            id=spec.id,
            group=spec.group,
            title=spec.title,
            status=outcome.status,
            message=outcome.message,
            detail=outcome.detail,
            evidence=outcome.evidence,
            signals=list(outcome.signals),
            downgrade_to=outcome.downgrade_to,
            duration_ms=duration_ms,
            kind=spec.kind,
        )
        results.append(result)
        if on_result is not None:
            on_result(index, total, result)
    return results


def truncate_traceback(exc: BaseException) -> str:
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__, limit=4))
    return tb[:1200]
