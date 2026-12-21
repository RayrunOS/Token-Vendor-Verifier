"""Check registry and preset selection."""

from __future__ import annotations

from .base import (
    STATUS_ERROR,
    STATUS_FAIL,
    STATUS_PASS,
    STATUS_SKIP,
    STATUS_WARN,
    CheckContext,
    CheckResult,
    CheckSpec,
    Outcome,
)
from .cache import CACHE_SPECS
from .features import FEATURE_SPECS
from .identity import IDENTITY_SPECS
from .longcontext import LONGCONTEXT_SPECS
from .metering import METERING_SPECS
from .params import PARAM_SPECS
from .protocols import PROTOCOL_SPECS
from .quality import QUALITY_SPECS
from .stream import STREAM_SPECS

ALL_SPECS: list[CheckSpec] = (
    PARAM_SPECS
    + FEATURE_SPECS
    + STREAM_SPECS
    + CACHE_SPECS
    + METERING_SPECS
    + IDENTITY_SPECS
    + QUALITY_SPECS
    + LONGCONTEXT_SPECS
    + PROTOCOL_SPECS
)

ALL_GROUPS = [
    "params",
    "features",
    "stream",
    "cache",
    "metering",
    "identity",
    "quality",
    "longcontext",
    "protocols",
]

PRESET_GROUPS: dict[str, set[str]] = {
    "params": {"params"},
    "contract": {"params", "features", "stream"},
    "standard": {"params", "features", "stream", "cache", "metering", "identity", "quality"},
    "full": set(ALL_GROUPS),
    "benchmark": {"identity", "quality", "longcontext"},
}

PRESET_NAMES = ["quick", "params", "contract", "standard", "full", "benchmark"]


def _match(spec: CheckSpec, term: str) -> bool:
    term = term.strip()
    if not term:
        return False
    return (
        spec.id == term
        or spec.id.startswith(term + ".")
        or spec.id.startswith(term)
        or spec.group == term
    )


def select_specs(
    preset: str = "standard",
    only: str | None = None,
    skip: str | None = None,
) -> list[CheckSpec]:
    if preset not in PRESET_NAMES and preset != "quick":
        if preset not in PRESET_GROUPS:
            raise ValueError(f"unknown preset: {preset!r}")

    if only:
        terms = [t.strip() for t in only.split(",") if t.strip()]
        specs = [s for s in ALL_SPECS if any(_match(s, t) for t in terms)]
    elif preset == "quick":
        specs = [s for s in ALL_SPECS if s.quick]
    else:
        groups = PRESET_GROUPS[preset]
        specs = [s for s in ALL_SPECS if s.group in groups]

    if skip:
        terms = [t.strip() for t in skip.split(",") if t.strip()]
        specs = [s for s in specs if not any(_match(s, t) for t in terms)]
    return specs


__all__ = [
    "ALL_SPECS",
    "ALL_GROUPS",
    "PRESET_GROUPS",
    "PRESET_NAMES",
    "CheckContext",
    "CheckResult",
    "CheckSpec",
    "Outcome",
    "STATUS_PASS",
    "STATUS_WARN",
    "STATUS_FAIL",
    "STATUS_SKIP",
    "STATUS_ERROR",
    "select_specs",
]
