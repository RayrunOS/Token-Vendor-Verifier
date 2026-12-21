"""Check framework primitives shared by all verifier suites."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable

from ..client import ChatResult, GlmClient
from ..util import truncate

STATUS_PASS = "pass"
STATUS_WARN = "warn"
STATUS_FAIL = "fail"
STATUS_SKIP = "skip"
STATUS_ERROR = "error"


@dataclass
class Outcome:
    status: str
    message: str = ""
    detail: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    signals: list[str] = field(default_factory=list)
    downgrade_to: str | None = None


def ok(message: str, detail: str = "", evidence: dict[str, Any] | None = None) -> Outcome:
    return Outcome(STATUS_PASS, message, detail, evidence or {})


def warn(
    message: str,
    detail: str = "",
    evidence: dict[str, Any] | None = None,
    signals: list[str] | None = None,
) -> Outcome:
    return Outcome(STATUS_WARN, message, detail, evidence or {}, signals or [])


def fail(
    message: str,
    detail: str = "",
    evidence: dict[str, Any] | None = None,
    *,
    signals: list[str] | None = None,
    downgrade_to: str | None = None,
) -> Outcome:
    return Outcome(
        STATUS_FAIL,
        message,
        detail,
        evidence or {},
        signals or [],
        downgrade_to=downgrade_to,
    )


def skip(message: str, detail: str = "") -> Outcome:
    return Outcome(STATUS_SKIP, message, detail, {})


def error(message: str, detail: str = "") -> Outcome:
    return Outcome(STATUS_ERROR, message, detail, {})


@dataclass
class CheckSpec:
    id: str
    group: str
    title: str
    func: Callable[["CheckContext"], Outcome]
    quick: bool = False
    kind: str = ""
    description: str = ""


@dataclass
class CheckResult:
    id: str
    group: str
    title: str
    status: str
    message: str = ""
    detail: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    signals: list[str] = field(default_factory=list)
    downgrade_to: str | None = None
    duration_ms: float = 0.0
    kind: str = ""

    @property
    def passed(self) -> bool:
        return self.status == STATUS_PASS

    @property
    def failed(self) -> bool:
        return self.status in (STATUS_FAIL, STATUS_ERROR)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "group": self.group,
            "title": self.title,
            "status": self.status,
            "message": self.message,
            "detail": self.detail,
            "evidence": self.evidence,
            "signals": self.signals,
            "downgrade_to": self.downgrade_to,
            "duration_ms": round(self.duration_ms, 1),
        }


@dataclass
class CheckContext:
    client: GlmClient
    model: str
    seed: int
    rng: random.Random
    settings: dict[str, Any] = field(default_factory=dict)
    baseline: GlmClient | None = None
    baseline_model: str = "glm-5.3"
    state: dict[str, Any] = field(default_factory=dict)

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> ChatResult:
        kw: dict[str, Any] = {
            "max_tokens": 256,
            "reasoning_effort": "low",
            "thinking": {"type": "enabled"},
        }
        kw.update(kwargs)
        model = kw.pop("model", None) or self.model
        return self.client.chat(messages, model=model, **kw)

    def baseline_chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> ChatResult:
        if self.baseline is None:
            raise RuntimeError("baseline client is not configured")
        kw: dict[str, Any] = {
            "max_tokens": 256,
            "reasoning_effort": "low",
            "thinking": {"type": "enabled"},
        }
        kw.update(kwargs)
        model = kw.pop("model", None) or self.baseline_model
        return self.baseline.chat(messages, model=model, **kw)


def user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def system(text: str) -> dict[str, Any]:
    return {"role": "system", "content": text}


def request_params(r: ChatResult) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in (r.payload or {}).items():
        if key == "messages":
            continue
        if key in ("tools",):
            try:
                out[key] = f"<{len(value)} tools>"
            except TypeError:
                out[key] = value
            continue
        out[key] = value
    return out


def brief(r: ChatResult, *, content: bool = True, reasoning: bool = True) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "http": r.status,
        "latency_ms": round(r.latency_ms, 1),
        "request_params": request_params(r),
        "model": r.response_model,
        "response_id": r.response_id,
        "request_id": r.request_id,
        "finish_reason": r.finish_reason,
        "usage": r.usage,
        "usage_source": r.usage_source,
        "error": r.error_text() or None,
    }
    if r.ttft_ms is not None:
        ev["ttft_ms"] = round(r.ttft_ms, 1)
    if content:
        ev["content"] = truncate(r.content, 500)
    if reasoning:
        ev["reasoning_length"] = len(r.reasoning or "")
        ev["reasoning_preview"] = truncate(r.reasoning, 160)
    if r.tool_calls:
        ev["tool_calls"] = [
            {
                "id": tc.id,
                "name": tc.name,
                "arguments": truncate(tc.arguments, 300),
            }
            for tc in r.tool_calls
        ]
    if r.stream:
        ev["sse_chunks"] = len(r.chunks)
        ev["sse_done"] = r.sse_done
    if r.parse_errors:
        ev["parse_errors"] = r.parse_errors[:5]
    return ev


def fail_from_result(what: str, r: ChatResult, *, downgrade_to: str | None = None) -> Outcome:
    if r.transport_error:
        return fail(f"{what}：网络错误 {truncate(r.transport_error, 160)}", evidence=brief(r), downgrade_to=downgrade_to)
    msg = f"{what}：HTTP {r.status}"
    err = r.error_text()
    if err:
        msg += f"（{truncate(err, 160)}）"
    return fail(msg, evidence=brief(r), downgrade_to=downgrade_to)
