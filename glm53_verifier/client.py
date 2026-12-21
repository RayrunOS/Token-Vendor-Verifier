"""HTTP client for GLM-5.3 chat-completions, Responses and Anthropic endpoints.

Standard library only (urllib + json). Supports streaming SSE parsing,
retries for transient failures, and structured collection of usage / tool
calls / reasoning content for the verifier checks.
"""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .util import TOOL_NAME, VERSION, truncate

_UNSET = object()

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class TransportError(Exception):
    pass


@dataclass
class SSEEvent:
    event: str | None
    data: str
    json: Any


@dataclass
class HttpResult:
    status: int
    headers: dict[str, str]
    text: str
    json_body: Any
    events: list[SSEEvent]
    sse_done: bool
    parse_errors: list[str]
    latency_ms: float
    ttft_ms: float | None
    url: str
    transport_error: str | None = None

    @property
    def ok(self) -> bool:
        return self.transport_error is None and 200 <= self.status < 300


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str
    type: str = "function"
    index: int | None = None

    def parsed_args(self) -> tuple[Any, str | None]:
        raw = self.arguments or ""
        try:
            return json.loads(raw), None
        except Exception as exc:  # noqa: BLE001
            return None, f"invalid JSON arguments: {exc}; raw={truncate(raw, 200)}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass
class ChatResult:
    status: int
    url: str
    payload: dict[str, Any]
    headers: dict[str, str] = field(default_factory=dict)
    raw_text: str = ""
    json_body: Any = None
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    chunks: list[dict[str, Any]] = field(default_factory=list)
    events: list[SSEEvent] = field(default_factory=list)
    sse_done: bool = False
    parse_errors: list[str] = field(default_factory=list)
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    usage_source: str | None = None
    usage_chunk_count: int = 0
    response_model: str | None = None
    response_id: str | None = None
    request_id: str | None = None
    error: dict[str, Any] | None = None
    error_message: str = ""
    transport_error: str | None = None
    stream: bool = False

    @property
    def ok(self) -> bool:
        return self.transport_error is None and 200 <= self.status < 300

    # -- usage helpers ---------------------------------------------------
    def _usage_get(self, *path: str) -> Any:
        cur: Any = self.usage
        for key in path:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(key)
        return cur

    def _usage_int(self, *path: str) -> int | None:
        val = self._usage_get(*path)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        return None

    @property
    def prompt_tokens(self) -> int | None:
        return self._usage_int("prompt_tokens")

    @property
    def completion_tokens(self) -> int | None:
        return self._usage_int("completion_tokens")

    @property
    def total_tokens(self) -> int | None:
        return self._usage_int("total_tokens")

    @property
    def cached_tokens(self) -> int | None:
        return self._usage_int("prompt_tokens_details", "cached_tokens")

    @property
    def reasoning_tokens(self) -> int | None:
        return self._usage_int("completion_tokens_details", "reasoning_tokens")

    def error_text(self) -> str:
        if self.transport_error:
            return self.transport_error
        if self.error_message:
            return self.error_message
        if self.error and isinstance(self.error, dict):
            return truncate(json.dumps(self.error, ensure_ascii=False), 300)
        return truncate(self.raw_text, 300)


def derive_urls(base_url: str) -> tuple[str, str, str]:
    """Derive chat / responses / anthropic URLs from a user-supplied base URL."""
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        chat_url = base
        root = base[: -len("/chat/completions")]
    else:
        chat_url = base + "/chat/completions"
        root = base

    if root.endswith("/paas/v4"):
        prefix = root[: -len("/paas/v4")]
        responses_url = prefix + "/v1/responses"
        anthropic_url = prefix + "/anthropic/v1/messages"
    elif root.endswith("/api/anthropic"):
        responses_url = root + "/responses"
        anthropic_url = root + "/v1/messages"
    elif root.endswith("/v1"):
        responses_url = root + "/responses"
        anthropic_url = root + "/messages"
    else:
        responses_url = root + "/responses"
        anthropic_url = root + "/v1/messages"
    return chat_url, responses_url, anthropic_url


class HttpTransport:
    def __init__(self, timeout: float = 300.0, max_retries: int = 2):
        self.timeout = timeout
        self.max_retries = max_retries

    def post(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        *,
        stream: bool = False,
        timeout: float | None = None,
    ) -> HttpResult:
        effective_timeout = float(timeout if timeout is not None else self.timeout)
        last_error = ""
        attempts = max(0, self.max_retries) + 1
        for attempt in range(attempts):
            try:
                res = self._post_once(url, payload, headers, stream=stream, timeout=effective_timeout)
            except TransportError as exc:
                last_error = str(exc)
                if attempt + 1 < attempts:
                    time.sleep(min(8.0, 0.8 * (2**attempt)))
                    continue
                return HttpResult(
                    status=0,
                    headers={},
                    text="",
                    json_body=None,
                    events=[],
                    sse_done=False,
                    parse_errors=[],
                    latency_ms=0.0,
                    ttft_ms=None,
                    url=url,
                    transport_error=last_error,
                )
            if res.status in RETRYABLE_STATUS and attempt + 1 < attempts:
                wait = self._retry_after(res.headers, default=min(8.0, 0.8 * (2**attempt)))
                if wait > 30:
                    wait = 30.0
                time.sleep(wait)
                continue
            return res
        # pragma: no cover - loop always returns
        return HttpResult(0, {}, "", None, [], False, [], 0.0, None, url, last_error)

    @staticmethod
    def _retry_after(headers: dict[str, str], default: float) -> float:
        raw = headers.get("retry-after")
        if raw:
            try:
                return max(0.0, float(raw.strip()))
            except ValueError:
                pass
        return default

    @staticmethod
    def _post_once(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        *,
        stream: bool,
        timeout: float,
    ) -> HttpResult:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, method="POST", headers=headers)
        start = time.perf_counter()
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            latency = (time.perf_counter() - start) * 1000.0
            try:
                raw = exc.read()
            except Exception:  # noqa: BLE001
                raw = b""
            text = raw.decode("utf-8", "replace")
            resp_headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
            json_body = None
            parse_errors: list[str] = []
            if text.strip():
                try:
                    json_body = json.loads(text)
                except Exception:
                    parse_errors.append("response body is not valid JSON")
            return HttpResult(
                status=int(exc.code),
                headers=resp_headers,
                text=text,
                json_body=json_body,
                events=[],
                sse_done=False,
                parse_errors=parse_errors,
                latency_ms=latency,
                ttft_ms=None,
                url=url,
            )
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
            raise TransportError(f"{type(exc).__name__}: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise TransportError(f"{type(exc).__name__}: {exc}") from exc

        status = int(getattr(resp, "status", 200))
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
        if not stream:
            try:
                raw = resp.read()
            finally:
                resp.close()
            latency = (time.perf_counter() - start) * 1000.0
            text = raw.decode("utf-8", "replace")
            json_body = None
            parse_errors = []
            if text.strip():
                try:
                    json_body = json.loads(text)
                except Exception:
                    parse_errors.append("response body is not valid JSON")
            return HttpResult(
                status=status,
                headers=resp_headers,
                text=text,
                json_body=json_body,
                events=[],
                sse_done=False,
                parse_errors=parse_errors,
                latency_ms=latency,
                ttft_ms=None,
                url=url,
            )

        # Streaming SSE
        events: list[SSEEvent] = []
        parse_errors = []
        sse_done = False
        ttft_ms: float | None = None
        raw_parts: list[str] = []
        data_lines: list[str] = []
        event_name: str | None = None

        def flush_event() -> None:
            nonlocal data_lines, event_name, ttft_ms, sse_done
            if not data_lines:
                event_name = None
                return
            data_str = "\n".join(data_lines)
            ev_name = event_name
            data_lines = []
            event_name = None
            if data_str.strip() == "[DONE]":
                sse_done = True
                return
            parsed = None
            try:
                parsed = json.loads(data_str)
            except Exception:
                parse_errors.append(f"invalid SSE JSON: {truncate(data_str, 160)}")
            if ttft_ms is None and parsed is not None:
                ttft_ms = (time.perf_counter() - start) * 1000.0
            events.append(SSEEvent(event=ev_name, data=data_str, json=parsed))

        try:
            while True:
                line_bytes = resp.readline()
                if not line_bytes:
                    break
                line = line_bytes.decode("utf-8", "replace")
                raw_parts.append(line)
                stripped = line.rstrip("\r\n")
                if stripped == "":
                    flush_event()
                    continue
                if stripped.startswith(":"):
                    continue
                if stripped.startswith("event:"):
                    event_name = stripped[6:].strip()
                    continue
                if stripped.startswith("data:"):
                    data_lines.append(stripped[5:].lstrip(" "))
                    continue
                # ignore id:/retry: and unknown fields
            flush_event()
        except Exception as exc:  # noqa: BLE001
            parse_errors.append(f"stream interrupted: {type(exc).__name__}: {exc}")
        finally:
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass

        latency = (time.perf_counter() - start) * 1000.0
        return HttpResult(
            status=status,
            headers=resp_headers,
            text="".join(raw_parts),
            json_body=None,
            events=events,
            sse_done=sse_done,
            parse_errors=parse_errors,
            latency_ms=latency,
            ttft_ms=ttft_ms,
            url=url,
        )


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif item.get("type") == "text" and isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "".join(parts)
    return ""


def _extract_error(data: Any, text: str) -> tuple[dict[str, Any] | None, str]:
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, str):
            return {"message": err}, err
        if isinstance(err, dict):
            msg = err.get("message")
            return err, msg if isinstance(msg, str) else truncate(json.dumps(err, ensure_ascii=False), 300)
        msg = data.get("message")
        if isinstance(msg, str):
            return {"message": msg}, msg
    if text.strip():
        return None, truncate(text, 300)
    return None, ""


def _parse_nonstream_chat(result: ChatResult, data: dict[str, Any]) -> None:
    result.response_model = data.get("model") if isinstance(data.get("model"), str) else None
    result.response_id = data.get("id") if isinstance(data.get("id"), str) else None
    result.request_id = data.get("request_id") if isinstance(data.get("request_id"), str) else None
    usage = data.get("usage")
    if isinstance(usage, dict):
        result.usage = usage
        result.usage_source = "top"
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        choice = choices[0] if isinstance(choices[0], dict) else {}
        msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        result.content = _content_to_text(msg.get("content"))
        rc = msg.get("reasoning_content")
        if isinstance(rc, str):
            result.reasoning = rc
        fr = choice.get("finish_reason")
        if isinstance(fr, str):
            result.finish_reason = fr
        raw_tcs = msg.get("tool_calls")
        if isinstance(raw_tcs, list):
            calls: list[ToolCall] = []
            for idx, tc in enumerate(raw_tcs):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                calls.append(
                    ToolCall(
                        id=str(tc.get("id") or ""),
                        name=str(fn.get("name") or ""),
                        arguments=str(fn.get("arguments") or ""),
                        type=str(tc.get("type") or "function"),
                        index=tc.get("index") if isinstance(tc.get("index"), int) else idx,
                    )
                )
            result.tool_calls = calls
        if result.usage is None and isinstance(choice.get("usage"), dict):
            result.usage = choice["usage"]
            result.usage_source = "choice"


def _parse_stream_chat(result: ChatResult, events: list[SSEEvent]) -> None:
    chunks: list[dict[str, Any]] = []
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_map: dict[int, dict[str, Any]] = {}
    usage_chunk_count = 0
    for ev in events:
        data = ev.json
        if not isinstance(data, dict):
            continue
        chunks.append(data)
        if isinstance(data.get("model"), str) and not result.response_model:
            result.response_model = data["model"]
        if isinstance(data.get("id"), str) and not result.response_id:
            result.response_id = data["id"]
        if isinstance(data.get("request_id"), str) and not result.request_id:
            result.request_id = data["request_id"]

        chunk_usage = data.get("usage")
        if isinstance(chunk_usage, dict):
            result.usage = chunk_usage
            result.usage_source = "top"
            usage_chunk_count += 1
        else:
            chunk_usage = None

        choices = data.get("choices")
        if not isinstance(choices, list):
            continue
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
            rc = delta.get("reasoning_content")
            if isinstance(rc, str) and rc:
                reasoning_parts.append(rc)
            if delta.get("content") is not None:
                text = _content_to_text(delta.get("content"))
                if text:
                    content_parts.append(text)
            raw_tcs = delta.get("tool_calls")
            if isinstance(raw_tcs, list):
                for tc in raw_tcs:
                    if not isinstance(tc, dict):
                        continue
                    idx = tc.get("index")
                    if not isinstance(idx, int):
                        idx = 0
                    slot = tool_map.setdefault(idx, {"id": "", "name": "", "arguments": "", "type": "function"})
                    if isinstance(tc.get("id"), str) and tc["id"]:
                        slot["id"] = tc["id"]
                    if isinstance(tc.get("type"), str) and tc["type"]:
                        slot["type"] = tc["type"]
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    name_piece = fn.get("name")
                    if isinstance(name_piece, str) and name_piece:
                        if not slot["name"]:
                            slot["name"] = name_piece
                        elif name_piece != slot["name"]:
                            if name_piece.startswith(slot["name"]):
                                slot["name"] = name_piece
                            elif not slot["name"].endswith(name_piece):
                                slot["name"] += name_piece
                    if fn.get("arguments") is not None:
                        if isinstance(fn["arguments"], str):
                            slot["arguments"] += fn["arguments"]
            fr = choice.get("finish_reason")
            if isinstance(fr, str) and fr:
                result.finish_reason = fr
            if chunk_usage is None and isinstance(choice.get("usage"), dict):
                result.usage = choice["usage"]
                result.usage_source = "choice"
                usage_chunk_count += 1

    result.chunks = chunks
    result.reasoning = "".join(reasoning_parts)
    result.content = "".join(content_parts)
    result.usage_chunk_count = usage_chunk_count
    calls: list[ToolCall] = []
    for idx in sorted(tool_map):
        slot = tool_map[idx]
        calls.append(
            ToolCall(
                id=slot["id"],
                name=slot["name"],
                arguments=slot["arguments"],
                type=slot["type"],
                index=idx,
            )
        )
    result.tool_calls = calls


class GlmClient:
    """Client for a GLM-5.3 compatible API endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "glm-5.3",
        *,
        timeout: float = 300.0,
        max_retries: int = 2,
        pace: float = 0.0,
        responses_url: str | None = None,
        anthropic_url: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or ""
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.pace = pace
        self._last_request = 0.0
        chat_url, resp_url, anth_url = derive_urls(self.base_url)
        self.chat_url = chat_url
        self.responses_url = responses_url or resp_url
        self.anthropic_url = anthropic_url or anth_url
        self.transport = HttpTransport(timeout=timeout, max_retries=max_retries)

    # -- header helpers --------------------------------------------------
    def _headers(self, auth: str, stream: bool, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
            "Accept-Encoding": "identity",
            "User-Agent": f"{TOOL_NAME}/{VERSION}",
        }
        if auth == "anthropic":
            headers["x-api-key"] = self.api_key
            headers["anthropic-version"] = "2023-06-01"
        else:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            headers.update(extra)
        return headers

    def _pace(self) -> None:
        if self.pace > 0:
            delta = time.perf_counter() - self._last_request
            if delta < self.pace:
                time.sleep(self.pace - delta)
        self._last_request = time.perf_counter()

    # -- low-level raw requests -----------------------------------------
    def post_raw(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        auth: str = "bearer",
        stream: bool = False,
        timeout: float | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> HttpResult:
        self._pace()
        return self.transport.post(
            url,
            payload,
            self._headers(auth, stream, extra_headers),
            stream=stream,
            timeout=timeout,
        )

    # -- chat completions ------------------------------------------------
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        stream: bool = False,
        max_tokens: Any = _UNSET,
        thinking: Any = _UNSET,
        reasoning_effort: Any = _UNSET,
        temperature: Any = _UNSET,
        top_p: Any = _UNSET,
        do_sample: Any = _UNSET,
        tools: Any = _UNSET,
        tool_choice: Any = _UNSET,
        tool_stream: Any = _UNSET,
        stop: Any = _UNSET,
        response_format: Any = _UNSET,
        stream_options: Any = _UNSET,
        request_id: Any = _UNSET,
        user_id: Any = _UNSET,
        n: Any = _UNSET,
        presence_penalty: Any = _UNSET,
        frequency_penalty: Any = _UNSET,
        max_completion_tokens: Any = _UNSET,
        extra_body: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": model if model else self.model,
            "messages": messages,
        }
        if stream:
            payload["stream"] = True
        fields = {
            "max_tokens": max_tokens,
            "thinking": thinking,
            "reasoning_effort": reasoning_effort,
            "temperature": temperature,
            "top_p": top_p,
            "do_sample": do_sample,
            "tools": tools,
            "tool_choice": tool_choice,
            "tool_stream": tool_stream,
            "stop": stop,
            "response_format": response_format,
            "stream_options": stream_options,
            "request_id": request_id,
            "user_id": user_id,
            "n": n,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
            "max_completion_tokens": max_completion_tokens,
        }
        for key, value in fields.items():
            if value is _UNSET or value is None:
                continue
            payload[key] = value
        if extra_body:
            for key, value in extra_body.items():
                if value is not None:
                    payload[key] = value

        self._pace()
        http = self.transport.post(
            self.chat_url,
            payload,
            self._headers("bearer", bool(stream)),
            stream=bool(stream),
            timeout=timeout if timeout is not None else self.timeout,
        )
        result = ChatResult(
            status=http.status,
            url=http.url,
            payload=payload,
            headers=http.headers,
            raw_text=http.text,
            json_body=http.json_body,
            latency_ms=http.latency_ms,
            ttft_ms=http.ttft_ms,
            events=http.events,
            sse_done=http.sse_done,
            parse_errors=list(http.parse_errors),
            transport_error=http.transport_error,
            stream=bool(stream),
        )
        if http.transport_error is not None:
            result.error_message = http.transport_error
            return result
        if not (200 <= http.status < 300):
            err, msg = _extract_error(http.json_body, http.text)
            result.error = err
            result.error_message = msg
            return result
        if stream:
            _parse_stream_chat(result, http.events)
            if http.json_body is not None and not http.events:
                # Server answered a stream request with a plain JSON body.
                if isinstance(http.json_body, dict):
                    _parse_nonstream_chat(result, http.json_body)
        else:
            if isinstance(http.json_body, dict):
                _parse_nonstream_chat(result, http.json_body)
                err = http.json_body.get("error")
                if err and not http.json_body.get("choices"):
                    result.error = err if isinstance(err, dict) else {"message": str(err)}
                    result.error_message = _extract_error(http.json_body, http.text)[1]
            else:
                if http.text.strip() and not http.parse_errors:
                    result.parse_errors.append("response JSON is not an object")
        return result
