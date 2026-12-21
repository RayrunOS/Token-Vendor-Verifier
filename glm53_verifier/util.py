"""Small shared helpers for the GLM-5.3 vendor verifier (stdlib only)."""

from __future__ import annotations

import json
import os
import random
import re
import string
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VERSION = "1.0.0"
TOOL_NAME = "glm53-vendor-verifier"


def load_dotenv(path: str | os.PathLike[str] = ".env") -> None:
    """Load KEY=VALUE pairs from a .env file without overriding the environment."""
    p = Path(path)
    if not p.is_file():
        return
    try:
        lines = p.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def truncate(text: Any, limit: int = 500) -> str:
    if text is None:
        return ""
    s = str(text).replace("\r", "")
    s = s.replace("\n", "\\n")
    if len(s) <= limit:
        return s
    return s[: max(0, limit - 3)] + "..."


def preview_json(obj: Any, limit: int = 1200) -> str:
    try:
        s = json.dumps(obj, ensure_ascii=False, sort_keys=False)
    except Exception:  # pragma: no cover - defensive
        s = repr(obj)
    return truncate(s, limit)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def int_or_none(value: Any) -> int | None:
    return value if _is_int(value) else None


def estimate_tokens(text: str) -> int:
    """A deterministic, dependency-free token estimate used by the mock server
    and for sizing synthetic long-context documents.

    It is intentionally rough: CJK characters ~0.9 tokens each, ASCII word
    pieces ~1.3 tokens each, plus punctuation/spacing overhead.
    """
    if not text:
        return 0
    cjk = len(re.findall(r"[㐀-鿿]", text))
    ascii_text = re.sub(r"[㐀-鿿]", " ", text)
    words = len(re.findall(r"[A-Za-z0-9_]+", ascii_text))
    punct = len(re.findall(r"[^\w\s]", ascii_text))
    total = cjk * 0.9 + words * 1.3 + punct * 0.35
    return max(1, int(round(total)))


def make_filler_text(target_tokens: int, rng: random.Random | None = None) -> str:
    """Generate pseudo-random readable ASCII filler text of roughly target_tokens."""
    rng = rng or random.Random()
    target_chars = max(64, int(target_tokens * 3.6))
    alphabet = string.ascii_lowercase
    lines: list[str] = []
    size = 0
    idx = 0
    while size < target_chars:
        idx += 1
        words = []
        for _ in range(11):
            wlen = rng.randint(4, 10)
            words.append("".join(rng.choice(alphabet) for _ in range(wlen)))
        num = rng.randint(100000, 999999)
        line = f"entry {idx:05d} {num} " + " ".join(words) + "."
        lines.append(line)
        size += len(line) + 1
    return "\n".join(lines)


def make_document(target_tokens: int, rng: random.Random) -> str:
    """Slightly more structured filler text for long-context probes."""
    target_chars = max(256, int(target_tokens * 3.6))
    alphabet = string.ascii_lowercase
    lines: list[str] = []
    size = 0
    idx = 0
    while size < target_chars:
        idx += 1
        words = [
            "".join(rng.choice(alphabet) for _ in range(rng.randint(4, 9)))
            for _ in range(10)
        ]
        line = (
            f"[{idx:06d}] metric={rng.randint(10,9999)} "
            + " ".join(words)
            + "."
        )
        lines.append(line)
        size += len(line) + 1
    return "\n".join(lines)


def random_hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789ABCDEF") for _ in range(n))


def slug_token(prefix: str, rng: random.Random, n: int = 8) -> str:
    return prefix + "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(n))
