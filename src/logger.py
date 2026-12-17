"""Append-only JSONL trajectory logging with sanitised snapshots."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping

SENSITIVE_KEY_PATTERN = re.compile(
    r"(pass(word|wd)?|secret|token|api[_-]?key|authorization|cookie|set-cookie|session[_-]?id)",
    re.IGNORECASE,
)
MAX_STRING_LENGTH = 24_000
MAX_DOM_TEXT = 80


def _clip(value: Any, limit: int = MAX_STRING_LENGTH) -> Any:
    if isinstance(value, str):
        return value if len(value) <= limit else value[: limit - 3] + "..."
    return value


def _clean_text(value: Any, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def sanitize_dom_snapshot(elements: Iterable[Any]) -> list[dict[str, Any]]:
    """Return a compact, value-free DOM snapshot safe to persist.

    Only the fields the model sees are retained. Text is truncated, control
    characters are collapsed, and input values are never collected here.
    """

    snapshot: list[dict[str, Any]] = []
    for raw in elements:
        if hasattr(raw, "model_dump"):
            item = raw.model_dump()
        elif isinstance(raw, Mapping):
            item = dict(raw)
        else:
            continue
        bbox = item.get("bbox") or {}
        if hasattr(bbox, "model_dump"):
            bbox = bbox.model_dump()
        snapshot.append(
            {
                "id": int(item.get("id", 0)),
                "tag": _clean_text(item.get("tag"), 24),
                "text": _clean_text(item.get("text"), MAX_DOM_TEXT),
                "aria_label": _clean_text(item.get("aria_label"), MAX_DOM_TEXT) or None,
                "placeholder": _clean_text(item.get("placeholder"), MAX_DOM_TEXT) or None,
                "bbox": {
                    "x": round(float(bbox.get("x", 0) or 0), 2),
                    "y": round(float(bbox.get("y", 0) or 0), 2),
                    "width": round(float(bbox.get("width", 0) or 0), 2),
                    "height": round(float(bbox.get("height", 0) or 0), 2),
                },
            }
        )
    return snapshot


def _sanitize_value(value: Any, *, depth: int = 0) -> Any:
    if depth > 8:
        return "[truncated]"
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if SENSITIVE_KEY_PATTERN.search(key_text) and key_text.lower() not in {
                "tokens",
                "total_tokens",
                "input_tokens",
                "output_tokens",
            }:
                cleaned[key_text] = "[redacted]"
            else:
                cleaned[key_text] = _sanitize_value(item, depth=depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item, depth=depth + 1) for item in value]
    if isinstance(value, str):
        return _clip(value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if hasattr(value, "model_dump"):
        return _sanitize_value(value.model_dump(), depth=depth + 1)
    return _clip(str(value))


def sanitize_prompt_context(context: Mapping[str, Any] | None) -> dict[str, Any]:
    """Redact secret-looking keys and clip oversized prompt strings."""

    if not context:
        return {}
    result = _sanitize_value(dict(context))
    return result if isinstance(result, dict) else {"value": result}


class TrajectoryLogger:
    """Write one JSON object per step to a JSONL file."""

    def __init__(self, path: str | Path, session_id: str | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id or uuid.uuid4().hex
        self._lock = asyncio.Lock()

    async def log_step(
        self,
        *,
        step: int,
        url: str,
        viewport: Mapping[str, Any] | None = None,
        dom_snapshot: Iterable[Any] = (),
        screenshot_paths: Mapping[str, Any] | None = None,
        prompt_context: Mapping[str, Any] | None = None,
        thought: str = "",
        action: Mapping[str, Any] | None = None,
        execution_result: Mapping[str, Any] | None = None,
        usage: Mapping[str, Any] | None = None,
        duration_ms: float | None = None,
        final_answer: str | None = None,
        guardrails: Iterable[str] = (),
        **extra: Any,
    ) -> dict[str, Any]:
        """Append one complete trajectory record and return it."""

        viewport_dict = dict(viewport or {})
        width = viewport_dict.get("width")
        height = viewport_dict.get("height")
        resolution = f"{width}x{height}" if width and height else None
        screenshots = dict(screenshot_paths or {})
        record: dict[str, Any] = {
            "timestamp": time.time(),
            "session_id": self.session_id,
            "step": int(step),
            "url": url,
            "viewport_resolution": resolution,
            "viewport": {
                "width": width,
                "height": height,
                "scroll_x": int(viewport_dict.get("scroll_x", 0) or 0),
                "scroll_y": int(viewport_dict.get("scroll_y", 0) or 0),
            },
            "dom_snapshot": sanitize_dom_snapshot(dom_snapshot),
            "screenshot_paths": {
                "raw": screenshots.get("raw"),
                "som": screenshots.get("som"),
            },
            "prompt_context": sanitize_prompt_context(prompt_context),
            "thought": _clean_text(thought, 2000),
            "chosen_action": _sanitize_value(dict(action or {})),
            "execution_result": _sanitize_value(dict(execution_result or {})),
            "usage": _sanitize_value(dict(usage or {})),
            "guardrails": list(guardrails),
            "duration_ms": round(float(duration_ms), 2) if duration_ms is not None else None,
            "final_answer": _clip(final_answer) if final_answer is not None else None,
        }
        if extra:
            record.update(_sanitize_value(extra))
        line = json.dumps(record, ensure_ascii=False, default=str)
        async with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            needs_newline = False
            if self.path.is_file() and self.path.stat().st_size > 0:
                with self.path.open("rb") as probe:
                    probe.seek(-1, 2)
                    needs_newline = probe.read(1) != b"\n"
            with self.path.open("a", encoding="utf-8") as handle:
                if needs_newline:
                    handle.write("\n")
                handle.write(line + "\n")
                handle.flush()
        return record

    def read_records(self, *, strict: bool = True) -> list[dict[str, Any]]:
        """Read complete records from the JSONL file.

        With strict=False, a truncated or corrupt trailing line (for example
        from a process killed mid-write) is skipped instead of raising.
        """

        if not self.path.is_file():
            return []
        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    if strict:
                        raise
                    continue
                if isinstance(parsed, dict):
                    records.append(parsed)
                elif strict:
                    raise ValueError("Trajectory record is not a JSON object")
        return records
