"""Persistent, de-duplicated research memory backed by a JSON file."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

MEMORY_VERSION = 1


def normalize_url(url: str) -> str:
    """Canonical URL key: lowercase host, no fragment, no trailing slash."""

    raw = (url or "").strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    if not parts.scheme or not parts.netloc:
        return raw.rstrip("/")
    path = parts.path.rstrip("/") or "/"
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), path, parts.query, "")
    )


def _text_fingerprint(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text or "").strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _draft_url(draft: Mapping[str, Any]) -> str:
    return str(
        draft.get("handoff_link")
        or draft.get("discussion_url")
        or draft.get("url")
        or ""
    ).strip()


def _draft_title(draft: Mapping[str, Any]) -> str:
    return str(draft.get("title") or "").strip()


class ResearchMemory:
    """Track covered URLs, notes, and drafts so repeat runs skip duplicates."""

    def __init__(self, path: str | Path = "runs/research_memory.json") -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {
            "version": MEMORY_VERSION,
            "urls": {},
            "notes": {},
            "drafts": {},
        }
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(loaded, dict):
            return
        for key in ("urls", "notes", "drafts"):
            value = loaded.get(key)
            if isinstance(value, dict):
                self._data[key] = value

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._data, indent=2, ensure_ascii=False, sort_keys=True)
        handle = tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(self.path.parent),
            prefix=".memory_",
            suffix=".tmp",
            delete=False,
        )
        try:
            handle.write(payload)
            handle.close()
            os.replace(handle.name, self.path)
        except Exception:
            try:
                os.unlink(handle.name)
            except OSError:
                pass
            raise

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    # ------------------------------------------------------------------ urls
    def has_url(self, url: str) -> bool:
        key = normalize_url(url)
        if not key:
            return False
        with self._lock:
            return key in self._data["urls"]

    def remember_url(self, url: str, title: str = "") -> bool:
        """Record a visited URL. Returns False when it was already known."""

        key = normalize_url(url)
        if not key:
            return False
        with self._lock:
            existing = self._data["urls"].get(key)
            if existing is not None:
                existing["last_seen"] = self._now()
                if title and not existing.get("title"):
                    existing["title"] = title
                self._save()
                return False
            self._data["urls"][key] = {
                "url": url,
                "title": title,
                "first_seen": self._now(),
                "last_seen": self._now(),
            }
            self._save()
            return True

    # ------------------------------------------------------------------ notes
    def remember_note(self, text: str, source_url: str = "") -> bool:
        """Record a research note; identical normalized text is de-duplicated."""

        if not (text or "").strip():
            return False
        key = _text_fingerprint(text)
        with self._lock:
            if key in self._data["notes"]:
                return False
            self._data["notes"][key] = {
                "text": text.strip(),
                "source_url": source_url,
                "first_seen": self._now(),
            }
            self._save()
            return True

    # ------------------------------------------------------------------ drafts
    @staticmethod
    def _draft_keys(draft: Mapping[str, Any]) -> list[str]:
        keys: list[str] = []
        url_key = normalize_url(_draft_url(draft))
        if url_key:
            keys.append(f"url:{url_key}")
        title = _draft_title(draft)
        if title:
            keys.append(f"title:{_text_fingerprint(title)}")
        return keys

    def has_draft(self, draft: Mapping[str, Any]) -> bool:
        keys = self._draft_keys(draft)
        if not keys:
            return False
        with self._lock:
            return any(key in self._data["drafts"] for key in keys)

    def filter_new_drafts(
        self, drafts: Sequence[Mapping[str, Any]]
    ) -> list[Mapping[str, Any]]:
        """Return drafts not yet present in memory or earlier in the same batch."""

        fresh: list[Mapping[str, Any]] = []
        with self._lock:
            seen = set(self._data["drafts"].keys())
            for draft in drafts:
                keys = self._draft_keys(draft)
                if not keys or any(key in seen for key in keys):
                    continue
                seen.update(keys)
                fresh.append(draft)
        return fresh

    def remember_drafts(self, drafts: Sequence[Mapping[str, Any]]) -> int:
        """Persist drafts; returns how many were new."""

        added = 0
        with self._lock:
            for draft in drafts:
                keys = self._draft_keys(draft)
                if not keys or any(key in self._data["drafts"] for key in keys):
                    continue
                for key in keys:
                    self._data["drafts"][key] = {
                        "title": _draft_title(draft),
                        "url": _draft_url(draft),
                        "first_seen": self._now(),
                    }
                added += 1
            if added:
                self._save()
        return added

    # ------------------------------------------------------------------ context
    def context(self, limit: int = 10) -> str:
        """Short prompt context listing previously covered drafts and URLs."""

        with self._lock:
            draft_entries = list(self._data["drafts"].values())
            url_entries = list(self._data["urls"].values())
        lines: list[str] = []
        seen_titles: set[str] = set()
        for entry in reversed(draft_entries):
            title = str(entry.get("title") or "").strip()
            if not title or title in seen_titles:
                continue
            seen_titles.add(title)
            url = entry.get("url") or ""
            lines.append(f"- {title} ({url})")
            if len(lines) >= limit:
                break
        if not lines:
            for entry in reversed(url_entries):
                url = str(entry.get("url") or "")
                if url:
                    lines.append(f"- {url}")
                    if len(lines) >= limit:
                        break
        if not lines:
            return ""
        return (
            "Already covered in earlier runs (avoid repeating these unless there is "
            "new information):\n" + "\n".join(lines)
        )
