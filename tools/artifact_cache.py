from __future__ import annotations
import logging

import os
import hashlib
from pathlib import Path
from typing import Optional
from datetime import datetime, timedelta


def _cache_root() -> Path:
	try:
		return Path(__file__).resolve().parents[1] / "data" / "cache"
	except Exception:
		return Path.cwd() / "data" / "cache"


def is_enabled(env_var: str = "AGI_ARTIFACT_CACHE") -> bool:
	try:
		v = os.environ.get(env_var, "0").strip()
		return v in ("1", "true", "True")
	except Exception:
		return False


def _now() -> datetime:
	try:
		return datetime.utcnow()
	except Exception:
		return datetime.fromtimestamp(0)


def _expired(p: Path, ttl_sec: int) -> bool:
	if ttl_sec <= 0:
		return True
	try:
		mtime = datetime.utcfromtimestamp(p.stat().st_mtime)
	except Exception:
		return True
	return _now() - mtime > timedelta(seconds=int(ttl_sec))


def _safe_key(parts: list[str]) -> str:
	h = hashlib.sha256()
	for part in parts:
		try:
			h.update(part.encode("utf-8", errors="ignore"))
		except Exception:
			continue
		h.update(b"\x1f")
	return h.hexdigest()


def get_cached_text(category: str, key_parts: list[str], ttl_sec: int) -> Optional[str]:
	"""Return cached text if present and not expired; else None."""
	try:
		root = _cache_root() / category
		root.mkdir(parents=True, exist_ok=True)
		fname = _safe_key(key_parts) + ".txt"
		fp = root / fname
		if fp.exists() and not _expired(fp, int(ttl_sec)):
			return fp.read_text(encoding="utf-8", errors="ignore")
		return None
	except Exception:
		return None


def set_cached_text(category: str, key_parts: list[str], value: str) -> Optional[Path]:
	try:
		root = _cache_root() / category
		root.mkdir(parents=True, exist_ok=True)
		fname = _safe_key(key_parts) + ".txt"
		fp = root / fname
		fp.write_text(value, encoding="utf-8")
		return fp
	except Exception:
		return None

