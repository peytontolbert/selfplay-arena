from __future__ import annotations

import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional


_SPAN_LOCAL = threading.local()


def _now_iso() -> str:
	try:
		from datetime import datetime, timezone
		return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
	except Exception:
		return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _span_dir() -> Path:
	root = Path(__file__).resolve().parents[2]
	base = Path(os.environ.get("AGI_SPAN_DIR", str(root / "data" / "traces" / "spans")))
	# Shard by date to avoid huge single files
	try:
		from datetime import datetime
		date_tag = datetime.utcnow().strftime("%Y%m%d")
	except Exception:
		date_tag = "00000000"
	return base / date_tag


def _write_jsonl(path: Path, obj: Dict[str, Any]) -> None:
	try:
		path.parent.mkdir(parents=True, exist_ok=True)
		with path.open("a", encoding="utf-8") as f:
			f.write(json.dumps(obj, ensure_ascii=False) + "\n")
	except Exception:
		pass


def _get_current_span() -> Optional[Dict[str, Any]]:
	return getattr(_SPAN_LOCAL, "current", None)


def _set_current_span(span: Optional[Dict[str, Any]]) -> None:
	setattr(_SPAN_LOCAL, "current", span)


@contextmanager
def trace_span(name: str, attrs: Optional[Dict[str, Any]] = None):
	"""Structured span context manager.

	Writes span start/end records to data/traces/spans.
	Accumulates per-span cost via meter_cost.
	"""
	parent = _get_current_span()
	span_id = uuid.uuid4().hex
	start_ts = time.time()
	rec_base: Dict[str, Any] = {
		"span_id": span_id,
		"parent_span_id": (parent.get("span_id") if isinstance(parent, dict) else None),
		"name": str(name),
		"attrs": dict(attrs or {}),
		"start_ts": start_ts,
		"start_iso": _now_iso(),
		"cost": {},
	}
	_set_current_span(rec_base)
	# Emit start event
	_write_jsonl(_span_dir() / "spans.jsonl", {**rec_base, "event": "start"})
	try:
		yield rec_base
	finally:
		end_ts = time.time()
		rec_base["end_ts"] = end_ts
		rec_base["end_iso"] = _now_iso()
		rec_base["duration_ms"] = int(max(0.0, (end_ts - start_ts)) * 1000)
		_write_jsonl(_span_dir() / "spans.jsonl", {**rec_base, "event": "end"})
		# Restore parent span
		_set_current_span(parent if isinstance(parent, dict) else None)


def meter_cost(kind: str, amount: float) -> None:
	"""Accumulate a numeric cost metric into the active span.

	If AGI_COST_RATE_* environment variables are set, callers may convert raw counts
	(e.g., tokens or seconds) to dollars externally and also meter those here.
	"""
	span = _get_current_span()
	if not isinstance(span, dict):
		return
	try:
		k = str(kind)
		v = float(amount)
		cost: Dict[str, float] = span.setdefault("cost", {})  # type: ignore[assignment]
		cost[k] = float(cost.get(k, 0.0) + v)
	except Exception:
		return


def current_span_id() -> Optional[str]:
	span = _get_current_span()
	return (span.get("span_id") if isinstance(span, dict) else None)


