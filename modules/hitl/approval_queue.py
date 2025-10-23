from __future__ import annotations

import logging
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import datetime, timezone


@dataclass
class ApprovalItem:
	id: str
	ts: str
	status: str  # pending | approved | denied | modified | deferred
	kind: str  # code.patch | cli.op
	preview_path: str
	repo: str
	meta: Dict[str, Any]


class ApprovalQueue:
	def __init__(self, root_dir: str | Path) -> None:
		root = Path(root_dir)
		self.queue_path = (root / "data" / "hitl" / "queue.jsonl").resolve()
		self.decisions_path = (root / "data" / "hitl" / "decisions.jsonl").resolve()
		self.queue_path.parent.mkdir(parents=True, exist_ok=True)
		if not self.queue_path.exists():
			self.queue_path.write_text("", encoding="utf-8")
		if not self.decisions_path.exists():
			self.decisions_path.write_text("", encoding="utf-8")

	def write(self, item: ApprovalItem) -> None:
		with self.queue_path.open("a", encoding="utf-8") as f:
			f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")

	def read_pending(self) -> List[Dict[str, Any]]:
		pending: List[Dict[str, Any]] = []
		try:
			for line in self.queue_path.read_text(encoding="utf-8").splitlines():
				if not line.strip():
					continue
				obj = json.loads(line)
				if str(obj.get("status", "pending")) == "pending":
					pending.append(obj)
		except Exception:
			pending = []
		return pending

	def write_decision(self, decision: Dict[str, Any]) -> None:
		with self.decisions_path.open("a", encoding="utf-8") as f:
			f.write(json.dumps(decision, ensure_ascii=False) + "\n")

	def wait_for_decision(self, item_id: str, timeout_sec: int = 60, poll_ms: int = 500) -> Optional[Dict[str, Any]]:
		end = time.time() + max(1, int(timeout_sec))
		pos = 0
		while time.time() < end:
			try:
				with self.decisions_path.open("r", encoding="utf-8") as f:
					f.seek(pos)
					for line in f:
						pos = f.tell()
						if not line.strip():
							continue
						obj = json.loads(line)
						if str(obj.get("id")) == item_id:
							return obj
			except Exception:
				pass
			time.sleep(max(0.001, float(poll_ms) / 1000.0))
		return None

	# --- New helpers and maintenance APIs ---

	def _parse_ts(self, ts_str: str) -> float:
		"""Parse TS string like 20250101T000000Z or ISO8601 into epoch seconds."""
		try:
			# Fast-path: canonical "%Y%m%dT%H%M%SZ"
			return datetime.strptime(str(ts_str), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).timestamp()
		except Exception:
			pass
		try:
			# Fallback to fromisoformat variants
			s = str(ts_str).replace("Z", "+00:00")
			return datetime.fromisoformat(s).timestamp()
		except Exception:
			return 0.0

	def _has_decision(self, item_id: str) -> bool:
		"""Return True if a decision exists for given id."""
		try:
			for line in self.decisions_path.read_text(encoding="utf-8").splitlines():
				if not line.strip():
					continue
				obj = json.loads(line)
				if str(obj.get("id")) == str(item_id):
					return True
		except Exception:
			return False
		return False

	def update_status(self, item_id: str, decision: str, note: str | None = None, actor: str = "system") -> Dict[str, Any]:
		"""Append a decision record for an item. Keeps queue JSONL append-only.

		Returns the decision object written.
		"""
		# Build record
		rec: Dict[str, Any] = {
			"id": str(item_id),
			"decision": str(decision),
			"note": str(note or ""),
			"ts": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
		}
		# Append to decisions log
		self.write_decision(rec)
		# Append to immutable audit log if available
		try:
			# Optional external audit integration; safe to ignore if unavailable
			from modules.hitl.audit_log import AuditLog  # type: ignore
			AuditLog(Path.cwd()).append(action=f"decision.{decision}", actor=str(actor), data=rec)
		except Exception:
			pass
		return rec

	def sweep_expired(self, ttl_sec: int = 600, actor: str = "sweeper") -> List[Dict[str, Any]]:
		"""Mark pending items older than ttl as expired by writing decisions.

		This does not rewrite the queue; it appends to decisions.jsonl only.
		Returns a list of decision objects written.
		"""
		written: List[Dict[str, Any]] = []
		try:
			now = time.time()
			pend = self.read_pending()
			for obj in pend:
				try:
					id_ = str(obj.get("id", ""))
					if not id_ or self._has_decision(id_):
						continue
					ts_str = str(obj.get("ts", ""))
					age = now - float(self._parse_ts(ts_str))
					if ttl_sec > 0 and age >= float(ttl_sec):
						dec = self.update_status(id_, "expired", note="ttl_expired", actor=actor)
						written.append(dec)
				except Exception:
					continue
		except Exception:
			return written
		return written

