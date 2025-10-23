from __future__ import annotations

import logging
import hashlib
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


@dataclass
class AuditRecord:
	ts: str
	action: str
	actor: str
	data: Dict[str, Any]
	prev_hash: str
	hash: str


class AuditLog:
	def __init__(self, root_dir: str | Path) -> None:
		root = Path(root_dir)
		self.path = root / "data" / "hitl" / "audit.jsonl"
		self.path.parent.mkdir(parents=True, exist_ok=True)
		if not self.path.exists():
			self.path.write_text("", encoding="utf-8")

	def _last_hash(self) -> str:
		try:
			last = ""
			for line in self.path.read_text(encoding="utf-8").splitlines():
				last = line
			if last:
				obj = json.loads(last)
				return str(obj.get("hash", ""))
			return ""
		except Exception:
			return ""

	def append(self, action: str, actor: str, data: Dict[str, Any]) -> AuditRecord:
		prev = self._last_hash()
		rec = {
			"ts": datetime.now(timezone.utc).isoformat(),
			"action": action,
			"actor": actor,
			"data": data,
			"prev_hash": prev,
		}
		h = hashlib.sha256(json.dumps(rec, sort_keys=True).encode("utf-8")).hexdigest()
		obj = AuditRecord(ts=rec["ts"], action=action, actor=actor, data=data, prev_hash=prev, hash=h)
		with self.path.open("a", encoding="utf-8") as f:
			f.write(json.dumps(asdict(obj), ensure_ascii=False) + "\n")
		return obj

