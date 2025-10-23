from __future__ import annotations
import logging

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class Skill:
	id: str
	domain: str  # "cli" | "dom" | "code" | ...
	description: str
	signature: Dict[str, Any]  # minimal inputs needed to reuse (e.g., {"tool":"grep"} or {"url": "..."})
	action: Dict[str, Any]  # canonical action payload (tool+args)
	metrics: Dict[str, Any]  # success_count, attempts, success_rate, last_used
	adapters: Dict[str, str] | None = None  # optional PEFT adapters per role: {"planner": dir, "verifier": dir}
	version: str = "0.1"


class SkillLibrary:
	"""Lightweight skill registry stored under data/skills/lib.

	Structure:
	- data/skills/lib/skills.jsonl : one JSON per skill
	- data/skills/lib/registry.json : aux info (adapters registry, promotion thresholds)
	- data/skills/lib/versions/<name>/skills.jsonl : versioned snapshots
	"""

	def __init__(self, root: str) -> None:
		self.root = Path(root)
		self.lib_dir = self.root / "data" / "skills" / "lib"
		self.lib_dir.mkdir(parents=True, exist_ok=True)
		self.skills_path = self.lib_dir / "skills.jsonl"
		self.registry_path = self.lib_dir / "registry.json"
		self.versions_dir = self.lib_dir / "versions"
		self.versions_dir.mkdir(parents=True, exist_ok=True)
		self.skills: List[Skill] = []
		self.registry: Dict[str, Any] = {}
		self._load()

	def _load(self) -> None:
		self.skills = []
		if self.skills_path.exists():
			with self.skills_path.open("r", encoding="utf-8") as f:
				for line in f:
					line = line.strip()
					if not line:
						continue
					obj = json.loads(line)
					self.skills.append(Skill(**obj))
		self.registry = {}
		if self.registry_path.exists():
			try:
				self.registry = json.loads(self.registry_path.read_text(encoding="utf-8"))
			except Exception:
				self.registry = {}
		# Defaults
		self.registry.setdefault("promotion_thresholds", {"min_success": 3, "min_success_rate": 0.7})
		self.registry.setdefault("adapters", {})
		self.registry.setdefault("versions", {"current": "main", "list": ["main"]})

	def _save_skill(self, sk: Skill) -> None:
		with self.skills_path.open("a", encoding="utf-8") as f:
			f.write(json.dumps(asdict(sk), ensure_ascii=False) + "\n")

	def save_registry(self) -> None:
		self.registry_path.write_text(json.dumps(self.registry, ensure_ascii=False, indent=2), encoding="utf-8")

	def _rewrite_all(self) -> None:
		# Rewrite entire skills file from current self.skills
		with self.skills_path.open("w", encoding="utf-8") as f:
			for sk in self.skills:
				f.write(json.dumps(asdict(sk), ensure_ascii=False) + "\n")

	def list(self, domain: Optional[str] = None) -> List[Skill]:
		if domain:
			return [s for s in self.skills if s.domain == domain]
		return list(self.skills)

	def promote(self, sk: Skill, force: bool = False) -> bool:
		thr = self.registry.get("promotion_thresholds", {})
		min_succ = int(thr.get("min_success", 3))
		min_rate = float(thr.get("min_success_rate", 0.7))
		ok = force or (
			int(sk.metrics.get("success_count", 0)) >= min_succ and
			float(sk.metrics.get("success_rate", 0.0)) >= min_rate
		)
		if not ok:
			return False
		# Avoid duplicates by id
		if any(s.id == sk.id for s in self.skills):
			return False
		self.skills.append(sk)
		self._save_skill(sk)
		return True

	def update_adapters(self, skill_id: str, adapters: Dict[str, str]) -> bool:
		updated = False
		for i, s in enumerate(self.skills):
			if s.id == skill_id:
				s.adapters = adapters
				self.skills[i] = s
				updated = True
				break
		if updated:
			self._rewrite_all()
		return updated

	def get_adapter_bank(self, name: str) -> Dict[str, str]:
		banks = self.registry.setdefault("adapter_banks", {})
		return dict(banks.get(name, {}))

	def set_adapter_bank(self, name: str, bank: Dict[str, str]) -> None:
		banks = self.registry.setdefault("adapter_banks", {})
		banks[name] = dict(bank)
		self.save_registry()

	def snapshot_version(self, name: str) -> str:
		"""Snapshot current skills.jsonl into versions/<name>/skills.jsonl and set current to name."""
		ver_dir = self.versions_dir / name
		ver_dir.mkdir(parents=True, exist_ok=True)
		dst = ver_dir / "skills.jsonl"
		if self.skills_path.exists():
			dst.write_text(self.skills_path.read_text(encoding="utf-8"), encoding="utf-8")
		vers = self.registry.setdefault("versions", {"current": name, "list": []})
		vers["current"] = name
		if name not in vers.get("list", []):
			vers.setdefault("list", []).append(name)
		self.save_registry()
		return str(dst)

	def restore_version(self, name: str) -> bool:
		"""Restore skills from a saved version into the active skills.jsonl."""
		src = self.versions_dir / name / "skills.jsonl"
		if not src.exists():
			return False
		self.skills_path.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
		self._load()
		vers = self.registry.setdefault("versions", {"current": name, "list": []})
		vers["current"] = name
		if name not in vers.get("list", []):
			vers.setdefault("list", []).append(name)
		self.save_registry()
		return True

	def current_version(self) -> str:
		vers = self.registry.get("versions", {})
		return str(vers.get("current", "main"))

	def list_versions(self) -> List[str]:
		vers = self.registry.get("versions", {})
		return list(vers.get("list", []) or [])

	def get_by_id(self, skill_id: str) -> Optional[Skill]:
		for s in self.skills:
			if s.id == skill_id:
				return s
		return None

	def match(self, domain: str, signature: Dict[str, Any]) -> Optional[Skill]:
		# Very simple match: requires all signature keys to be substrings/equality in candidate
		def _match(sig: Dict[str, Any], cand: Dict[str, Any]) -> bool:
			for k, v in sig.items():
				cv = cand.get(k)
				if isinstance(v, str) and isinstance(cv, str):
					if v and (v not in cv):
						return False
				else:
					if v != cv:
						return False
			return True
		for s in self.skills:
			if s.domain != domain:
				continue
			try:
				if _match(signature, s.signature):
					return s
			except Exception:
				continue
		return None

