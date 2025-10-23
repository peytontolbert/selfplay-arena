from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class MemoryAugmentConfig:
	# Episodic memory
	use_memory: bool = False
	mem_path: Optional[str] = None
	mem_topk: int = 3
	mem_recency: float = 0.0
	mem_query: Optional[str] = None
	# Code index (planner context)
	index_k: int = 0
	index_path: Optional[str] = None
	# Policy injections
	inject_dom_policy: bool = True
	inject_cli_policy: bool = True
	inject_caps: bool = True  # plan_risk.json caps/budgets


def retrieve_episodic(
	obs: Dict[str, Any],
	cfg: MemoryAugmentConfig,
) -> Tuple[List[Dict[str, Any]], Optional[float]]:
	"""Best-effort episodic memory retrieval. Returns (snippets, query_ms)."""
	if not bool(getattr(cfg, "use_memory", False)):
		return [], None
	try:
		from modules.memory.episodic import EpisodicMemory  # type: ignore
		mem = EpisodicMemory.load(cfg.mem_path)
		qtxt = str(cfg.mem_query) if (getattr(cfg, "mem_query", None) not in (None, "")) else " \n ".join([str(obs)])
		import time as _t  # type: ignore
		_t0 = _t.time()
		snips = mem.query(qtxt, k=max(1, int(cfg.mem_topk)), recency_weight=float(cfg.mem_recency))
		ms = float(((_t.time() - _t0) * 1000.0))
		return snips, ms
	except Exception:
		return [], None


def _rank_code_index(obs: Dict[str, Any], idx_obj: Dict[str, Any], k: int) -> Optional[List[Dict[str, Any]]]:
	try:
		from tools.index_rank import rank_index_candidates  # type: ignore
		ranked = rank_index_candidates(obs, idx_obj, k)
		return ranked if ranked else None
	except Exception:
		return None


def augment_observation(
	obs: Dict[str, Any],
	root_dir: Path,
	cfg: MemoryAugmentConfig,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Optional[float]]:
	"""
	Return (obs_aug, mem_snippets, mem_query_ms) with episodic memory, optional code index,
	and optional policy/caps injections.
	"""
	obs_aug = dict(obs)
	# Episodic memory
	snippets, query_ms = retrieve_episodic(obs, cfg)
	if snippets:
		obs_aug["memory"] = [s.get("text", "") for s in snippets]

	# Code index augmentation
	try:
		k = max(0, int(getattr(cfg, "index_k", 0) or 0))
		if k > 0:
			idx_obj = None
			ip = Path(getattr(cfg, "index_path", "") or "")
			if str(ip) and ip.exists():
				idx_obj = json.loads(ip.read_text(encoding="utf-8"))
			else:
				cwd = str((obs.get("meta", {}) or {}).get("cwd", ""))
				if cwd:
					try:
						from tools.code_index import index_python_repo  # type: ignore
						idx_obj = index_python_repo(cwd)
						try:
							ip.parent.mkdir(parents=True, exist_ok=True)
							ip.write_text(json.dumps(idx_obj, ensure_ascii=False, indent=2), encoding="utf-8")
						except Exception:
							pass
					except Exception:
						idx_obj = None
			# Fallback inspiration index in repo
			if not isinstance(idx_obj, dict) or not idx_obj:
				insp_path = root_dir / "data" / "sandbox" / "inspiration" / "index.json"
				if insp_path.exists():
					try:
						idx_obj = json.loads(insp_path.read_text(encoding="utf-8"))
					except Exception:
						idx_obj = None
			if isinstance(idx_obj, dict):
				ranked = _rank_code_index(obs, idx_obj, k)
				if ranked:
					obs_aug["index"] = ranked
	except Exception:
		pass

	# Policy/caps injections
	try:
		import os as _os  # type: ignore
		if cfg.inject_dom_policy:
			allow = _os.environ.get("AGI_DOM_ALLOWLIST")
			block = _os.environ.get("AGI_DOM_BLOCKLIST")
			if allow or block:
				obs_aug["policy"] = obs_aug.get("policy", {})
				if allow:
					obs_aug["policy"]["dom_allowlist"] = [s.strip() for s in str(allow).split(",") if s.strip()]
				if block:
					obs_aug["policy"]["dom_blocklist"] = [s.strip() for s in str(block).split(",") if s.strip()]
		if cfg.inject_cli_policy:
			env_allow = _os.environ.get("AGI_RUNNER_ENV_ALLOWLIST")
			if env_allow:
				obs_aug["policy"] = obs_aug.get("policy", {})
				obs_aug["policy"]["env_allowlist"] = [s.strip() for s in str(env_allow).split(",") if s.strip()]
		if cfg.inject_caps:
			pr_path = root_dir / "data" / "sandbox" / "tmp" / "plan_risk.json"
			if pr_path.exists():
				obj = json.loads(pr_path.read_text(encoding="utf-8"))
				caps = obj.get("caps", {}) if isinstance(obj, dict) else {}
				if isinstance(caps, dict) and caps:
					obs_aug["policy"] = obs_aug.get("policy", {})
					obs_aug["policy"]["caps"] = {
						k: int(v) if isinstance(v, (int, float)) and k != "max_risk" else float(v) if k == "max_risk" else v
						for k, v in caps.items()
					}
	except Exception:
		pass

	return obs_aug, snippets, query_ms


def match_skill_action(
	domain: str,
	root_dir: Path,
	obs: Dict[str, Any],
	action: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Optional[str]]]:
	"""
	Try to match a promoted skill and return possibly replaced action and any adapter overrides
	(e.g., {"verifier": path, "planner": path}).
	"""
	try:
		from modules.memory.skills import SkillLibrary  # type: ignore
		lib = SkillLibrary(str(root_dir))
		adapters: Dict[str, Optional[str]] = {"verifier": None, "planner": None}
		if domain == "cli":
			tool = (action or {}).get("tool") if isinstance(action, dict) else None
			argv0 = None
			try:
				argv0 = (action or {}).get("args", {}).get("argv", [None])[0]
			except Exception:
				argv0 = None
			sig: Dict[str, str] = {}
			if tool:
				sig["tool"] = str(tool)
			if argv0:
				sig["argv0"] = str(argv0)
			if sig:
				sk = lib.match("cli", sig)
				if sk is not None and isinstance(sk.action, dict):
					action = sk.action
					action["skill_id"] = sk.id
					try:
						sk_obj = lib.get_by_id(sk.id)
						if sk_obj and sk_obj.adapters:
							adapters["verifier"] = sk_obj.adapters.get("verifier")
							adapters["planner"] = sk_obj.adapters.get("planner")
					except Exception:
						pass
			return action, adapters
		elif domain == "dom":
			meta = obs.get("meta", {}) if isinstance(obs, dict) else {}
			url_sig = meta.get("url") or (action.get("args", {}).get("url") if isinstance(action, dict) else None)
			sel_sig = meta.get("selector") or (action.get("args", {}).get("selector") if isinstance(action, dict) else None)
			sig = {"url": str(url_sig or ""), "selector": str(sel_sig or "")}
			sk = lib.match("dom", sig)
			if sk is not None and isinstance(sk.action, dict):
				action = sk.action
				action["skill_id"] = sk.id
				try:
					sk_obj = lib.get_by_id(sk.id)
					if sk_obj and sk_obj.adapters:
						adapters["verifier"] = sk_obj.adapters.get("verifier")
						adapters["planner"] = sk_obj.adapters.get("planner")
				except Exception:
					pass
			return action, adapters
		else:
			return action, {"verifier": None, "planner": None}
	except Exception:
		return action, {"verifier": None, "planner": None}


def get_adapter_bank(root_dir: Path, bank_name: Optional[str]) -> Dict[str, str]:
	"""Return an adapter mapping for roles (e.g., {"planner": dir, "verifier": dir}) from a named bank.

	If bank_name is None or missing, returns an empty mapping.
	"""
	if not bank_name:
		return {}
	try:
		from modules.memory.skills import SkillLibrary  # type: ignore
		lib = SkillLibrary(str(root_dir))
		bank = lib.get_adapter_bank(str(bank_name)) or {}
		out: Dict[str, str] = {}
		for role in ("planner", "verifier"):
			val = bank.get(role)
			if isinstance(val, str) and val.strip():
				out[role] = val.strip()
		return out
	except Exception:
		return {}


def pick_skill_adapters(root_dir: Path, domain: str, signature: Dict[str, str]) -> Dict[str, str]:
	"""Attempt to find a matching skill and return its adapters mapping if present."""
	try:
		from modules.memory.skills import SkillLibrary  # type: ignore
		lib = SkillLibrary(str(root_dir))
		sk = lib.match(domain, signature)
		if sk and sk.adapters:
			out: Dict[str, str] = {}
			for role in ("planner", "verifier"):
				val = sk.adapters.get(role) if isinstance(sk.adapters, dict) else None
				if isinstance(val, str) and val.strip():
					out[role] = val.strip()
			return out
	except Exception:
		pass
	return {}


