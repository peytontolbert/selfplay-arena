from __future__ import annotations
import logging

from pathlib import Path
from typing import Dict, Optional


def pick_from_bank(root: Path, bank_name: Optional[str]) -> Dict[str, str]:
	"""Return an adapter mapping for roles (e.g., {"planner": dir, "verifier": dir}) from a named bank.

	If bank_name is None or missing, returns an empty mapping.
	"""
	if not bank_name:
		return {}
	try:
		from modules.memory.service import get_adapter_bank  # type: ignore
		return get_adapter_bank(root, bank_name)
	except Exception:
		return {}


def pick_skill_adapters(root: Path, domain: str, signature: Dict[str, str]) -> Dict[str, str]:
	"""Attempt to find a matching skill and return its adapters mapping if present.

	Signature is domain-specific; this is a best-effort helper and may return empty.
	"""
	try:
		from modules.memory.service import pick_skill_adapters  # type: ignore
		return pick_skill_adapters(root, domain, signature)
	except Exception:
		pass
	return {}