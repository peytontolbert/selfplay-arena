from __future__ import annotations
import logging

import json
from typing import Dict, Any, List


def rank_index_candidates(observation: Dict[str, Any], index_obj: Dict[str, Any], k: int) -> Dict[str, List[Dict[str, str]]]:
	"""Return top-k function/class candidates from a Python code index based on observation text.

	Scoring heuristic favors substring matches of symbol names in observation content/meta,
	with a slight bias toward shorter names.
	"""
	# Return empty when disabled or invalid inputs
	if not isinstance(observation, dict) or int(k) <= 0:
		return {}
	if not isinstance(index_obj, dict) or not index_obj.get("functions") and not index_obj.get("classes"):
		return {}
	text = (str(observation.get("content", "")) + " \n " + json.dumps(observation.get("meta", {}), ensure_ascii=False))
	text_lower = text.lower()
	func_hits: List[tuple[float, str, str]] = []
	class_hits: List[tuple[float, str, str]] = []
	try:
		for fp, funcs in (index_obj.get("functions") or {}).items():
			for f in (funcs or []):
				name = str(f.get("name", ""))
				if not name:
					continue
				s = (1.0 if (name.lower() in text_lower) else 0.0) + max(0.0, 0.5 - min(0.5, len(name) / 40.0))
				func_hits.append((s, name, fp))
		for fp, classes in (index_obj.get("classes") or {}).items():
			for c in (classes or []):
				name = str(c.get("name", ""))
				if not name:
					continue
				s = (1.0 if (name.lower() in text_lower) else 0.0) + max(0.0, 0.5 - min(0.5, len(name) / 40.0))
				class_hits.append((s, name, fp))
	except Exception:
		func_hits = []
		class_hits = []
	func_hits.sort(key=lambda x: (-x[0], x[1]))
	class_hits.sort(key=lambda x: (-x[0], x[1]))
	top_funcs = [{"name": n, "file": p} for _, n, p in func_hits[: int(k)]]
	top_classes = [{"name": n, "file": p} for _, n, p in class_hits[: int(k)]]
	return {"top_functions": top_funcs, "top_classes": top_classes}

