from __future__ import annotations
import logging

from pathlib import Path
from typing import Any, Dict, Optional
import math


class WorldModelPrior:
	"""Lightweight wrapper around a joblib-packed WM (TF-IDF + linear models).

	Expects a joblib.dump of a dict with keys: {"vec", "clf", "reg"}.
	- vec: vectorizer with .transform
	- clf: classifier with .predict_proba
	- reg: regressor with .predict
	"""

	def __init__(self, vec: Any, clf: Any, reg: Any, cal: Any | None = None, risk_std: float | None = None) -> None:
		self.vec = vec
		self.clf = clf
		self.reg = reg
		self.cal = cal
		self.risk_std = float(risk_std) if risk_std is not None else None

	@classmethod
	def load(cls, path: str | Path) -> "WorldModelPrior":
		from joblib import load as joblib_load  # type: ignore
		pack = joblib_load(Path(path))
		return cls(vec=pack.get("vec"), clf=pack.get("clf"), reg=pack.get("reg"), cal=pack.get("cal"), risk_std=pack.get("risk_std"))

	def predict_prior(self, obs: Dict[str, Any], plan: Dict[str, Any], action: Dict[str, Any]) -> Optional[Dict[str, float]]:
		try:
			text = " \n ".join([
				str(obs),
				__safe_json(plan),
				__safe_json(action),
			])
			X = self.vec.transform([text]) if hasattr(self.vec, "transform") else None
			if X is None:
				return None
			s_prob = float(self.clf.predict_proba(X)[:, 1][0]) if hasattr(self.clf, "predict_proba") else 0.5
			# Optional probability calibration if available
			if getattr(self, "cal", None) is not None and hasattr(self.cal, "predict"):
				try:
					import numpy as _np  # type: ignore
					s_prob = float(self.cal.predict(_np.asarray([s_prob]))[0])
				except Exception:
					pass
			r_pred = float(self.reg.predict(X)[0]) if hasattr(self.reg, "predict") else 0.5
			r_pred = max(0.0, min(1.0, r_pred))
			out: Dict[str, float] = {"success_prob": s_prob, "risk": r_pred, "success_entropy": _binary_entropy(s_prob)}
			if self.risk_std is not None:
				out["risk_std"] = float(self.risk_std)
			return out
		except Exception:
			return None

	def rank_actions(self, obs: Dict[str, Any], plan: Dict[str, Any], actions: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
		"""Score a list of candidate actions; return sorted list by risk asc, success_prob desc."""
		scored: list[Dict[str, Any]] = []
		for act in actions:
			prior = self.predict_prior(obs, plan, act) or {"success_prob": 0.5, "risk": 0.5}
			scored.append({
				"action": act,
				"success_prob": float(prior.get("success_prob", 0.5)),
				"risk": float(prior.get("risk", 0.5)),
				"success_entropy": float(prior.get("success_entropy", 0.0)),
				"risk_std": float(prior.get("risk_std", 0.0)) if "risk_std" in prior else 0.0,
			})
		scored.sort(key=lambda x: (x.get("risk", 0.5), -x.get("success_prob", 0.0)))
		return scored


def __safe_json(obj: Any) -> str:
	try:
		import json  # type: ignore
		return json.dumps(obj, ensure_ascii=False)
	except Exception:
		return str(obj)


def _binary_entropy(p: float) -> float:
	# Binary entropy in bits
	p = max(1e-6, min(1.0 - 1e-6, float(p)))
	return -p * math.log(p, 2) - (1.0 - p) * math.log(1.0 - p, 2)

