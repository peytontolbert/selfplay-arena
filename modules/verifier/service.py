from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from modules.paths import get_data_root
from typing import Any, Dict, Optional


@dataclass
class VerifierServiceConfig:
	model: str
	backend: str = "hf"
	adapter_dir: Optional[str] = None
	adapter_bank: Optional[str] = None
	structured_mode: str = "json"
	timeout_sec: int = 30
	strict: bool = False
	calibrate: bool = False
	calib_model: Optional[str] = None
	log_prompts: bool = False


def _resolve_adapter(root_dir: Path, bank_name: Optional[str], adapter_dir: Optional[str]) -> Optional[str]:
	if adapter_dir:
		return adapter_dir
	if not bank_name:
		return adapter_dir
	try:
		from modules.adapter_router import pick_from_bank  # type: ignore
		bank = pick_from_bank(root_dir, bank_name)
		return bank.get("verifier", adapter_dir)
	except Exception:
		return adapter_dir


def verify(trace: Dict[str, Any], cfg: VerifierServiceConfig) -> Dict[str, Any]:
	"""Run verifier with optional calibration. Returns {success_prob, risk, critique}."""
	root_dir = get_data_root().parents[0]
	adapter_dir = _resolve_adapter(root_dir, cfg.adapter_bank, cfg.adapter_dir)
	res: Dict[str, Any]
	try:
		from modules.verifier.llm_verifier import verify_trace_snippet  # type: ignore
		vres = verify_trace_snippet(
			trace,
			model=cfg.model,
			timeout_sec=int(cfg.timeout_sec),
			use_llm=True,
			require_llm=bool(cfg.strict),
			backend=cfg.backend,
			log_prompts=bool(cfg.log_prompts),
			adapter_dir=adapter_dir,
			structured_mode=str(cfg.structured_mode),
		)
		res = {
			"success_prob": float(vres.get("success_prob", 0.5)),
			"risk": float(vres.get("risk", 0.5)),
			"critique": str(vres.get("critique", "")),
		}
	except Exception:
		res = {"success_prob": 0.5, "risk": 0.5, "critique": "verify-error"}

	# Optional calibration
	if cfg.calibrate:
		try:
			cal_path = Path(cfg.calib_model or "")
			if cal_path.exists():
				from joblib import load as joblib_load  # type: ignore
				pack = joblib_load(cal_path)
				iso = pack.get("iso")
				if iso is not None and hasattr(iso, "predict"):
					orig = float(res.get("risk", 0.5))
					cal = float(iso.predict([orig])[0])
					res["risk"] = max(0.0, min(1.0, cal))
		except Exception:
			pass
	return res


def quick_risk(obs: Dict[str, Any], plan: Dict[str, Any], cfg: VerifierServiceConfig) -> float:
	"""Lightweight risk on (obs, plan) snippet."""
	trace = {"obs": obs, "plan": plan, "action": {}, "result": {"status": "pending"}}
	try:
		res = verify(trace, cfg)
		return float(res.get("risk", 0.5))
	except Exception:
		return 0.5


