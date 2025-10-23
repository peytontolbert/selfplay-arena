from .common_imports import *

def _resolve_best_wm_model_path() -> str:
    try:
        root = Path(__file__).resolve().parents[1]
        cands = [
            root / "models" / "wm_mlp" / "best.joblib",
            root / "models" / "wm_mlp" / "latest.joblib",
            root / "models" / "wm_mlp" / "wm_mlp.joblib",
        ]
        for p in cands:
            if p.exists():
                return str(p)
    except Exception:
        pass
    return ""

