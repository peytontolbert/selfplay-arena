from .common_imports import *
from .paths import data_path


def _today_key() -> str:
    try:
        return __import__("datetime").datetime.utcnow().strftime("%Y%m%d")
    except Exception:
        return "unknown"


def _metrics_path(day: Optional[str] = None) -> Path:
    try:
        d = day or _today_key()
        return Path(str(data_path("selfplay", "metrics", f"{d}.json")))
    except Exception:
        # Fallback to local relative path
        return Path("selfplay_metrics_" + (day or _today_key()) + ".json")


def _load_metrics(p: Path) -> Dict[str, Any]:
    if not p.exists():
        return {}
    try:
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_metrics(p: Path, obj: Dict[str, Any]) -> None:
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    tmp = p.with_suffix(p.suffix + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        tmp.replace(p)
    except Exception:
        # Best-effort fallback without atomic replace
        try:
            with p.open("w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False)
        except Exception:
            pass


def add_tokens(prompt_tokens: int, completion_tokens: int, *, stage: str = "gen") -> None:
    """Accumulate token usage into today's metrics file.

    This is side-effect only; failures are swallowed to avoid interfering with training.
    """
    try:
        if str(os.environ.get("SELFPLAY_METRICS", "1")).strip() in ("", "0", "false", "False"):
            return
    except Exception:
        pass
    try:
        p = _metrics_path()
        m = _load_metrics(p)
        m.setdefault("tokens", {})
        t = m["tokens"]
        t["prompt_total"] = int(t.get("prompt_total", 0)) + int(max(0, prompt_tokens))
        t["completion_total"] = int(t.get("completion_total", 0)) + int(max(0, completion_tokens))
        by_stage = t.setdefault("by_stage", {})
        s = by_stage.setdefault(stage, {"prompt": 0, "completion": 0})
        s["prompt"] = int(s.get("prompt", 0)) + int(max(0, prompt_tokens))
        s["completion"] = int(s.get("completion", 0)) + int(max(0, completion_tokens))
        _save_metrics(p, m)
    except Exception:
        pass


def add_episode(status: str, *, tokens_approx: int = 0, wall_time_sec: float = 0.0) -> None:
    """Accumulate episode outcomes (pass/fail) and approximate token cost."""
    try:
        if str(os.environ.get("SELFPLAY_METRICS", "1")).strip() in ("", "0", "false", "False"):
            return
    except Exception:
        pass
    try:
        p = _metrics_path()
        m = _load_metrics(p)
        epi = m.setdefault("episodes", {})
        epi["total"] = int(epi.get("total", 0)) + 1
        key = ("pass" if str(status).lower() == "pass" or str(status).lower() == "ok" else "fail")
        epi[key] = int(epi.get(key, 0)) + 1
        cost = m.setdefault("cost", {})
        cost["tokens_approx_total"] = int(cost.get("tokens_approx_total", 0)) + int(max(0, tokens_approx))
        cost["wall_time_sec_total"] = float(cost.get("wall_time_sec_total", 0.0)) + float(max(0.0, wall_time_sec))
        _save_metrics(p, m)
    except Exception:
        pass


