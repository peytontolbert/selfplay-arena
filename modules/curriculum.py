from .common_imports import *

class Memory:
    def __init__(self, path: str) -> None:
        self.path = path

    def log(self, obj: Dict[str, Any]) -> None:
        try:
            p = Path(self.path)
            p.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

class Curriculum:
    def __init__(self) -> None:
        from collections import deque

        self.level = 0
        self.win_hist = deque(maxlen=100)
        self._ema: float | None = None
        # Dwell mechanics to stabilize level changes
        self._since_change: int = 0
        self._dwell_min: int = 5

    def observe(self, pass1: bool, score: float) -> None:
        self.win_hist.append(1.0 if pass1 else 0.0)  # type: ignore[attr-defined]
        # Exponential moving average to smooth curriculum transitions
        x = (1.0 if pass1 else 0.0)
        alpha = 0.1
        if self._ema is None:
            self._ema = x
        else:
            self._ema = (1 - alpha) * float(self._ema) + alpha * x
        # Use EMA-driven thresholds
        p = float(self._ema)
        self._since_change += 1
        if self._since_change >= self._dwell_min:
            if p > 0.7:
                self.level += 1
                self._since_change = 0
            elif p < 0.2 and self.level > 0:
                self.level -= 1
                self._since_change = 0

def _maybe_gate_curriculum(level_before: int, level_after: int, metrics: Dict[str, Any], require_approval: bool, timeout_sec: int) -> int:
    """If approval required and level changed, enqueue HITL approval and wait. Return final level."""
    if (not require_approval) or (level_before == level_after):
        return level_after
    try:
        # Reuse HITL queue if available
        from modules.hitl.approval_queue import ApprovalQueue, ApprovalItem  # type: ignore
        from modules.paths import get_data_root  # type: ignore
        root = get_data_root().parents[0]
        q = ApprovalQueue(root)
        if not q.exists():  # type: ignore[attr-defined]
            return level_after
        ts = __import__("datetime").datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        meta = {"from": int(level_before), "to": int(level_after), "metrics": metrics}
        item = ApprovalItem(id=f"curriculum_{ts}", ts=ts, status="pending", kind="curriculum", preview_path="", repo="", meta=meta)
        q.write(item)
        dec = q.wait_for_decision(item.id, timeout_sec=int(timeout_sec))
        if dec and str(dec.get("decision", "")).lower() in ("approved", "approve"):
            return level_after
        return level_before
    except Exception:
        # If HITL infra not present, fall back to proposed level
        return level_after

