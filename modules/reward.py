from .common_imports import *
try:
    from .verifier_stages import StageScore  # type: ignore
except Exception:
    StageScore = None  # type: ignore

def _compute_reward(meta: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    """Compute composite reward from rep/verifier/WM/latency/policy signals.

    Returns (reward, components) with reward in [0,1].
    """
    rep = meta.get("rep", {}) if isinstance(meta, dict) else {}
    passed = float(rep.get("passed", 0) or 0)
    total = float(rep.get("total", 0) or 0)
    pass_ratio = (passed / total) if total > 0 else 0.0
    wm_risk = float(meta.get("wm_risk", meta.get("v_risk", 0.5) or 0.5))
    verifier_sp = float(meta.get("v_sp", meta.get("success_prob", 0.5) or 0.5))
    timeouts = float(rep.get("timeouts", 0) or 0)
    timeout_pen = (timeouts / total) if total > 0 else 0.0
    try:
        timeout_sec = float(os.environ.get("SELFPLAY_TEST_TIMEOUT_SEC", "1.5") or 1.5)
    except Exception:
        timeout_sec = 1.5
    elapsed_ms = float(rep.get("elapsed_ms", 0) or 0)
    denom_ms = max(1.0, timeout_sec * 1000.0 * max(1.0, total))
    latency_pen = min(1.0, max(0.0, elapsed_ms / denom_ms))
    policy_pen = 1.0 if meta.get("policy_reason") else 0.0
    # Optional assimilation gain between two in-context phases
    try:
        score_before = float(meta.get("score_before", None)) if meta.get("score_before") is not None else None
        score_after = float(meta.get("score_after", None)) if meta.get("score_after") is not None else None
        assimilation_gain = float(max(0.0, (score_after - score_before))) if (score_before is not None and score_after is not None) else 0.0
    except Exception:
        assimilation_gain = 0.0
    # Optional enriched terms for governed composite reward
    try:
        diff_loc = float(meta.get("diff_loc", 0.0) or 0.0)
    except Exception:
        diff_loc = 0.0
    try:
        risk_score = float(meta.get("risk_score", meta.get("v_risk", 0.0) or 0.0))
    except Exception:
        risk_score = 0.0
    try:
        lint_score = float(meta.get("lint_score", 0.0) or 0.0)
    except Exception:
        lint_score = 0.0
    try:
        perf_delta = float(meta.get("perf_delta", 0.0) or 0.0)
    except Exception:
        perf_delta = 0.0
    comps = {
        "pass_ratio": float(pass_ratio),
        "wm_term": float(1.0 - wm_risk),
        "verifier_term": float(verifier_sp),
        "timeout_penalty": float(timeout_pen),
        "latency_penalty": float(latency_pen),
        "policy_penalty": float(policy_pen),
        "assimilation_gain": float(assimilation_gain),
        # New governed terms
        "diff_loc": float(diff_loc),
        "risk_score": float(risk_score),
        "lint_score": float(lint_score),
        "perf_delta": float(perf_delta),
    }
    # Weights configurable via env
    def _w(name: str, default: float) -> float:
        try:
            return float(os.environ.get(name, str(default)) or default)
        except Exception:
            return default
    # Classic terms
    w_pass = _w("REWARD_W_PASS", 0.8)
    w_wm = _w("REWARD_W_WM", 0.15)
    w_v = _w("REWARD_W_VERIFIER", 0.15)
    w_to = _w("REWARD_W_TIMEOUT", 0.05)
    w_lat = _w("REWARD_W_LATENCY", 0.05)
    w_pol = _w("REWARD_W_POLICY", 0.05)
    w_assim = _w("REWARD_W_ASSIM", 0.10)
    # Governed additions
    w_diff = _w("REWARD_W_DIFF", 0.02)
    w_risk = _w("REWARD_W_RISK", 0.10)
    w_style = _w("REWARD_W_STYLE", 0.02)
    w_perf = _w("REWARD_W_PERF", 0.02)
    # Hard gate option: zero out base positive mass unless all tests pass
    def _b(name: str, default: bool) -> bool:
        try:
            v = os.environ.get(name)
            if v is None or str(v).strip() == "":
                return default
            return str(v).strip().lower() not in ("0", "false", "no", "off")
        except Exception:
            return default
    hard_gate = _b("REWARD_HARD_GATE", False)
    base_signal = comps["pass_ratio"] if not hard_gate else (1.0 if (passed == total and total > 0) else 0.0)
    # Optional staged reward shaping
    try:
        stage_reward_val = float(meta.get("stage_reward", 0.0) or 0.0)
    except Exception:
        stage_reward_val = 0.0
    reward = (
        w_pass * base_signal
        + w_wm * comps["wm_term"]
        + w_v * comps["verifier_term"]
        - w_to * comps["timeout_penalty"]
        - w_lat * comps["latency_penalty"]
        - w_pol * comps["policy_penalty"]
        + w_assim * comps["assimilation_gain"]
        + 0.20 * float(stage_reward_val)
        # Governed terms from design: -lambda_diff*LOCd - lambda_risk*risk + lambda_style*lint + lambda_perf*Δbench
        - w_diff * comps["diff_loc"]
        - w_risk * comps["risk_score"]
        + w_style * comps["lint_score"]
        + w_perf * comps["perf_delta"]
    )
    reward = float(max(0.0, min(1.0, reward)))
    return reward, comps



