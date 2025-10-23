from __future__ import annotations

from .common_imports import *
from .generation import generate_text
from .healing import heal_code
from .sandbox import _worker_run_one_subproc


def _extract_code_block(text: str) -> str | None:
    s = text or ""
    if s.count("```") >= 2:
        try:
            parts = s.split("```")
            inner = max((seg for seg in parts[1::2]), key=lambda u: len(u), default="")
            if inner:
                lines = inner.splitlines()
                if lines and re.match(r"^[a-zA-Z0-9_+-]+$", lines[0].strip()):
                    inner = "\n".join(lines[1:])
                s = inner.strip()
        except Exception:
            s = s
    # Find def solve block
    lines = s.splitlines()
    idx = -1
    for i, ln in enumerate(lines):
        if re.match(r"^\s*def\s+solve\s*\(.*\):\s*$", ln):
            idx = i; break
    if idx == -1:
        return None
    body = [lines[idx]]
    for ln in lines[idx+1:]:
        if not ln.strip():
            body.append(ln); continue
        if re.match(r"^\S", ln):
            break
        body.append(ln)
    code = "\n".join(body).rstrip()
    return code if code.strip() else None


def model_generate_task(tok, model, level: int, target_sr: Tuple[float, float], log_fn: Callable[[Dict[str, Any]], None] | None = None) -> Dict[str, Any]:
    """Generate a model-driven task: ask for a reference function, derive tests via sandbox.
    Returns a spec dict: {name, signature, tests}.
    """
    # Guidance
    sr_lo, sr_hi = float(target_sr[0]), float(target_sr[1])
    guidance = (
        "Output one fenced Python code block containing exactly one function.\n"
        "The code block should be:\n"
        "```python\n"
        "def solve(n:int)->int:\n"
        "# implementation\n"
        "```\n"
        f"Aim for difficulty with success rate in [{sr_lo:.2f},{sr_hi:.2f}]."
    )
    txt = generate_text(tok, model, guidance, max_new_tokens=256)
    if log_fn:
        try:
            log_fn({"taskgen_raw": (txt[:800] if isinstance(txt, str) else "")})
            if isinstance(txt, str):
                stripped = (txt or "").strip()
                head_line = stripped.splitlines()[0] if stripped else ""
                log_fn({"taskgen_summary": {"head": head_line}})
        except Exception:
            pass
    code = _extract_code_block(str(txt))
    if not code:
        healed = heal_code(tok, model, guidance, str(txt), {"err": "no_code"}, max_new_tokens=256)
        if log_fn:
            try:
                log_fn({"taskgen_healed_raw": (healed[:800] if isinstance(healed, str) else "")})
            except Exception:
                pass
        code = _extract_code_block(str(healed))
    if not code:
        raise ValueError("no_ref_code")

    # Optional cross-validation
    try:
        do_cv = bool(int(os.environ.get("SELFPLAY_REF_CV", "1") or 1))
    except Exception:
        do_cv = True
    if do_cv:
        txt2 = generate_text(tok, model, guidance, max_new_tokens=256)
        code2 = _extract_code_block(str(txt2))
        if not code2:
            healed2 = heal_code(tok, model, guidance, str(txt2), {"err": "no_code"}, max_new_tokens=256)
            code2 = _extract_code_block(str(healed2))
        if code2:
            try:
                test_timeout = float(os.environ.get("SELFPLAY_TEST_TIMEOUT_SEC", "2.5") or 2.5)
            except Exception:
                test_timeout = 2.5
            K = 20
            agree = 0
            tried = 0
            import random as _r  # type: ignore
            _r.seed(level + 17)
            while tried < K:
                n = int(_r.randint(-max(10, 50 * max(1, level)), max(10, 50 * max(1, level))))
                okA, outA = _worker_run_one_subproc(code, "def solve(n:int)->int:", [n], timeout_sec=test_timeout)
                okB, outB = _worker_run_one_subproc(code2, "def solve(n:int)->int:", [n], timeout_sec=test_timeout)
                if (not okA) or (not okB):
                    tried += 1
                    continue
                agree += 1 if outA == outB else 0
                tried += 1
            try:
                thr = float(os.environ.get("SELFPLAY_REF_CV_THRESH", "0.9") or 0.9)
            except Exception:
                thr = 0.9
            if tried > 0 and (float(agree) / float(tried)) < thr:
                raise ValueError("ref_disagree")

    sig = "def solve(n:int)->int:"

    # Name inference: simple fallback to hash if not provided
    try:
        import hashlib as _hl  # type: ignore
        name = f"gen_{_hl.sha1(code.encode('utf-8')).hexdigest()[:8]}"
    except Exception:
        name = "gen_task"

    # Build tests via sandbox execution
    def _rand_n(level: int) -> int:
        span = max(10, 50 * max(1, level))
        return int(__import__("random").randint(-span, span))

    try:
        test_timeout = float(os.environ.get("SELFPLAY_TEST_TIMEOUT_SEC", "2.5") or 2.5)
    except Exception:
        test_timeout = 2.5
    tests: List[Dict[str, Any]] = []
    num_cases = max(12, min(48, 12 + 2 * max(1, int(level))))
    tried: set[int] = set()
    while len(tests) < num_cases and len(tried) < (num_cases * 5):
        n = _rand_n(level)
        if n in tried:
            continue
        tried.add(n)
        ok_ref1, out_ref1 = _worker_run_one_subproc(code, sig, [n], timeout_sec=test_timeout)
        ok_ref2, out_ref2 = _worker_run_one_subproc(code, sig, [n], timeout_sec=test_timeout) if ok_ref1 else (ok_ref1, out_ref1)
        if ok_ref1 and ok_ref2 and out_ref1 == out_ref2:
            try:
                outn = int(out_ref1) if isinstance(out_ref1, (int, bool)) else int(out_ref1) if str(out_ref1).isdigit() else 0
            except Exception:
                outn = 0
            tests.append({"inp": [int(n)], "out": outn})

    # Identity guard for trivial refs
    try:
        guard_on = bool(int(os.environ.get("SELFPLAY_REF_IDENTITY_GUARD", "1") or 1))
    except Exception:
        guard_on = True
    if guard_on and sig.endswith("int):"):
        if tests:
            eq = int(sum(1 for t in tests if isinstance(t.get("inp"), list) and len(t["inp"]) == 1 and int(t["inp"][0]) == int(t.get("out", 1_000_000))))
            ratio = float(eq) / float(len(tests))
            try:
                thr_eq = float(os.environ.get("SELFPLAY_REF_IDENTITY_THRESH", "0.8") or 0.8)
            except Exception:
                thr_eq = 0.8
            if ratio > thr_eq:
                raise ValueError("ref_trivial_identity")

    if not tests:
        raise ValueError("no_ref_tests")

    spec = {"name": name, "signature": sig, "tests": tests}
    if log_fn:
        try:
            log_fn({"taskgen_parsed": {"name": name, "num_tests": len(spec.get("tests", []))}, "taskgen_entry": {"name": name, "sig": sig, "has_gen": True, "has_ref": True}})
        except Exception:
            pass
    return spec


