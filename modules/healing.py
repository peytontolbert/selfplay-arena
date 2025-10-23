from .common_imports import *
from .generation import generate_text

def heal_code(
    tok,
    model,
    prompt: str,
    failing_code: str,
    failure_info: Dict[str, Any],
    max_new_tokens: int = 256,
    hints: list[str] | None = None,
) -> str:
    """Construct a healing prompt that explains why the submission failed and
    reminds the model of exact signature/output constraints.

    We include:
    - First exception string (if any)
    - First input/output mismatch example (if any)
    - Aggregate stats (passed/total, timeouts)
    - A restatement of the exact required signature parsed from the task prompt
    """
    # Extract concise failure signal
    try:
        err = failure_info.get("first_failure") or failure_info.get("err") or ""
    except Exception:
        err = ""

    # Aggregate stats if available
    stats = ""
    try:
        passed = failure_info.get("passed")
        total = failure_info.get("total")
        timeouts = failure_info.get("timeouts")
        have_counts = (passed is not None) or (total is not None) or (timeouts is not None)
        if have_counts:
            ps = int(passed) if passed is not None else 0
            tt = int(total) if total is not None else 0
            to = int(timeouts) if timeouts is not None else 0
            stats = f"\n# Test summary: passed={ps}/{tt}, timeouts={to}"
    except Exception:
        stats = ""

    # Include a concrete failing example when available
    ex = ""
    try:
        mm = failure_info.get("first_mismatch")
        if isinstance(mm, dict):
            ex = ("\n# Example failing test case:\n"
                  f"# input: {mm.get('inp')}\n"
                  f"# expected: {mm.get('want')}\n"
                  f"# got: {mm.get('got')}\n")
    except Exception:
        ex = ""

    # Try to restate the exact signature from the task prompt to avoid drift
    def _extract_sig_from_prompt(txt: str) -> str | None:
        try:
            m = re.search(r"Signature:\s*```python\s*(def\s+solve[^\n]+)\s*```", txt, flags=re.IGNORECASE)
            if m:
                return str(m.group(1)).strip()
        except Exception:
            pass
        return None

    sig_hint = _extract_sig_from_prompt(prompt or "")
    sig_line = (f"# Exact signature (must match): {sig_hint}\n" if sig_hint else "")

    # Strong, explicit output constraints
    constraints = (
        "# Requirements:\n"
        "# - Output ONLY code. No backticks, no comments, no explanations.\n"
        + ("# - Use the exact signature above without changes.\n" if sig_hint else "") +
        "# - Self-contained. Only Python standard library imports if needed.\n"
        "# - No file/network I/O, no subprocess, no side effects.\n"
    )

    # Optional verifier/critic hints
    hints_txt = ""
    try:
        hs = list(hints or [])
        if hs:
            # Limit to top few concise hints
            top = hs[:6]
            hints_txt = "\n# Hints (use judgment, not all may apply):\n" + "\n".join(f"# - {h}" for h in top)
    except Exception:
        hints_txt = ""

    heal_prompt = (
        (prompt or "").rstrip() +
        "\n\n# The code failed. Error info (if any):\n" + str(err) + stats + ex + "\n" +
        sig_line +
        constraints +
        hints_txt +
        "\n# Current code:\n" + failing_code +
        "\n\n# Provide a corrected version of the function now.\n"
    )
    return generate_text(tok, model, heal_prompt, max_new_tokens=max_new_tokens)


_BAD = re.compile(
    r"("  # Group for alternation
    r"^\s*(import\s+|from\s+\w+\s+import\s+)(os|sys|subprocess)\b|"  # imports of os/sys/subprocess
    r"^\s*(exec|eval)\s*\(|"  # exec/eval at start of line
    r"\bopen\s*\(|"  # file open anywhere
    r"^\s*subprocess\.|"  # direct subprocess usage at SOL
    r"while\s*(True|1)\s*:\s*|"  # infinite while
    r"for\s*\(\s*;\s*;\s*\)\s*:\s*|"  # C-style infinite for
    r"recursionlimit"  # attempts to change recursion limit
    r")",
    re.MULTILINE,
)

def _strip_triple_quoted(code: str) -> str:
    """Remove triple-quoted strings to avoid hiding disallowed constructs inside them."""
    try:
        # Remove both """...""" and '''...'''
        code = re.sub(r"\"\"\"[\s\S]*?\"\"\"", "", code)
        code = re.sub(r"'''[\s\S]*?'''", "", code)
    except Exception:
        pass
    return code

def is_disallowed(code: str) -> bool:
    if len(code) > 2000:
        return True
    try:
        scan = _strip_triple_quoted(code)
    except Exception:
        scan = code
    return bool(_BAD.search(scan))

