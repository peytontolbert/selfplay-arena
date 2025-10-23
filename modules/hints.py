from .common_imports import *
from .generation import generate_text


def _format_failure_for_hints(failure_info: Dict[str, Any]) -> str:
    try:
        parts: list[str] = []
        err = failure_info.get("first_failure") or failure_info.get("err")
        if err:
            parts.append(f"error: {str(err)}")
        mm = failure_info.get("first_mismatch")
        if isinstance(mm, dict):
            parts.append(
                "mismatch: "
                + json.dumps({
                    "input": mm.get("inp"),
                    "expected": mm.get("want"),
                    "got": mm.get("got"),
                }, ensure_ascii=False)
            )
        return " | ".join(parts)
    except Exception:
        return ""


def generate_hints(tok, model, spec: Dict[str, Any], code: str, failure_info: Dict[str, Any], max_new_tokens: int = 128) -> list[str]:
    """LLM-only hint generation: propose a few precise, actionable hints.

    Contract: returns a short list of strings; caller may combine with verifier hints.
    No task-specific hardcoding here; we only pass task spec, code head, and failure summary.
    """
    task_name = str(spec.get("name", ""))
    signature = str(spec.get("signature", ""))
    desc = str(spec.get("description", "")).strip()
    failure_txt = _format_failure_for_hints(failure_info)
    code_head = (code or "").splitlines()[:80]
    guidance = (
        "You are a strict software reviewer. Produce up to 6 short, actionable hints to fix the function.\n"
        "- Focus on the bug likely causing the failure.\n"
        "- Be specific about constraints (types, edge cases) only if implied by the failure.\n"
        "- Avoid restating the problem, do not propose full code, no markdown.\n"
        "- One hint per line.\n"
        f"Task: {task_name}\n"
        + (f"Description: {desc}\n" if desc else "")
        + f"Signature:\n{signature}\n"
        + (f"Failure: {failure_txt}\n" if failure_txt else "")
        + "Current code (head):\n" + "\n".join(code_head) + "\n"
        + "Hints:"
    )
    try:
        txt = generate_text(tok, model, guidance, max_new_tokens=max_new_tokens) or ""
    except Exception:
        txt = ""
    # Parse by lines, filter out empty or non-informative lines
    out: list[str] = []
    for ln in (txt or "").splitlines():
        s = str(ln).strip().lstrip("- ").strip()
        if s:
            out.append(s)
        if len(out) >= 6:
            break
    return out


