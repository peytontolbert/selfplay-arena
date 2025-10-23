from .common_imports import *

def extract_first_fenced_block(text: str) -> str | None:
    """Return the contents of the first fenced code block, sans optional language header.

    Heuristic:
    - Find the first opening fence ```
    - Slice from the first newline after the opening to the first subsequent closing fence
    - Drop a one-line language header like 'python'/'python3'/'py' if present
    - Return stripped text or None if not found
    """
    try:
        s = str(text).lstrip("\ufeff")
        i0 = s.find("```")
        if i0 == -1:
            return None
        first_nl = s.find("\n", i0)
        if first_nl == -1:
            return None
        i1 = s.find("```", first_nl + 1)
        if i1 == -1:
            i1 = s.rfind("```")
        if i1 == -1 or i1 <= first_nl:
            return None
        inner = s[first_nl + 1:i1]
        lines = inner.splitlines()
        if lines and lines[0].strip().lower() in ("python", "python3", "py"):
            inner = "\n".join(lines[1:])
        inner = inner.strip()
        return inner if inner else None
    except Exception:
        return None


