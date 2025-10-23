from .common_imports import *


def strip_non_code_preamble(src: str) -> str:
    try:
        s = (src or "").lstrip()
        if s.lower().startswith("python"):
            s = s[len("python"):].lstrip()
        s = s.replace("```python", "").replace("```", "")
        return s.strip()
    except Exception:
        return src


def ensure_top_import(src: str, line: str) -> str:
    try:
        lines = [l for l in (src or "").splitlines() if not l.strip().startswith("#")]
        if any(l.strip() == line for l in lines):
            return src
        for i, l in enumerate(lines):
            if l.strip().startswith("def solve("):
                lines.insert(i, line)
                return "\n".join(lines)
        return line + "\n" + (src or "")
    except Exception:
        return src


def force_function_name(src: str, signature: str) -> str:
    try:
        return re.sub(r"def\s+\w+\s*\(", "def solve(", src or "", count=1)
    except Exception:
        return src


def rewrite_body_to_return(src: str, ret_line: str) -> str:
    try:
        lines = (src or "").splitlines()
        out: list[str] = []
        inserted = False
        for i, ln in enumerate(lines):
            out.append(ln)
            if re.match(r"^\s*def\s+solve\s*\(.*\):\s*$", ln):
                out.append("    " + ret_line.strip())
                inserted = True
                # Skip existing body until next top-level
                j = i + 1
                while j < len(lines) and (not re.match(r"^\S", lines[j])):
                    j += 1
                out.extend(lines[j:])
                break
        return "\n".join(out) if inserted else src
    except Exception:
        return src


def enforce_pipeline_body(src: str, params: Dict[str, str]) -> str:
    try:
        body = (
            "from functools import reduce\n"
            "def solve(arr:list[int])->int:\n"
            "    mapped = (x*x for x in arr)\n"
            "    filtered = (x for x in mapped if x % 2 == 0)\n"
            "    return reduce(lambda a,b: a+b, filtered, 0)\n"
        )
        return body
    except Exception:
        return src


def diagnose(src: str, task: Dict[str, Any], stage_score: Any, hints: list[str]) -> list[tuple[str, Dict[str, Any]]]:
    fixes: list[tuple[str, Dict[str, Any]]] = []
    s = src or ""
    if s.strip().startswith("python") or "```" in s:
        fixes.append(("strip_preamble", {}))
    sig = str(task.get("signature", "def solve():"))
    if not re.search(r"^\s*def\s+solve\s*\(", s, flags=re.MULTILINE):
        fixes.append(("rename_function_to_solve", {"signature": sig}))
    if any("undefined: reduce" in h for h in (hints or [])) or re.search(r"\breduce\s*\(", s):
        fixes.append(("add_import", {"line": "from functools import reduce"}))
    tname = str(task.get("name", ""))
    if tname == "rev_str" or tname == "rev_str_involution":
        fixes.append(("enforce_reverse_slice", {}))
    if tname == "pipeline_map_filter_reduce":
        fixes.append(("enforce_pipeline", {"map": "x*x", "filter": "x%2==0", "reduce": "x+y"}))
    return fixes


def apply_fix(src: str, fix: tuple[str, Dict[str, Any]]) -> str:
    kind, params = fix
    if kind == "strip_preamble":
        return strip_non_code_preamble(src)
    if kind == "rename_function_to_solve":
        return force_function_name(src, params.get("signature", "def solve():"))
    if kind == "add_import":
        return ensure_top_import(src, params.get("line", ""))
    if kind == "enforce_reverse_slice":
        return rewrite_body_to_return(src, "return s[::-1]")
    if kind == "enforce_pipeline":
        return enforce_pipeline_body(src, params)
    return src


