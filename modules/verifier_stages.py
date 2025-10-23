from .common_imports import *
from dataclasses import dataclass


# Lightweight staged verifier with partial credit shaping


@dataclass
class StageScore:
    format_ok: float
    compile_ok: float
    signature_ok: float
    style_ok: float
    tests_pass: float


_FENCE_RE = re.compile(r"^```", re.MULTILINE)


def looks_like_pure_code(src: str) -> bool:
    try:
        if _FENCE_RE.search(src or ""):
            return False
        s = (src or "").lstrip()
        if s.lower().startswith("python"):
            return False
        # Heuristic: must contain either a top import or a def solve line
        return bool(re.search(r"^\s*(from\s+\w|import\s+\w|def\s+solve\s*\(", s, flags=re.MULTILINE))
    except Exception:
        return False


def signature_matches(src: str, signature: str) -> bool:
    try:
        want_name = "solve"
        m = re.search(r"def\s+(\w+)\s*\(", signature or "")
        if m:
            want_name = m.group(1)
        m2 = re.search(r"^\s*def\s+(\w+)\s*\(", src or "", flags=re.MULTILINE)
        return bool(m2 and m2.group(1) == want_name)
    except Exception:
        return False


def _static_checks(src: str, *, allowed_stdlib: bool = True) -> tuple[float, list[str]]:
    import ast as _ast
    try:
        tree = _ast.parse(src)
    except Exception as e:
        return 0.0, [f"parse_error: {e}"]
    names: set[str] = set()
    imports: list[str] = []
    banned_names = {"open", "subprocess", "os.system", "sys.exit", "eval", "exec"}
    hints: list[str] = []
    for n in _ast.walk(tree):
        if isinstance(n, _ast.Name):
            names.add(n.id)
        if isinstance(n, (_ast.Import, _ast.ImportFrom)):
            if isinstance(n, _ast.ImportFrom):
                if n.module:
                    imports.append(n.module.split(".")[0])
            else:
                for a in n.names:
                    imports.append(a.name.split(".")[0])
        if isinstance(n, _ast.Call) and isinstance(getattr(n, "func", None), _ast.Name) and getattr(n.func, "id", "") in {"eval", "exec"}:
            return 0.0, ["banned: eval/exec"]
    try:
        if any(b in src for b in banned_names):
            return 0.0, ["banned name used"]
    except Exception:
        pass
    if allowed_stdlib:
        try:
            import sys as _sys
            allowed = set(getattr(_sys, "stdlib_module_names", set()) or set())
        except Exception:
            allowed = {"math", "functools", "itertools", "collections", "heapq", "bisect", "random"}
        for m in imports:
            if m and m not in allowed:
                hints.append(f"non-stdlib import: {m}")
                return 0.0, hints
    # Undefined names hinting (best-effort)
    try:
        import builtins as _bi
        undefined = [n for n in names if not hasattr(_bi, n)]
        if undefined:
            hints.append("undefined: " + ",".join(sorted(undefined)))
    except Exception:
        pass
    return 1.0, hints


def _safe_compile(src: str) -> tuple[bool, Any]:
    g: Dict[str, Any] = {"__builtins__": {}}
    loc: Dict[str, Any] = {}
    for k in [
        "abs","all","any","enumerate","len","range","min","max","sum","map","filter",
        "zip","sorted","reversed","list","tuple","dict","set","bool","int","float","str","print","__import__",
    ]:
        try:
            g["__builtins__"][k] = getattr(__builtins__, k)
        except Exception:
            pass
    try:
        exec(src, g, loc)
        return True, loc
    except Exception as e:
        return False, str(e)


def _run_tests(compiled_loc: Dict[str, Any] | None, tests: list[dict]) -> float:
    if not isinstance(compiled_loc, dict):
        return 0.0
    fn = compiled_loc.get("solve")
    if not callable(fn):
        return 0.0
    passed = 0
    total = max(1, len(tests or []))
    try:
        for t in (tests or []):
            ok = False
            try:
                out = fn(*t.get("inp", []))
                ok = (out == t.get("out"))
            except Exception:
                ok = False
            if ok:
                passed += 1
    except Exception:
        return 0.0
    return float(passed) / float(total)


def grade_staged(src: str, task: Dict[str, Any]) -> tuple[StageScore, list[str]]:
    fmt = 1.0 if looks_like_pure_code(src) else 0.0
    sig_ok = 1.0 if signature_matches(src, str(task.get("signature", "def solve():"))) else 0.0
    style_ok, hints = _static_checks(src, allowed_stdlib=True)
    comp_ok, mod_or_err = _safe_compile(src)
    tests_pass = _run_tests(mod_or_err if comp_ok else None, task.get("tests", [])) if comp_ok else 0.0
    return StageScore(fmt, 1.0 if comp_ok else 0.0, sig_ok, float(style_ok), float(tests_pass)), hints


def stage_reward(sc: StageScore) -> float:
    return (
        0.10 * sc.format_ok
        + 0.10 * sc.signature_ok
        + 0.20 * sc.style_ok
        + 0.20 * sc.compile_ok
        + 0.40 * sc.tests_pass
    )


