from .common_imports import *
from .text_utils import extract_first_fenced_block
import ast

def _safe_builtins() -> Dict[str, Any]:
    # Build a minimal allowed builtins dict and expose it both as __builtins__ and globals
    allowed: Dict[str, Any] = {}
    for k in [
        "abs","all","any","enumerate","len","range","min","max","sum","map","filter",
        # add numeric and sequence helpers commonly needed
        "zip","sorted","reversed","list","tuple","dict","set", "bool", "int", "float", "str", "print",
        # allow stdlib imports (episode gate handles policy)
        "__import__"
    ]:
        try:
            allowed[k] = getattr(__builtins__, k)
        except Exception:
            pass
    b: Dict[str, Any] = {"__builtins__": allowed}
    b.update(allowed)
    return b

def _worker_run_one(code_str: str, sig: str, args: list) -> Tuple[bool, Any]:
    """Top-level worker: exec the candidate in a fresh sandbox and run one test.
    Returns (ok, value_or_error_string)."""
    # Use a single shared namespace so imports are visible to solve() globals
    env: Dict[str, Any] = _safe_builtins()
    # Build full source robustly to avoid nested def solve
    try:
        src = _compose_src(code_str, sig)
    except Exception:
        src = (code_str if re.match(r"^def\s+solve\s*\(", code_str)
               else sig + "\n" + "\n".join((("    " + ln) if ln.strip() else ln) for ln in code_str.splitlines()))
    try:
        exec(src, env, env)
        solve = env.get("solve")
        if not callable(solve):
            return (False, "no_solve")
        return (True, solve(*args))
    except Exception as e:
        return (False, str(e))

def _compose_src(code_str: str, sig: str) -> str:
    """Compose executable source. Preserve top-level imports + solve() when present.

    Fallbacks:
    - If only a solve signature is present, extract its indented body and attach to provided signature.
    - If body-only code is provided, wrap it under the provided signature.
    """
    s = code_str.lstrip("\ufeff")
    # Try to preserve imports + solve block using AST
    try:
        tree = ast.parse(s)
        lines = s.splitlines()
        # collect import spans
        import_spans: List[Tuple[int, int]] = []
        for node in getattr(tree, "body", []):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                a = max(1, getattr(node, "lineno", 1))
                b = max(a, getattr(node, "end_lineno", a))
                import_spans.append((a, b))
        # find solve()
        solve_node = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and getattr(node, "name", "") == "solve":
                solve_node = node
                break
        if solve_node is not None:
            s_a = max(1, getattr(solve_node, "lineno", 1))
            s_b = max(s_a, getattr(solve_node, "end_lineno", s_a))
            chunks: List[str] = []
            seen: set[str] = set()
            for a, b in import_spans:
                block = "\n".join(lines[a - 1:b]).strip()
                if block and block not in seen:
                    seen.add(block)
                    chunks.append(block)
            solve_block = "\n".join(lines[s_a - 1:s_b])
            if chunks:
                chunks.append("")
            chunks.append(solve_block)
            return "\n".join(chunks)
    except Exception:
        pass
    # If text already starts with a full def solve, accept it as-is
    s_strip = s.lstrip()
    if s_strip.startswith("def solve"):
        return s_strip
    # If a solve signature exists somewhere, extract its indented body and attach to provided signature
    m = re.search(r"^\s*def\s+solve\s*\(.*\):\s*$", s, flags=re.MULTILINE)
    if m:
        lines = s.splitlines()
        idx = 0
        for i, ln in enumerate(lines):
            if re.match(r"^\s*def\s+solve\s*\(.*\):\s*$", ln):
                idx = i
                break
        body_lines: List[str] = []
        for ln in lines[idx + 1:]:
            if not ln.strip():
                body_lines.append(ln)
                continue
            if re.match(r"^\S", ln):
                break
            body_lines.append(ln)
        return sig + "\n" + "\n".join((("    " + ln) if ln.strip() else ln) for ln in body_lines)
    # Otherwise treat input as body-only and wrap
    return sig + "\n" + "\n".join((("    " + ln) if ln.strip() else ln) for ln in s.splitlines())


def _worker_run_one_subproc(code_str: str, sig: str, args: list, timeout_sec: float) -> Tuple[bool, Any]:
    """Execute one test in an isolated tiny subprocess to avoid heavy imports/pickling."""
    try:
        import base64 as _b64  # type: ignore
        import tempfile as _tmp  # type: ignore
        # Pre-compose full source in parent to avoid quoting issues in child
        try:
            src_full = _compose_src(code_str, sig)
        except Exception:
            src_full = code_str
        payload_env = {
            "SRC": _b64.b64encode(src_full.encode("utf-8")).decode("ascii"),
            "A": _b64.b64encode(json.dumps(args).encode("utf-8")).decode("ascii"),
        }
        script_content = (
            "import os, json, base64, builtins\n"
            "src = base64.b64decode(os.environ['SRC']).decode('utf-8')\n"
            "args = json.loads(base64.b64decode(os.environ['A']).decode('utf-8'))\n"
            # Build a minimal, explicit builtins dict and expose it
            "allowed = {}\n"
            "for k in ['abs','all','any','enumerate','len','range','min','max','sum','map','filter','zip','sorted','reversed','list','tuple','dict','set','bool','int','float','str','print','__import__']:\n"
            "    try: allowed[k] = getattr(builtins, k)\n"
            "    except Exception: pass\n"
            "env = {'__builtins__': allowed}\n"
            "env.update(allowed)\n"
            "try:\n"
            "    exec(src, env, env)\n"
            "    solve = env.get('solve')\n"
            "    if not callable(solve):\n"
            "        print(json.dumps({'ok': False, 'err': 'no_solve'})); raise SystemExit(0)\n"
            "    out = solve(*args)\n"
            "    print(json.dumps({'ok': True, 'out': out}))\n"
            "except Exception as e:\n"
            "    print(json.dumps({'ok': False, 'err': str(e)}))\n"
        )
        tmp = None
        try:
            tmp = _tmp.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8")
            tmp.write(script_content)
            tmp.flush()
            tmp_path = tmp.name
        finally:
            try:
                if tmp is not None:
                    tmp.close()
            except Exception:
                pass
        try:
            p = subprocess.run([sys.executable, tmp_path], env={**os.environ, **payload_env}, capture_output=True, text=True, timeout=float(timeout_sec))
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
        txt = (p.stdout or "").strip()
        if not txt:
            err = f"no_output rc={p.returncode} stderr={(p.stderr or '').strip()}"
            return (False, err)
        try:
            obj = json.loads(txt)
        except Exception:
            err = f"bad_json rc={p.returncode} stderr={(p.stderr or '').strip()} out={txt}"
            return (False, err)
        if bool(obj.get("ok")):
            return True, obj.get("out")
        return (False, str(obj.get('err')))
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, str(e)

def _values_equal(a: Any, b: Any) -> bool:
    # Numeric tolerance for floats
    try:
        import numbers as _nums  # type: ignore
        if isinstance(a, _nums.Number) and isinstance(b, _nums.Number):
            # Use isclose for floats; ints will compare exactly with isclose as well
            return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    except Exception:
        pass
    # Sequences
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_values_equal(x, y) for x, y in zip(a, b))
    # Dicts
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_values_equal(a[k], b[k]) for k in a.keys())
    return a == b


def _normalize_io_text(s: str) -> str:
    """Normalize stdout-like text for comparison.

    - Normalize newlines to \n
    - Trim trailing spaces on each line
    - Drop trailing newline at end
    """
    try:
        t = str(s).replace("\r\n", "\n").replace("\r", "\n")
        lines = [ln.rstrip() for ln in t.split("\n")]
        # Remove a single trailing empty line produced by final newline
        while lines and lines[-1] == "":
            lines.pop()
        return "\n".join(lines)
    except Exception:
        return str(s).strip()


def _run_stdio_case_python(code_str: str, stdin_text: str, timeout_sec: float) -> Tuple[bool, str | str]:
    """Run a full Python program with given stdin; return (ok, stdout_or_err).

    Writes the candidate code to a temporary file and executes it in a
    subprocess with a per-test timeout. Stdout is captured for comparison.
    """
    import tempfile as _tmp  # type: ignore
    try:
        # Strip accidental code fences
        txt = code_str.strip()
        blk = extract_first_fenced_block(txt)
        if blk is not None:
            txt = blk.strip()
        tmpf = None
        try:
            tmpf = _tmp.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8")
            tmpf.write(txt)
            tmpf.flush()
            path = tmpf.name
        finally:
            try:
                if tmpf is not None:
                    tmpf.close()
            except Exception:
                pass
        try:
            p = subprocess.run([sys.executable, path], input=str(stdin_text), capture_output=True, text=True, timeout=float(timeout_sec))
        finally:
            try:
                os.unlink(path)
            except Exception:
                pass
        if p.returncode != 0:
            err = (p.stderr or "").strip()
            return False, (err or f"rc={p.returncode}")
        return True, (p.stdout or "")
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, str(e)

def run_and_test(code: str, spec: Dict[str, Any], ex: Any | None = None) -> Tuple[bool, Dict[str, Any]]:
    g: Dict[str, Any] = _safe_builtins()
    loc: Dict[str, Any] = {}
    try:
        # Per-test timeout
        try:
            test_timeout = float(os.environ.get("SELFPLAY_TEST_TIMEOUT_SEC", "2.5") or 2.5)
        except Exception:
            test_timeout = 2.5

        # Branch: stdio vs function mode
        if str(spec.get("io_mode", "")).strip().lower() == "stdio":
            lang = str(spec.get("lang", "python")).strip().lower() or "python"
            passed, total = 0, len(spec.get("tests", []))
            timeouts = 0
            first_failure: Any | None = None
            first_mismatch: Dict[str, Any] | None = None
            for tcase in spec.get("tests", []):
                inp_txt = str(tcase.get("stdin", ""))
                want_txt = _normalize_io_text(str(tcase.get("stdout", "")).rstrip("\n"))
                if lang != "python":
                    # Currently only Python is supported in-arena
                    if first_failure is None:
                        first_failure = f"unsupported_lang:{lang}"
                    continue
                ok_case, out_or_err = _run_stdio_case_python(code, inp_txt, timeout_sec=test_timeout)
                if (not ok_case) and out_or_err == "timeout":
                    timeouts += 1
                if ok_case:
                    got_txt = _normalize_io_text(str(out_or_err))
                    if got_txt == want_txt:
                        passed += 1
                    elif first_mismatch is None:
                        first_mismatch = {"stdin": inp_txt, "want": want_txt, "got": got_txt}
                else:
                    if first_failure is None:
                        first_failure = out_or_err
            ok = passed == total
            rep: Dict[str, Any] = {"passed": passed, "total": total, "timeouts": timeouts}
            if first_failure is not None:
                rep["first_failure"] = first_failure
            if first_mismatch is not None:
                rep["first_mismatch"] = first_mismatch
            return ok, rep

        # Default: function signature mode
        # Normalize incoming code: accept either full def solve(...) or body-only
        txt = code.strip()
        blk = extract_first_fenced_block(txt)
        if blk is not None:
            txt = blk.strip()
        passed, total = 0, len(spec["tests"])
        timeouts = 0
        first_failure: Any | None = None
        first_mismatch: Dict[str, Any] | None = None
        for tcase in spec["tests"]:
            ok_case, out_val = _worker_run_one_subproc(txt, spec["signature"], tcase["inp"], timeout_sec=test_timeout)
            if (not ok_case) and out_val == "timeout":
                timeouts += 1
            if ok_case and _values_equal(out_val, tcase["out"]):
                passed += 1
            else:
                if (not ok_case) and first_failure is None:
                    first_failure = out_val
                if ok_case and first_mismatch is None:
                    try:
                        first_mismatch = {"inp": tcase.get("inp"), "want": tcase.get("out"), "got": out_val}
                    except Exception:
                        first_mismatch = None
        ok = passed == total
        rep: Dict[str, Any] = {"passed": passed, "total": total, "timeouts": timeouts}
        if first_failure is not None:
            rep["first_failure"] = first_failure
        if first_mismatch is not None:
            rep["first_mismatch"] = first_mismatch
        return ok, rep
    except Exception as e:
        return False, {"err": str(e)}


def run_subset_tests(code: str, spec: Dict[str, Any], k: int = 3) -> Tuple[float, Dict[str, Any]]:
    """Run a quick subset of tests (first k) to cheaply screen candidates.

    Returns (pass_ratio_on_subset, rep_dict_like_full_runner).
    """
    g: Dict[str, Any] = _safe_builtins()
    loc: Dict[str, Any] = {}
    try:
        try:
            test_timeout = float(os.environ.get("SELFPLAY_TEST_TIMEOUT_SEC", "2.5") or 2.5)
        except Exception:
            test_timeout = 2.5
        try:
            subset_k = max(1, int(k))
        except Exception:
            subset_k = max(1, int(os.environ.get("SELFPLAY_PRECHECK_K", "3") or 3))
        tests = spec.get("tests", [])
        sub = tests[: min(len(tests), subset_k)]

        if str(spec.get("io_mode", "")).strip().lower() == "stdio":
            lang = str(spec.get("lang", "python")).strip().lower() or "python"
            passed, total = 0, len(sub)
            timeouts = 0
            first_failure: Any | None = None
            for tcase in sub:
                inp_txt = str(tcase.get("stdin", ""))
                want_txt = _normalize_io_text(str(tcase.get("stdout", "")).rstrip("\n"))
                if lang != "python":
                    if first_failure is None:
                        first_failure = f"unsupported_lang:{lang}"
                    continue
                ok_case, out_or_err = _run_stdio_case_python(code, inp_txt, timeout_sec=test_timeout)
                if (not ok_case) and out_or_err == "timeout":
                    timeouts += 1
                if ok_case:
                    got_txt = _normalize_io_text(str(out_or_err))
                    if got_txt == want_txt:
                        passed += 1
                elif (not ok_case) and first_failure is None:
                    first_failure = out_or_err
            rep: Dict[str, Any] = {"passed": passed, "total": total, "timeouts": timeouts}
            if first_failure is not None:
                rep["first_failure"] = first_failure
            pr = (float(passed) / float(max(1, total))) if total > 0 else 0.0
            return pr, rep

        # Default: function signature mode
        txt = code.strip()
        blk2 = extract_first_fenced_block(txt)
        if blk2 is not None:
            txt = blk2.strip()
        passed, total = 0, len(sub)
        timeouts = 0
        first_failure: Any | None = None
        for tcase in sub:
            ok_case, out_val = _worker_run_one_subproc(txt, spec["signature"], tcase["inp"], timeout_sec=test_timeout)
            if (not ok_case) and out_val == "timeout":
                timeouts += 1
            if ok_case and _values_equal(out_val, tcase["out"]):
                passed += 1
            elif (not ok_case) and first_failure is None:
                first_failure = out_val
        rep: Dict[str, Any] = {"passed": passed, "total": total, "timeouts": timeouts}
        if first_failure is not None:
            rep["first_failure"] = first_failure
        pr = (float(passed) / float(max(1, total))) if total > 0 else 0.0
        return pr, rep
    except Exception as e:
        return 0.0, {"err": str(e), "passed": 0, "total": 0, "timeouts": 0}

