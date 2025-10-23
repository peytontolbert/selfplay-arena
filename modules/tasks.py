from .common_imports import *
try:
    from .tasks_foundry import _REGISTRY as _FOUNDRY_REG, _mk_tests as _FOUNDRY_MK, TaskTemplate as _FT
except Exception:
    _FOUNDRY_REG = []  # type: ignore

try:
    from .tasks_catalog import pick_task as _CAT_PICK, to_spec as _CAT_TO_SPEC  # type: ignore
except Exception:
    _CAT_PICK = None  # type: ignore
    _CAT_TO_SPEC = None  # type: ignore

def sample_task(level: int) -> Dict[str, Any]:
    import random
    # Primitive-only mode: skip foundry/task templates entirely
    try:
        prim_only = str(os.environ.get("SELFPLAY_PRIMITIVE_ONLY", "")).strip() not in ("", "0", "false", "False")
        prim_only = prim_only or (str(os.environ.get("SELFPLAY_BLOCK_IMPORTS", "")).strip() not in ("", "0", "false", "False"))
    except Exception:
        prim_only = False

    # Prefer foundry templates when available and not in primitive-only mode
    try:
        if _FOUNDRY_REG and (not prim_only) and level >= 0:
            # Optional tag filter from env
            tag_env = str(os.environ.get("SELFPLAY_TASK_TAGS", "")).strip()
            want_tags = [s.strip() for s in tag_env.split(",") if s.strip()] if tag_env else []
            # Filter by difficulty: allow within level+2
            def _ok(t: _FT) -> bool:  # type: ignore
                diff_ok = getattr(t, "difficulty", 0) <= min(5, int(level) + 2)
                tag_ok = (not want_tags) or any((tg in getattr(t, "tags", [])) for tg in want_tags)
                return bool(diff_ok and tag_ok)
            cand = [t for t in _FOUNDRY_REG if _ok(t)]
            if not cand:
                cand = list(_FOUNDRY_REG)
            # Seeded RNG for reproducibility when SELFPLAY_SEED is set
            try:
                # Episode-scoped seed has priority for reproducibility across steps
                seed_env = os.environ.get("SELFPLAY_SEED_EP")
                if seed_env is None or str(seed_env).strip() == "":
                    seed_env = os.environ.get("SELFPLAY_SEED")
                seed_val = int(seed_env) if seed_env is not None and str(seed_env).strip() != "" else None
            except Exception:
                seed_val = None
            rng = random.Random(seed_val) if seed_val is not None else random.Random()
            # Optional weighting by coverage weights (from embed_tasks tool)
            try:
                w_path = os.environ.get("SELFPLAY_WEIGHTS_JSON")
                weights = {}
                if w_path and str(w_path).strip():
                    import json as _json
                    from pathlib import Path as _Path
                    p = _Path(str(w_path)).resolve()
                    if p.exists():
                        obj = _json.loads(p.read_text(encoding="utf-8"))
                        weights = obj.get("weights", {}) if isinstance(obj, dict) else {}
                if weights:
                    # Build weighted list; ensure every candidate has at least small weight
                    pool = []
                    for t in cand:
                        key = str(getattr(t, "task_id", None) or getattr(t, "name", ""))
                        w = float(weights.get(key, 1.0))
                        w = 0.0 if w < 0 else w
                        # Convert to small integer multiplicity cap
                        k = int(max(1, min(10, round(w))))
                        pool.extend([t] * k)
                    if pool:
                        T = rng.choice(pool)
                    else:
                        T = rng.choice(cand)
                else:
                    T = rng.choice(cand)
            except Exception:
                T = rng.choice(cand)
            inputs, oracle = T.sampler(rng)
            # Base tests
            tests = _FOUNDRY_MK(inputs, oracle)
            # Metamorphic expansion
            try:
                for mr in getattr(T, "metamorphics", []) or []:
                    try:
                        for (inp, out) in mr(inputs, oracle):
                            tests.append({"inp": list(inp), "out": out})
                    except Exception:
                        continue
            except Exception:
                pass
            # cap tests ~8..32
            if len(tests) < 8:
                base = list(tests)
                while len(tests) < 8 and base:
                    tests.append(base[len(tests) % len(base)])
            tests = tests[:32]
            return {"name": T.name, "signature": T.signature, "tests": tests, "description": getattr(T, "description", T.name)}
    except Exception:
        pass

    # Try catalog-backed primitives/tasks
    try:
        if _CAT_PICK and _CAT_TO_SPEC:
            cat_path = os.environ.get("SELFPLAY_CATALOG_PATH") or None
            item = _CAT_PICK(level, path=cat_path)
            spec = _CAT_TO_SPEC(item) if item else None
            if spec:
                return spec
    except Exception:
        pass
    # If we reach here, no task source produced a spec
    raise RuntimeError("no_task_available: catalog empty and foundry unavailable or disabled")


def render_prompt(spec: Dict[str, Any]) -> str:
    t = spec["name"]
    sig = spec["signature"]
    desc = str(spec.get("description", "")).strip()
    try:
        prim_mode = str(os.environ.get("SELFPLAY_PRIMITIVE_ONLY", "")).strip() not in ("", "0", "false", "False")
        prim_mode = prim_mode or (str(os.environ.get("SELFPLAY_BLOCK_IMPORTS", "")).strip() not in ("", "0", "false", "False"))
    except Exception:
        prim_mode = False
    if prim_mode:
        return (
            "You are a senior Python engineer. Output ONLY code.\n"
            f"Task: {t}\n"
            + (f"Description: {desc}\n" if desc else "") +
            f"Signature:\n```python\n{sig}\n```\n"
            "Rules:\n"
            "- Primitive-only: leetcode style, NO imports. Use arithmetic, control-flow, slicing, comprehensions, and pure python.\n"
            "Checklist: exact signature, no preamble/backticks, no imports.\n"
            "Emit only the function code block.\nAnswer:"
        )
    else:
        return (
            "You are a senior Python engineer. Output ONLY code.\n"
            f"Task: {t}\n"
            + (f"Description: {desc}\n" if desc else "") +
            f"Signature:\n```python\n{sig}\n```\n"
            "Rules:\n"
            "- Self-contained solution. If you need helpers, define them or import from the Python standard library as needed.\n"
            "- Allowed: standard library imports. Disallowed: external packages, file/network I/O, subprocess, side effects.\n"
            "- If you import from the standard library, include the import.\n"
            "- Prefer pure function behavior and deterministic outputs.\n"
            "Disallowed (zero credit): any prefix like 'python', markdown fences, wrong function name, comments, or explanations.\n"
            "Checklist: exact signature, no preamble/backticks, include stdlib imports if used.\n"
            "Emit only code: optional imports then the single function matching the signature.\nAnswer:"
        )

