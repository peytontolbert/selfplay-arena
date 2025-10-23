from __future__ import annotations

from .common_imports import *
from .generation import generate_text
from .tasks_foundry import _REGISTRY as _FOUNDRY_REG, _mk_tests as _FOUNDRY_MK, TaskTemplate as _FT  # type: ignore


def _list_templates(level: int, want_tags: list[str]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for t in _FOUNDRY_REG:
        try:
            name = getattr(t, "name", "")
            sig = getattr(t, "signature", "")
            tags = list(getattr(t, "tags", []) or [])
            diff = int(getattr(t, "difficulty", 0))
            ok_diff = diff <= min(5, int(level) + 2)
            ok_tags = (not want_tags) or any((tg in tags) for tg in want_tags)
            if ok_diff and ok_tags:
                items.append({"name": name, "signature": sig, "tags": tags, "difficulty": diff})
        except Exception:
            continue
    if not items:
        # Fallback to all templates if filter was too strict
        for t in _FOUNDRY_REG:
            try:
                items.append({
                    "name": getattr(t, "name", ""),
                    "signature": getattr(t, "signature", ""),
                    "tags": list(getattr(t, "tags", []) or []),
                    "difficulty": int(getattr(t, "difficulty", 0)),
                })
            except Exception:
                continue
    return items


def llm_sample_task(tok, model, level: int, tags: list[str] | None = None, log_prompts: bool = False) -> Dict[str, Any]:
    """Use the LLM to choose a foundry template, then instantiate tests via sampler/metamorphics.

    Returns a TaskSpec compatible with render_prompt and run_and_test.
    """
    want_tags = list(tags or [])
    items = _list_templates(level, want_tags)
    # Build a concise selection prompt
    options_text = "\n".join(
        f"- name: {it['name']} | diff: {it['difficulty']} | tags: {','.join(it['tags'])} | sig: {it['signature']}" for it in items[:40]
    )
    system = (
        "You are selecting a task template for a code selfplay benchmark. "
        "Return ONLY a compact JSON object with the chosen template name."
    )
    user = (
        "Templates (subset):\n" + options_text +
        f"\n\nLevel: {int(level)}. Prefer difficulty <= level+2. "
        + (f"Prefer tags: {','.join(want_tags)}. " if want_tags else "") +
        "Respond with JSON of the form {\"name\": \"<template_name>\"} and nothing else."
    )
    logger = get_prompt_logger("foundry", bool(log_prompts))  # type: ignore
    if logger:
        try:
            logger.log_text("prompt", system + "\n\n" + user)
        except Exception:
            pass
    # Try chat first; fallback to generate
    try:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = str(model.chat(messages, max_new_tokens=128, temperature=0.0))
    except Exception:
        text = str(generate_text(tok, model, user, max_new_tokens=128))
    if logger:
        try:
            logger.log_text("response", text)
        except Exception:
            pass
    # Parse JSON {"name": "..."}
    sel_name = None
    try:
        import json as _json  # type: ignore
        sel_name = str((_json.loads(text) or {}).get("name", "")).strip() or None
    except Exception:
        sel_name = None
    # Fallback: try to extract a name token from free text
    if not sel_name:
        try:
            for it in items:
                if it["name"] in text:
                    sel_name = it["name"]
                    break
        except Exception:
            sel_name = None
    # Choose template object
    T: _FT | None = None  # type: ignore
    try:
        for t in _FOUNDRY_REG:
            if getattr(t, "name", None) == sel_name:
                T = t
                break
    except Exception:
        T = None
    if T is None:
        # Fallback: choose first filtered item or any
        try:
            target = items[0] if items else None
            if target is not None:
                for t in _FOUNDRY_REG:
                    if getattr(t, "name", None) == target.get("name"):
                        T = t
                        break
        except Exception:
            T = None
    if T is None and _FOUNDRY_REG:
        T = _FOUNDRY_REG[0]
    if T is None:
        raise ValueError("no_foundry_templates")

    # Seeded RNG similar to tasks.sample_task
    import random as _rnd  # type: ignore
    try:
        seed_env = os.environ.get("SELFPLAY_SEED_EP")
        if seed_env is None or str(seed_env).strip() == "":
            seed_env = os.environ.get("SELFPLAY_SEED")
        seed_val = int(seed_env) if seed_env is not None and str(seed_env).strip() != "" else None
    except Exception:
        seed_val = None
    rng = _rnd.Random(seed_val) if seed_val is not None else _rnd.Random()

    # Instantiate tests
    inputs, oracle = T.sampler(rng)
    tests = _FOUNDRY_MK(inputs, oracle)
    try:
        for mr in getattr(T, "metamorphics", []) or []:
            try:
                for (inp, out) in mr(inputs, oracle):
                    tests.append({"inp": list(inp), "out": out})
            except Exception:
                continue
    except Exception:
        pass
    if len(tests) < 8:
        base = list(tests)
        while len(tests) < 8 and base:
            tests.append(base[len(tests) % len(base)])
    tests = tests[:32]
    return {"name": getattr(T, "name", "foundry"), "signature": getattr(T, "signature", "def solve(n:int)->int:"), "tests": tests}


