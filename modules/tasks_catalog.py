from __future__ import annotations

from typing import Any, Dict, List, Optional
import json
import os
from pathlib import Path
import random


CATALOG_PATH_DEFAULT = "data/catalog/tasks.jsonl"


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return bool(default)
    s = str(v).strip().lower()
    return s not in ("", "0", "false", "no")


def _env_str(name: str, default: str = "") -> str:
    v = os.environ.get(name)
    return str(v) if v is not None else str(default)


def load_catalog(path: Optional[str] = None) -> List[Dict[str, Any]]:
    p = Path(path or CATALOG_PATH_DEFAULT)
    if not p.exists():
        return []
    items: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    items.append(obj)
            except Exception:
                continue
    return items


def _match_tags(item_tags: List[str], want_tags: List[str]) -> bool:
    if not want_tags:
        return True
    its = set((item_tags or []))
    for t in want_tags:
        if t in its:
            return True
    return False


def pick_task(level: int, tags: Optional[List[str]] = None, path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    items = load_catalog(path)
    if not items:
        return None
    try:
        tag_env = _env_str("SELFPLAY_TASK_TAGS", "").strip()
        want_tags = [s.strip() for s in tag_env.split(",") if s.strip()] if tag_env else (tags or [])
    except Exception:
        want_tags = tags or []
    # Filter by difficulty and tags
    def ok(it: Dict[str, Any]) -> bool:
        try:
            diff = int(it.get("difficulty", 0))
        except Exception:
            diff = 0
        if diff > min(5, int(level) + 2):
            return False
        return _match_tags(list(it.get("tags", []) or []), want_tags)

    pool = [it for it in items if ok(it) and (not bool(it.get("eval_only", False)))]
    if not pool:
        pool = [it for it in items if not bool(it.get("eval_only", False))]
    if not pool:
        return None
    # Optional seeded RNG for reproducibility
    seed_env = os.environ.get("SELFPLAY_SEED_EP") or os.environ.get("SELFPLAY_SEED")
    rng = random.Random(int(seed_env)) if (seed_env and str(seed_env).strip() != "") else random.Random()
    return rng.choice(pool)


def to_spec(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        name = str(item.get("name", "")).strip() or str(item.get("id", "")).strip()
        sig = str(item.get("signature", "")).strip()
        desc = str(item.get("description", "")).strip()
        examples = list(item.get("examples", []) or [])
        if not (name and sig and examples):
            return None
        tests = []
        for ex in examples:
            if not isinstance(ex, dict):
                continue
            inp = ex.get("inp")
            out = ex.get("out")
            if inp is None or (out is None):
                continue
            tests.append({"inp": list(inp) if isinstance(inp, list) else inp, "out": out})
        if not tests:
            return None
        return {"name": name, "signature": sig, "tests": tests, "description": desc}
    except Exception:
        return None


