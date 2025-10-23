#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def _hash_to_int(s: str) -> int:
    h = hashlib.sha256(s.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big", signed=False)


def _iter_registry():
    # Lazy import to avoid heavy imports unless this tool is used
    from modules.tasks_foundry import _REGISTRY, TaskTemplate, build_tests  # type: ignore
    return _REGISTRY, TaskTemplate, build_tests


def _select_templates(registry: list, tags: List[str], difficulty_max: Optional[int]) -> List[Any]:
    out: List[Any] = []
    for t in registry:
        if tags:
            tg = getattr(t, "tags", []) or []
            if not any(tt in tg for tt in tags):
                continue
        if difficulty_max is not None:
            try:
                if int(getattr(t, "difficulty", 0)) > int(difficulty_max):
                    continue
            except Exception:
                pass
        out.append(t)
    return out


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _write_sharded_jsonl(rows: Iterable[Dict[str, Any]], out_dir: Path, shard_size: int) -> Dict[str, Any]:
    _ensure_dir(out_dir)
    idx = 0
    shard_idx = 0
    fh = None
    shard_path = None
    counts: Dict[str, int] = {"rows": 0, "shards": 0}
    try:
        for row in rows:
            if fh is None or (idx % shard_size == 0):
                if fh is not None:
                    fh.close()
                shard_idx += 1
                counts["shards"] = shard_idx
                shard_path = out_dir / f"shard-{shard_idx:05d}.jsonl"
                fh = open(shard_path, "w", encoding="utf-8")
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            idx += 1
        counts["rows"] = idx
    finally:
        if fh is not None:
            fh.close()
    return counts


def _load_weights(path: Optional[str]) -> Dict[str, float]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        w = obj.get("weights") if isinstance(obj, dict) else None
        if isinstance(w, dict):
            out: Dict[str, float] = {}
            for k, v in w.items():
                try:
                    out[str(k)] = float(v)
                except Exception:
                    continue
            return out
    except Exception:
        return {}
    return {}


def generate_rows(
    per_task: int,
    seed: int,
    max_tests: int,
    tags: List[str],
    difficulty_max: Optional[int],
    split: str,
    weights_path: Optional[str] = None,
) -> Iterable[Dict[str, Any]]:
    registry, TaskTemplate, build_tests = _iter_registry()
    templates = _select_templates(registry, tags, difficulty_max)
    weights = _load_weights(weights_path)
    # Determine per-template quotas reweighted by coverage weights
    quotas: List[tuple[Any, int]] = []
    for t in templates:
        key = str(getattr(t, "task_id", None) or getattr(t, "name", ""))
        w = float(weights.get(key, 1.0)) if weights else 1.0
        n = int(round(max(0, per_task) * max(0.0, w)))
        if per_task > 0 and n == 0:
            n = 1
        quotas.append((t, n))
    for t, n in quotas:
        if n <= 0:
            continue
        # Stable base seed per template
        base = seed ^ _hash_to_int(str(getattr(t, "task_id", getattr(t, "name", ""))))
        for i in range(n):
            s = base ^ (i * 0x9E3779B97F4A7C15 & ((1 << 64) - 1))
            spec = build_tests(t, seed=int(s & 0x7FFFFFFF), max_tests=max_tests)
            yield {
                "task_id": getattr(t, "task_id", getattr(t, "name", "")),
                "name": spec.get("name"),
                "signature": spec.get("signature"),
                "description": spec.get("description"),
                "gen_version": getattr(t, "generator_version", "v1"),
                "seed": int(s & 0x7FFFFFFF),
                "split": split,
                "difficulty": int(getattr(t, "difficulty", 0)),
                "tags": list(getattr(t, "tags", []) or []),
                "domain_path": list(getattr(t, "domain_path", []) or []),
                "prohibitions": list(getattr(t, "prohibitions", []) or []),
                "requirements": list(getattr(t, "requirements", []) or []),
                "tests": list(spec.get("tests", []) or []),
            }


def write_manifest(out_dir: Path, meta: Dict[str, Any]) -> None:
    _ensure_dir(out_dir)
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output directory for sharded JSONL")
    ap.add_argument("--per_task", type=int, default=1000, help="Rows per template")
    ap.add_argument("--seed", type=int, default=1337, help="Global base seed")
    ap.add_argument("--max_tests", type=int, default=32, help="Max tests per row/spec")
    ap.add_argument("--shard_size", type=int, default=10000, help="Rows per shard")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"], help="Split label")
    ap.add_argument("--tags", default="primitive", help="Comma-separated tag filter; empty for all")
    ap.add_argument("--difficulty_max", type=int, default=None, help="Max difficulty inclusive")
    ap.add_argument("--weights", default=None, help="Optional coverage weights JSON from embed_tasks.py")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    tags = [s.strip() for s in str(args.tags or "").split(",") if s.strip()]
    rows = generate_rows(
        per_task=int(args.per_task),
        seed=int(args.seed),
        max_tests=int(args.max_tests),
        tags=tags,
        difficulty_max=(int(args.difficulty_max) if args.difficulty_max is not None else None),
        split=str(args.split),
        weights_path=str(args.weights) if args.weights else None,
    )
    stats = _write_sharded_jsonl(rows, out_dir, shard_size=int(args.shard_size))
    write_manifest(
        out_dir,
        {
            "kind": "primitive_tasks_generated",
            "seed": int(args.seed),
            "per_task": int(args.per_task),
            "max_tests": int(args.max_tests),
            "shard_size": int(args.shard_size),
            "tags": tags,
            "difficulty_max": args.difficulty_max,
            "split": str(args.split),
            "stats": stats,
        },
    )
    print(json.dumps({"ok": True, "out": str(out_dir), **stats}))


if __name__ == "__main__":
    main()
