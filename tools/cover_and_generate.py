#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict


def run_embed(catalog: str, include_foundry: bool, progress: str | None, out_weights: Path, backend: str) -> Dict[str, Any]:
    from tools.embed_tasks import collect_items, embed_texts, _cluster_kmeans, compute_coverage
    items = collect_items(catalog, include_foundry=include_foundry)
    texts = [it.text for it in items]
    vecs = embed_texts(texts, prefer=backend)
    labels = _cluster_kmeans(vecs)
    cov = compute_coverage(items, labels, vecs, progress_path=progress)
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    out_weights.write_text(json.dumps(cov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"items": len(items), "clusters": len(cov.get("clusters", [])), "weights_path": str(out_weights)}


def run_generate(out_dir: Path, per_task: int, seed: int, max_tests: int, shard_size: int, split: str, tags: str, difficulty_max: int | None, weights_path: str | None) -> Dict[str, Any]:
    from tools.generate_primitives import generate_rows, _write_sharded_jsonl, write_manifest
    tag_list = [s.strip() for s in str(tags or "").split(",") if s.strip()]
    rows = generate_rows(per_task=per_task, seed=seed, max_tests=max_tests, tags=tag_list, difficulty_max=difficulty_max, split=split, weights_path=weights_path)
    stats = _write_sharded_jsonl(rows, out_dir, shard_size)
    write_manifest(out_dir, {
        "kind": "primitive_tasks_generated",
        "seed": seed,
        "per_task": per_task,
        "max_tests": max_tests,
        "shard_size": shard_size,
        "tags": tag_list,
        "difficulty_max": difficulty_max,
        "split": split,
        "weights": weights_path,
        "stats": stats,
    })
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Embed+cluster tasks to get coverage weights, then generate weighted dataset.")
    # Embedding/weights
    default_catalog = str((Path(__file__).resolve().parents[1] / "data" / "tasks.jsonl").resolve())
    ap.add_argument("--catalog", default=default_catalog)
    ap.add_argument("--include_foundry", action="store_true", default=True)
    ap.add_argument("--progress", default=None)
    ap.add_argument("--backend", default="auto", choices=["auto", "sentence", "st", "tfidf", "bow"])
    ap.add_argument("--weights_out", required=True)
    # Generation
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_task", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--max_tests", type=int, default=32)
    ap.add_argument("--shard_size", type=int, default=10000)
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--tags", default="primitive")
    ap.add_argument("--difficulty_max", type=int, default=None)
    args = ap.parse_args()

    weights_out = Path(args.weights_out).resolve()
    out_dir = Path(args.out).resolve()

    emb_stats = run_embed(str(args.catalog), bool(args.include_foundry), (str(args.progress) if args.progress else None), weights_out, str(args.backend))
    gen_stats = run_generate(out_dir, int(args.per_task), int(args.seed), int(args.max_tests), int(args.shard_size), str(args.split), str(args.tags), (int(args.difficulty_max) if args.difficulty_max is not None else None), str(weights_out))
    print(json.dumps({"ok": True, **emb_stats, **gen_stats, "out": str(out_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()


