#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple


def _read_problem_list(problem_list_csv: Path) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    with problem_list_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        # Expect header: id,name,dataset,time_limit,memory_limit,rating,tags,complexity
        header = next(reader, None)
        for row in reader:
            if not row or len(row) < 6:
                continue
            pid = row[0].strip()
            out[pid] = {
                "id": pid,
                "name": row[1].strip() if len(row) > 1 else "",
                "dataset": row[2].strip() if len(row) > 2 else "",
                "time_limit": row[3].strip() if len(row) > 3 else "",
                "memory_limit": row[4].strip() if len(row) > 4 else "",
                "rating": row[5].strip() if len(row) > 5 else "",
            }
    return out


def _extract_samples_from_html(html_text: str) -> List[Tuple[str, str]]:
    """Extract pairs of (stdin, stdout) from problem HTML using label-following-pre heuristic.

    Strategy:
    - Find positions of labels like "Sample Input" / "Sample Output" (and common variants).
    - For each label, take the next <pre> block that appears after the label.
    - Pair inputs/outputs by order.
    - Fallback only if both lists are empty.
    """
    text = re.sub(r"\r\n?", "\n", html_text)
    # Pre blocks with positions
    pre_iter = list(re.finditer(r"<pre[^>]*>([\s\S]*?)</pre>", text, flags=re.IGNORECASE))
    pre_pos: List[Tuple[int, str]] = []
    for m in pre_iter:
        start = m.start()
        content = m.group(1)
        # Strip tags inside pre just in case
        content = re.sub(r"<[^>]+>", "", content)
        pre_pos.append((start, content.strip()))

    def _next_pre_after(pos: int) -> str | None:
        for s, payload in pre_pos:
            if s > pos:
                return payload
        return None

    # Label patterns (English + common Japanese terms)
    lab_in = [r"sample\s*input", r"input\s*example", r"入力例"]
    lab_out = [r"sample\s*output", r"output\s*example", r"出力例"]

    inputs: List[str] = []
    outputs: List[str] = []

    for pat in lab_in:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            p = _next_pre_after(m.end())
            if p and p not in inputs:
                inputs.append(p)
    for pat in lab_out:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            p = _next_pre_after(m.end())
            if p and p not in outputs:
                outputs.append(p)

    # Fallback only if nothing found
    if not inputs and not outputs and len(pre_pos) >= 2:
        inputs = [pre_pos[0][1]]
        outputs = [pre_pos[1][1]]

    pairs: List[Tuple[str, str]] = []
    for a, b in zip(inputs, outputs):
        pairs.append((a, b))
    return pairs


def _select_problems(
    problems: Dict[str, Dict[str, str]],
    rating_max: int | None,
    limit: int | None,
) -> List[str]:
    items: List[Tuple[str, int]] = []
    for pid, meta in problems.items():
        try:
            r = int(meta.get("rating", "") or 0)
        except Exception:
            r = 0
        if rating_max is not None and r > rating_max:
            continue
        items.append((pid, r))
    # Favor lower ratings first
    items.sort(key=lambda t: (t[1], t[0]))
    ids = [pid for pid, _ in items]
    return ids[:limit] if (limit is not None and limit > 0) else ids


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a primitive-ish CodeNet subset for selfplay stdio tasks.")
    ap.add_argument("--codenet-dir", required=True, help="Path to Project_CodeNet dataset root (extracted tar)")
    ap.add_argument("--out-dir", required=True, help="Output directory under selfplay data/datasets")
    ap.add_argument("--rating-max", type=int, default=0, help="Max rating to include (0 means easiest only; set None-like by -1)")
    ap.add_argument("--max-problems", type=int, default=200, help="Cap number of problems")
    ap.add_argument("--lang", default="python", choices=["python"], help="Language to target for stdio tasks")
    args = ap.parse_args()

    codenet = Path(args.codenet_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    problem_list_csv = codenet / "metadata" / "problem_list.csv"
    prob_desc_dir = codenet / "problem_descriptions"
    derived_io_dir = codenet / "derived" / "input_output" / "data"
    if not problem_list_csv.exists():
        raise SystemExit(f"missing: {problem_list_csv}")
    if not prob_desc_dir.exists():
        raise SystemExit(f"missing: {prob_desc_dir}")
    if not derived_io_dir.exists():
        raise SystemExit(f"missing: {derived_io_dir}")

    problems = _read_problem_list(problem_list_csv)
    rating_max = args.rating_max if args.rating_max >= 0 else None
    candidates = _select_problems(problems, rating_max=rating_max, limit=args.max_problems)

    tasks_path = out_dir / "tasks.jsonl"
    manifest_path = out_dir / "manifest.json"

    written = 0
    skipped = 0
    alpha_skipped = 0
    def _has_digits(s: str) -> bool:
        return bool(re.search(r"\d", s))
    with tasks_path.open("w", encoding="utf-8") as tf:
        for pid in candidates:
            pairs: List[Tuple[str, str]] = []
            # 1) Prefer official derived samples if present
            io_dir = derived_io_dir / pid
            in_path = io_dir / "input.txt"
            out_path = io_dir / "output.txt"
            if in_path.exists() and out_path.exists():
                try:
                    a = in_path.read_text(encoding="utf-8", errors="ignore").strip("\n")
                    b = out_path.read_text(encoding="utf-8", errors="ignore").strip("\n")
                    if a.strip() and b.strip():
                        pairs = [(a, b)]
                except Exception:
                    pairs = []
            # 2) Fallback to HTML scraping if nothing found
            if not pairs:
                html_path = prob_desc_dir / f"{pid}.html"
                if html_path.exists():
                    try:
                        html_text = html_path.read_text(encoding="utf-8", errors="ignore")
                        pairs = _extract_samples_from_html(html_text)
                    except Exception:
                        pairs = []
            if not pairs:
                skipped += 1
                continue
            # Keep samples where expected stdout contains digits (common for numeric tasks)
            # and both sides are non-empty after strip.
            filtered: List[Tuple[str, str]] = []
            for (a, b) in pairs:
                if _has_digits(b) and (a.strip() and b.strip()):
                    filtered.append((a, b))
            if not filtered:
                alpha_skipped += 1
                continue
            tests = [{"stdin": a, "stdout": b} for (a, b) in filtered]
            meta = problems.get(pid, {})
            rec = {
                "id": pid,
                "name": meta.get("name", pid),
                "tags": ["codenet", "stdio", args.lang],
                "difficulty": int(meta.get("rating", "0") or 0),
                "spec": {
                    "io_mode": "stdio",
                    "lang": args.lang,
                    "tests": tests,
                },
                "source": {
                    "dataset": meta.get("dataset", ""),
                    "time_limit_ms": int(meta.get("time_limit", "0") or 0),
                    "memory_limit_kb": int(meta.get("memory_limit", "0") or 0),
                },
            }
            tf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1

    manifest = {
        "name": "codenet_primitiveish_stdio",
        "total": written,
        "skipped": skipped,
        "alpha_skipped": alpha_skipped,
        "rating_max": rating_max,
        "lang": args.lang,
        "source": str(codenet),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps({"written": written, "skipped": skipped, "out": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()


