#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

def next_progress_path(data_root: Path) -> Path:
    sp_dir = data_root / "selfplay"
    sp_dir.mkdir(parents=True, exist_ok=True)
    # Supported patterns: progress.jsonl, progress_{n}.jsonl
    existing = list(sp_dir.glob("progress*.jsonl"))
    max_n = 0
    for p in existing:
        m = re.match(r"progress_(\d+)\.jsonl$", p.name)
        if m:
            try:
                n = int(m.group(1))
                if n > max_n:
                    max_n = n
            except Exception:
                pass
    if not (sp_dir / "progress.jsonl").exists() and max_n == 0:
        return sp_dir / "progress.jsonl"
    return sp_dir / f"progress_{max_n + 1}.jsonl"


def derive_run_artifacts(progress_path: Path) -> dict[str, Path]:
    # Use the chosen progress filename as the run id
    run_stem = progress_path.stem  # e.g., progress or progress_3
    base_dir = progress_path.parent
    return {
        "mem": progress_path,
        "negatives": base_dir / f"negatives_{run_stem}.jsonl",
        "pref_pairs": base_dir / f"pref_pairs_{run_stem}.jsonl",
        "traces": base_dir / f"traces_{run_stem}.jsonl",
        "meta_credit": base_dir / f"meta_credit_{run_stem}.jsonl",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Start a new self-play run with an incremented progress ledger.")
    ap.add_argument("--episodes", type=int, default=0, help="Optional episodes cap to pass to the arena (0=default loop)")
    ap.add_argument("--model", default=os.environ.get("SELFPLAY_MODEL", ""), help="Override SELFPLAY_MODEL")
    ap.add_argument("--adapter-dir", default=os.environ.get("SELFPLAY_ADAPTER_DIR", ""), help="Override SELFPLAY_ADAPTER_DIR")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, help="Additional args to pass to python -m main")
    args = ap.parse_args()

    # Resolve project root (tools/..), and set data dir from project root
    repo_root = Path(__file__).resolve().parents[1]
    data_root_env = os.environ.get("SELFPLAY_DATA_ROOT")
    data_root = Path(data_root_env).resolve() if data_root_env else (repo_root / "data")

    progress_path = next_progress_path(data_root)
    env = os.environ.copy()
    env["SELFPLAY_MEM_PATH"] = str(progress_path)
    # Compatibility for analysis tools
    env["SELFPLAY_PROGRESS"] = str(progress_path)
    # Run-scoped artifacts
    artifacts = derive_run_artifacts(progress_path)
    env["SELFPLAY_NEGATIVES_PATH"] = str(artifacts["negatives"])  # used in episode._negatives_path
    env["SELFPLAY_PREF_PAIRS_PATH"] = str(artifacts["pref_pairs"])  # used when logging pref pairs
    # Compatibility for pref trainer tool
    env["PREF_PAIRS_PATH"] = str(artifacts["pref_pairs"])  # tools/run_pref_trainer.py
    env["SELFPLAY_TRACES_PATH"] = str(artifacts["traces"])  # used when logging traces
    env["SELFPLAY_META_CREDIT_PATH"] = str(artifacts["meta_credit"])  # used when logging meta_credit

    # Ensure package is discoverable for `python -m main`
    try:
        env["PYTHONPATH"] = (str(repo_root) + (os.pathsep + env.get("PYTHONPATH", "") if env.get("PYTHONPATH") else ""))
    except Exception:
        pass

    if args.model:
        env["SELFPLAY_MODEL"] = str(args.model)
    if args.adapter_dir:
        env["SELFPLAY_ADAPTER_DIR"] = str(args.adapter_dir)

    cmd = [sys.executable, "-m", "main"]
    if args.episodes and args.episodes > 0:
        cmd += ["--episodes", str(int(args.episodes))]
    if args.extra:
        cmd += args.extra

    print(f"[start_new_run] Writing to {progress_path}")
    print(f"[start_new_run] Command: {' '.join(shlex.quote(c) for c in cmd)}")
    # Ensure directories exist
    Path(progress_path).parent.mkdir(parents=True, exist_ok=True)
    # Persist current run pointer for standalone main.py
    try:
        current = {
            "SELFPLAY_MEM_PATH": env["SELFPLAY_MEM_PATH"],
            "SELFPLAY_NEGATIVES_PATH": env["SELFPLAY_NEGATIVES_PATH"],
            "SELFPLAY_PREF_PAIRS_PATH": env["SELFPLAY_PREF_PAIRS_PATH"],
            "SELFPLAY_TRACES_PATH": env["SELFPLAY_TRACES_PATH"],
            "SELFPLAY_META_CREDIT_PATH": env["SELFPLAY_META_CREDIT_PATH"],
        }
        cur_path = (progress_path.parent / "current_run.json")
        cur_path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[start_new_run] Updated {cur_path}")
    except Exception as e:
        print(f"[start_new_run] warn: could not write current_run.json: {e}")
    # Launch arena from project root
    proc = subprocess.Popen(cmd, env=env, cwd=str(repo_root))
    proc.wait()
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()


