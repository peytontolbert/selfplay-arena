#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections as C
import json
import os
import re
from pathlib import Path
from typing import Dict, Any


def pct(a: int, b: int) -> float:
    return (float(a) / float(max(1, b))) * 100.0


def normalize_first_failure(text: str, max_len: int = 200) -> str:
    try:
        s = re.sub(r"\s+", " ", str(text)).strip()
        return s[:max_len]
    except Exception:
        return str(text)[:max_len]


def _slice_last_run(events: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
    """Return only events from the last run segment.

    Heuristic: find the last index where step==0; if none, find last monotonic reset (step < prev_step).
    """
    if not events:
        return events
    # Prefer last explicit step==0
    last_zero = None
    for i, ev in enumerate(events):
        try:
            if int(ev.get("step")) == 0:
                last_zero = i
        except Exception:
            continue
    if last_zero is not None:
        return events[last_zero:]
    # Fallback: scan for last reset where step decreases
    prev = None
    last_reset = None
    for i, ev in enumerate(events):
        try:
            s = int(ev.get("step"))
        except Exception:
            continue
        if prev is not None and s < prev:
            last_reset = i
        prev = s
    if last_reset is not None:
        return events[last_reset:]
    return events


def analyze(path: str, recent: int = 0, last_run: bool = False) -> str:
    # Collect relevant events, then optionally window to last-N before computing stats
    events: list[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            try:
                ev: Dict[str, Any] = json.loads(ln)
            except Exception:
                continue
            mode = ev.get("mode")
            if mode in ("arena", "arena_summary"):
                events.append(ev)

    if last_run:
        window = _slice_last_run(events)
    elif recent and recent > 0:
        window = events[-recent:]
    else:
        window = events

    per_level: Dict[int | None, Dict[str, int]] = C.defaultdict(lambda: {"pass": 0, "total": 0, "timeouts": 0, "rejects": 0})
    reject_reasons: C.Counter[str] = C.Counter()
    first_fail: C.Counter[str] = C.Counter()
    level_changes: list[tuple[int | None, int | None]] = []
    evaluated = 0
    last_level: int | None = None

    for ev in window:
        mode = ev.get("mode")
        if mode == "arena":
            lvl = ev.get("level")
            rep = ev.get("rep")
            if isinstance(rep, dict):
                evaluated += 1
                per_level[lvl]["pass"] += int(rep.get("passed", 0) or 0)
                per_level[lvl]["total"] += int(rep.get("total", 0) or 0)
                per_level[lvl]["timeouts"] += int(rep.get("timeouts", 0) or 0)
                ff = rep.get("first_failure")
                if ff:
                    first_fail[normalize_first_failure(ff)] += 1
            elif ev.get("status") == "reject":
                per_level[lvl]["rejects"] += 1
                pr = ev.get("policy_reason") or ev.get("reason") or "reject"
                reject_reasons[str(pr)] += 1
        elif mode == "arena_summary":
            lvl = ev.get("level")
            if last_level is None:
                last_level = lvl
            elif lvl != last_level:
                level_changes.append((last_level, lvl))
                last_level = lvl

    lines: list[str] = []
    # Overall
    total_pass = sum(d["pass"] for d in per_level.values())
    total_total = sum(d["total"] for d in per_level.values())
    total_timeouts = sum(d["timeouts"] for d in per_level.values())
    total_rejects = sum(d["rejects"] for d in per_level.values())
    hdr = f"overall: pass_rate={pct(total_pass, total_total):.1f}%  evaluated={evaluated}  rejects={total_rejects}  timeouts={total_timeouts}"
    if recent and recent > 0:
        hdr += f"  window_last_events={len(window)}"
    lines.append(hdr)
    # Per-level
    for lvl in sorted(per_level, key=lambda x: (-1 if x is None else int(x))):
        d = per_level[lvl]
        lines.append(
            f"level {lvl}: pass_rate={pct(d['pass'], d['total']):.1f}%  pass={d['pass']}/{d['total']}  rejects={d['rejects']}  timeouts={d['timeouts']}"
        )
    # Rejects
    if reject_reasons:
        lines.append("reject_reasons:")
        for k, v in reject_reasons.most_common(10):
            lines.append(f"  {k}: {v}")
    # First failures
    if first_fail:
        lines.append("first_failure_top:")
        for k, v in first_fail.most_common(10):
            lines.append(f"  {v}x: {k}")
    # Level transitions
    if level_changes:
        lines.append("level_transitions:")
        for a, b in level_changes:
            lines.append(f"  {a} -> {b}")
    return "\n".join(lines)


def analyze_trend(path: str, steps_window: int = 20, last_run: bool = False) -> str:
    # Aggregate by step using arena_summary where available; fall back to arena counts
    by_step: Dict[int, Dict[str, float]] = {}
    # Keep a backup aggregation if summaries are missing
    arena_counts: Dict[int, Dict[str, int]] = {}
    train_loss_sum: Dict[int, float] = {}
    train_loss_cnt: Dict[int, int] = {}
    raw_events: list[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            try:
                ev: Dict[str, Any] = json.loads(ln)
            except Exception:
                continue
            raw_events.append(ev)
    # Optionally slice to last run first
    if last_run:
        events = _slice_last_run(raw_events)
    else:
        events = raw_events
    for ev in events:
            step = ev.get("step")
            if not isinstance(step, int):
                continue
            mode = ev.get("mode")
            if mode == "arena_summary":
                counts = ev.get("counts") or {}
                p = int((counts.get("pass") or 0) or 0)
                fl = int((counts.get("fail") or 0) or 0)
                evd = int((counts.get("evaluated") or (p + fl)) or (p + fl))
                to = int((counts.get("timeouts") or 0) or 0)
                by_step.setdefault(step, {"pass": 0.0, "fail": 0.0, "evaluated": 0.0, "timeouts": 0.0})
                by_step[step]["pass"] += float(p)
                by_step[step]["fail"] += float(fl)
                by_step[step]["evaluated"] += float(evd)
                by_step[step]["timeouts"] += float(to)
            elif mode == "arena":
                # For fallback counts when no summary exists
                rep = ev.get("rep") or {}
                p = int((rep.get("passed") or 0) or 0)
                t = int((rep.get("total") or 0) or 0)
                to = int((rep.get("timeouts") or 0) or 0)
                if p or t:
                    arena_counts.setdefault(step, {"pass": 0, "total": 0, "timeouts": 0})
                    arena_counts[step]["pass"] += int(p)
                    arena_counts[step]["total"] += int(t)
                    arena_counts[step]["timeouts"] += int(to)
                tl = ev.get("train_loss")
                try:
                    if tl is not None:
                        v = float(tl)
                        if math.isfinite(v):
                            train_loss_sum[step] = train_loss_sum.get(step, 0.0) + v
                            train_loss_cnt[step] = train_loss_cnt.get(step, 0) + 1
                except Exception:
                    pass

    # Fill gaps from arena_counts if summary missing
    for s, cnts in arena_counts.items():
        if s not in by_step:
            total = int(cnts.get("total", 0))
            p = int(cnts.get("pass", 0))
            f = max(0, total - p)
            to = int(cnts.get("timeouts", 0))
            by_step[s] = {"pass": float(p), "fail": float(f), "evaluated": float(total), "timeouts": float(to)}

    if not by_step:
        return "trend: no per-step data found"

    steps_sorted = sorted(by_step.keys())
    if steps_window and steps_window > 0:
        steps_sorted = steps_sorted[-steps_window:]

    lines: list[str] = []
    lines.append(f"trend_by_step: last_steps={len(steps_sorted)}")
    pr_list: list[float] = []
    tl_list: list[float] = []
    for s in steps_sorted:
        d = by_step[s]
        p = int(d["pass"])  # type: ignore[arg-type]
        tot = int(max(1, d["evaluated"]))  # type: ignore[arg-type]
        pr = pct(p, tot)
        pr_list.append(pr)
        # Average train loss if present
        tl_avg = None
        if train_loss_cnt.get(s, 0) > 0:
            tl_avg = train_loss_sum[s] / float(train_loss_cnt[s])
            tl_list.append(float(tl_avg))
        # Emit per-step line
        if tl_avg is not None:
            lines.append(f"  step {s}: pass_rate={pr:.1f}%  evaluated={tot}  train_loss={tl_avg:.4f}")
        else:
            lines.append(f"  step {s}: pass_rate={pr:.1f}%  evaluated={tot}")

    # Simple deltas
    if len(pr_list) >= 2:
        delta = pr_list[-1] - pr_list[0]
        lines.append(f"delta_pass_rate(first->last): {delta:+.1f} pp")
    if len(pr_list) >= 8:
        mid = len(pr_list) // 2
        prev = sum(pr_list[:mid]) / float(mid)
        curr = sum(pr_list[mid:]) / float(len(pr_list) - mid)
        lines.append(f"delta_pass_rate(prev_half->recent_half): {curr - prev:+.1f} pp")
    if len(tl_list) >= 2:
        tl_delta = tl_list[-1] - tl_list[0]
        lines.append(f"delta_train_loss(first->last): {tl_delta:+.4f}")
    return "\n".join(lines)


def _default_progress_path() -> str:
    # 1) Explicit env override
    v = os.environ.get("SELFPLAY_PROGRESS")
    if v and str(v).strip():
        return str(v)
    # 2) Current run env (if running in the same shell)
    v2 = os.environ.get("SELFPLAY_MEM_PATH")
    if v2 and str(v2).strip():
        return str(v2)
    # 3) current_run.json pointer (launcher writes this)
    try:
        # Prefer SELFPLAY_DATA_ROOT if set; otherwise anchor to project root
        repo_root = Path(__file__).resolve().parents[1]
        data_root = Path(os.environ.get("SELFPLAY_DATA_ROOT", str(repo_root / "data"))).resolve()
        cur = data_root / "current_run.json"
        if cur.exists():
            obj = json.loads(cur.read_text(encoding="utf-8"))
            mp = obj.get("SELFPLAY_MEM_PATH")
            if mp and str(mp).strip():
                return str(mp)
    except Exception:
        pass
    # 4) Hardcoded fallback
    repo_root = Path(__file__).resolve().parents[1]
    return str((repo_root / "data" / "progress.jsonl").resolve())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=_default_progress_path())
    ap.add_argument("--recent", type=int, default=0, help="Compute stats over last N events (0=all)")
    ap.add_argument("--trend", action="store_true", help="Show per-step improvement trends")
    ap.add_argument("--steps", type=int, default=20, help="Number of recent steps to include in trend")
    ap.add_argument("--last_run", action="store_true", default=True, help="Analyze only the last run segment (from last step==0 or last reset)")
    args = ap.parse_args()
    out = analyze(args.path, recent=int(args.recent), last_run=bool(args.last_run))
    if args.trend:
        out = out + "\n" + analyze_trend(args.path, steps_window=int(args.steps), last_run=bool(args.last_run))
    print(out)


if __name__ == "__main__":
    main()


