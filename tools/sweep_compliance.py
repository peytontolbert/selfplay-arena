import os
import sys
import json
import itertools
from pathlib import Path

# Ensure project root on sys.path
try:
    ROOT = Path(__file__).resolve().parents[4]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
except Exception:
    pass

from modules.model_io import load_seed
from modules.tasks import sample_task, render_prompt
from modules.generation import sample
from modules.sandbox import run_subset_tests


def main() -> None:
    # Sweep grids
    temps = [0.2, 0.3, 0.4]
    topps = [0.8, 0.9, 0.95]
    n_vals = [4, 8]
    pre_k = int(os.environ.get("SWEEP_PRECHECK_K", os.environ.get("SELFPLAY_PRECHECK_K", "3") or 3))
    trials = int(os.environ.get("SWEEP_TRIALS", "3") or 3)  # number of tasks per setting

    # Load seed
    cfg_seed = {
        "model_name": os.environ.get("SELFPLAY_MODEL", "meta-llama/Llama-3.1-8B-Instruct"),
        "direct_model": False,
    }
    tok, model = load_seed(cfg_seed)

    out_path = ROOT / "scripts" / "data" / "traces" / "sweep_compliance.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def write(obj):
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    best = None
    for temp, topp, n in itertools.product(temps, topps, n_vals):
        # set decoding env for generation.sample
        os.environ["SAMPLING_TEMPERATURE"] = str(temp)
        os.environ["SAMPLING_TOP_P"] = str(topp)
        stats = {"candidates": 0, "valid_def": 0, "subset_ok": 0}
        for _ in range(trials):
            spec = sample_task(0)
            prompt = render_prompt(spec)
            cands = sample(tok, model, prompt, n=n, max_new_tokens=int(os.environ.get("SELFPLAY_MAX_TOKENS", "256") or 256))
            for code in cands:
                stats["candidates"] += 1
                has_def = bool(code and ("def solve(" in code))
                if has_def:
                    stats["valid_def"] += 1
                    pr, rep = run_subset_tests(code, spec, k=pre_k)
                    if pr > 0.0:
                        stats["subset_ok"] += 1
        result = {"temp": temp, "top_p": topp, "n": n, **stats}
        result["valid_def_rate"] = stats["valid_def"] / max(1, stats["candidates"])
        result["subset_ok_rate"] = stats["subset_ok"] / max(1, stats["candidates"])
        write(result)
        if (best is None) or (result["subset_ok_rate"] > best["subset_ok_rate"]) or (
            result["subset_ok_rate"] == best["subset_ok_rate"] and result["valid_def_rate"] > best["valid_def_rate"]
        ):
            best = result

    print("Best:", json.dumps(best, ensure_ascii=False))
    print(str(out_path))


if __name__ == "__main__":
    main()


