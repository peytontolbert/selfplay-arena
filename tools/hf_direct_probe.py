import os
import sys
import json
from pathlib import Path

# Ensure project root on sys.path
try:
    ROOT = Path(__file__).resolve().parents[4]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
except Exception:
    pass

from modules.llm.hf_client import HFClient  # type: ignore
from modules.tasks import sample_task, render_prompt
from modules.generation import sample
from modules.sandbox import run_subset_tests


def main() -> None:
    model_name = os.environ.get("HF_PROBE_MODEL", os.environ.get("SELFPLAY_MODEL", "meta-llama/Llama-3.1-8B-Instruct"))
    n = int(os.environ.get("HF_PROBE_N", "8") or 8)
    trials = int(os.environ.get("HF_PROBE_TRIALS", "5") or 5)
    temp = float(os.environ.get("HF_PROBE_TEMPERATURE", os.environ.get("SAMPLING_TEMPERATURE", "0.3") or 0.3))
    top_p = float(os.environ.get("HF_PROBE_TOP_P", os.environ.get("SAMPLING_TOP_P", "0.95") or 0.95))
    max_new = int(os.environ.get("HF_PROBE_MAX_NEW", os.environ.get("SELFPLAY_MAX_TOKENS", "256") or 256))

    # Set decoding for generation.sample
    os.environ["SAMPLING_TEMPERATURE"] = str(temp)
    os.environ["SAMPLING_TOP_P"] = str(top_p)

    client = HFClient.get_cached(model_name)
    tok, model = client.tokenizer, client.model
    # Ensure pad/eos interop
    try:
        if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
            tok.pad_token_id = tok.eos_token_id  # type: ignore[attr-defined]
    except Exception:
        pass

    out_path = ROOT / "scripts" / "data" / "traces" / "hf_direct_probe.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def write(obj):
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    stats = {"candidates": 0, "valid_def": 0, "syntax_ok": 0, "subset_ok": 0}
    for _ in range(trials):
        spec = sample_task(0)
        prompt = render_prompt(spec)
        codes = sample(tok, model, prompt, n=n, max_new_tokens=max_new)
        for code in codes:
            stats["candidates"] += 1
            has_def = bool(code and ("def solve(" in code))
            if has_def:
                stats["valid_def"] += 1
            pr, rep = run_subset_tests(code, spec, k=int(os.environ.get("HF_PROBE_PRECHECK_K", "3") or 3))
            if pr > 0.0:
                stats["subset_ok"] += 1
            # syntax ok if subset runner didn't throw parse error; approximate via absence of 'invalid syntax'
            first_fail = str(rep.get("first_failure", ""))
            if "invalid syntax" not in first_fail and "expected an indented block" not in first_fail:
                stats["syntax_ok"] += 1
            write({
                "task": spec.get("name"),
                "code_head": (code or "")[:800],
                "valid_def": has_def,
                "subset_pr": pr,
                "first_failure": rep.get("first_failure"),
            })

    summary = {
        **stats,
        "valid_def_rate": stats["valid_def"] / max(1, stats["candidates"]),
        "syntax_ok_rate": stats["syntax_ok"] / max(1, stats["candidates"]),
        "subset_ok_rate": stats["subset_ok"] / max(1, stats["candidates"]),
        "model": model_name,
        "n": n,
        "trials": trials,
        "temperature": temp,
        "top_p": top_p,
    }
    write({"summary": summary})
    print(json.dumps(summary, ensure_ascii=False))
    print(str(out_path))


if __name__ == "__main__":
    main()


