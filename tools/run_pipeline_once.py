import os
import json

from modules.model_io import load_seed
from modules.tasks import sample_task, render_prompt
from modules.generation import sample
from modules.sandbox import run_subset_tests, run_and_test
from modules.healing import heal_code


def _bool_env(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return bool(default)
    s = str(v).strip().lower()
    return s in ("1", "true", "yes", "y", "on")


def main() -> None:
    # Configs via env
    n_cands = int(os.environ.get("PIPE_N_SAMPLES", os.environ.get("SELFPLAY_N_SAMPLES", "3") or 3))
    max_new = int(os.environ.get("PIPE_MAX_NEW", os.environ.get("SELFPLAY_MAX_TOKENS", "256") or 256))
    pre_k = int(os.environ.get("PIPE_PRECHECK_K", os.environ.get("SELFPLAY_PRECHECK_K", "3") or 3))
    do_heal = _bool_env("PIPE_HEAL", True)

    # Load model and task
    cfg_seed = {
        "model_name": os.environ.get("SELFPLAY_MODEL", "meta-llama/Llama-3.1-8B-Instruct"),
        "direct_model": False,
        "adapter_dir": os.environ.get("SELFPLAY_ADAPTER_DIR", "") or "",
    }
    tok, model = load_seed(cfg_seed)
    spec = sample_task(0)
    prompt = render_prompt(spec)

    # Trace output file
    out_path = ROOT / "scripts" / "data" / "traces" / "pipeline.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def write(obj):
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    write({
        "stage": "prompt",
        "task": spec.get("name"),
        "signature": spec.get("signature"),
        "prompt_head": (prompt or "")[:1200],
        "n_samples": n_cands,
        "max_new_tokens": max_new,
    })

    cands = sample(tok, model, prompt, n=n_cands, max_new_tokens=max_new)
    write({"stage": "sample_done", "num_candidates": len(cands)})

    passes = 0
    for idx, code in enumerate(cands):
        rec = {
            "stage": "candidate_eval",
            "cand_idx": idx,
            "code_head": (code or "")[:1200],
        }
        try:
            pr_sub, rep_sub = run_subset_tests(code, spec, k=pre_k)
            rec["subset"] = {"pr": pr_sub, **rep_sub}
        except Exception as e:
            rec["subset_err"] = str(e)
        try:
            ok, rep = run_and_test(code, spec)
            rec["full"] = {"ok": ok, **rep}
            if ok:
                passes += 1
            elif do_heal:
                healed = heal_code(tok, model, prompt, code, rep, max_new_tokens=max_new)
                ok2, rep2 = run_and_test(healed, spec)
                rec["heal"] = {"ok": ok2, **rep2, "healed_head": (healed or "")[:1200]}
                if ok2:
                    passes += 1
        except Exception as e:
            rec["full_err"] = str(e)
        write(rec)

    write({"stage": "summary", "num_candidates": len(cands), "passes": passes})
    print(str(out_path))


if __name__ == "__main__":
    main()


