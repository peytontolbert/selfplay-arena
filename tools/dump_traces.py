import os

from modules.model_io import load_seed
from modules.tasks import sample_task, render_prompt
from modules.generation import sample, generate_text


def main() -> None:
    cfg = {
        "model_name": os.environ.get("SELFPLAY_MODEL", "meta-llama/Llama-3.1-8B-Instruct"),
        "direct_model": False,
    }
    tok, model = load_seed(cfg)
    spec = sample_task(0)
    prompt = render_prompt(spec)
    # run one sample and one generate_text to emit traces
    _ = sample(tok, model, prompt, n=1, max_new_tokens=int(os.environ.get("TRACE_MAX_NEW", "128") or 128))
    _ = generate_text(tok, model, prompt, max_new_tokens=int(os.environ.get("TRACE_MAX_NEW", "128") or 128))


if __name__ == "__main__":
    main()


