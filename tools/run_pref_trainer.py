from __future__ import annotations
import json
from pathlib import Path
import os
from typing import Dict, Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

from modules.paths import data_path
from modules.train import dpo_step, kto_step
from modules.lora import _inject_lora, _patch_forwards, _set_lora_enabled


def _env_str(name: str, default: str) -> str:
    v = os.environ.get(name)
    return str(v) if v is not None and str(v).strip() != "" else str(default)


def _env_float(name: str, default: float) -> float:
    try:
        v = os.environ.get(name)
        return float(v) if v is not None and str(v).strip() != "" else float(default)
    except Exception:
        return float(default)


def main() -> None:
    model_name = _env_str("PREF_MODEL", _env_str("SELFPLAY_MODEL", "meta-llama/Llama-3.1-8B-Instruct"))
    lr = _env_float("PREF_LR", 1e-4)
    algo = _env_str("PREF_ALGO", "dpo").lower()  # dpo | kto
    beta = _env_float("PREF_DPO_BETA", 0.1)
    tau = _env_float("PREF_KTO_TAU", 1.0)
    max_pairs = int(os.environ.get("PREF_MAX_PAIRS", "0") or 0)
    pairs_path = Path(os.environ.get("PREF_PAIRS_PATH", str(data_path("selfplay", "pref_pairs.jsonl"))))

    from modules.hf_client import HFClient  # type: ignore
    client = HFClient.get_cached(model_name)
    tok = client.tokenizer
    model = client.model
    # Prefer BF16/FP16 when possible for speed
    if torch.cuda.is_available():
        try:
            model = model.to(torch.bfloat16)
        except Exception:
            try:
                model = model.to(torch.float16)
            except Exception:
                pass

    # Ensure LoRA is present and trainable (mirror arena behavior)
    try:
        def _has_lora(m: torch.nn.Module) -> bool:
            try:
                for _n, _mm in m.named_modules():
                    if isinstance(_mm, torch.nn.Linear) and hasattr(_mm, "A") and hasattr(_mm, "B"):
                        return True
            except Exception:
                pass
            # PEFT-style naming
            try:
                for n, _p in m.named_parameters():
                    if ("lora_" in n) or ("loramodule" in n.lower()):
                        return True
            except Exception:
                pass
            return False
        if not _has_lora(model):
            try:
                r = int(os.environ.get("SELFPLAY_ADAPTER_R", "8") or 8)
            except Exception:
                r = 8
            try:
                alpha = int(os.environ.get("SELFPLAY_ADAPTER_ALPHA", "16") or 16)
            except Exception:
                alpha = 16
            _inject_lora(model, r=r, alpha=alpha)
            _patch_forwards(model)
        # Enable only LoRA params for training
        try:
            for n, p in model.named_parameters():
                is_custom = (".A" in n) or (".B" in n)
                is_peft = ("lora_" in n) or ("loramodule" in n.lower())
                if is_custom or is_peft:
                    p.requires_grad_(True)
                else:
                    p.requires_grad_(False)
            _set_lora_enabled(model, True)
        except Exception:
            pass
    except Exception:
        pass

    seen = 0
    with pairs_path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            prompt = str(obj.get("prompt_head", ""))
            good = str(obj.get("good", ""))
            bad = str(obj.get("bad", ""))
            if not (prompt and good and bad and good != bad):
                continue
            if algo == "kto":
                _ = kto_step(tok, model, prompt, good, bad, lr=lr, tau=tau)
            else:
                _ = dpo_step(tok, model, prompt, good, bad, lr=lr, beta=beta)
            seen += 1
            if max_pairs > 0 and seen >= max_pairs:
                break
    # Optionally save adapters if using LoRA / PEFT
    out = os.environ.get("PREF_SAVE_ADAPTERS", "")
    if out:
        try:
            from modules.model_io import save_adapters
            save_adapters(model, out)
        except Exception:
            pass


if __name__ == "__main__":
    main()


