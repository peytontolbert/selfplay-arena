from typing import List, Dict, Any, Tuple
import sys, io, re, json, math, statistics, itertools, functools, copy, random
import torch
from collections import Counter
from modules.hf_client import HFClient  # type: ignore
from modules.utils.prompt_logger import get_prompt_logger  # type: ignore
from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
from transformers.generation.logits_process import (  # type: ignore
    LogitsProcessor,
    LogitsProcessorList,
)
from modules.adapter_cache import AdapterCache  # type: ignore

import os
import subprocess
import shlex
from pathlib import Path
from modules.paths import get_data_root, data_path  # type: ignore
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from modules.lora import _loraify_linear, _inject_lora, _forward_with_lora_delta, _set_lora_enabled, _patch_forwards
from modules.model_io import load_seed, save_adapters
from modules.tasks import sample_task, render_prompt
from modules.generation import SanitizeLogits, sample, generate_text
from modules.healing import heal_code, _strip_triple_quoted, is_disallowed
from modules.sandbox import _safe_builtins, _worker_run_one, _worker_run_one_subproc, _values_equal, run_and_test
from modules.train import sft_step, contrastive_step, _autocast_cuda
from modules.evolution import mutate_prompt, heuristic_reward, evolve_population, evolution_loop
from modules.devrepo import _dev_episode, _ensure_local_repo, _is_local_repo_usable
from modules.wm import _resolve_best_wm_model_path
from modules.curriculum import Memory, Curriculum, _maybe_gate_curriculum
from modules.reward import _compute_reward
from modules.episode import episode_loop


if __name__ == "__main__":
    # Load current run env defaults if a pointer file exists and env not already set
    try:
        cur = (data_path("selfplay", "current_run.json")).resolve()
        if cur.exists():
            obj = json.loads(cur.read_text(encoding="utf-8"))
            for k in [
                "SELFPLAY_MEM_PATH",
                "SELFPLAY_NEGATIVES_PATH",
                "SELFPLAY_PREF_PAIRS_PATH",
                "SELFPLAY_TRACES_PATH",
                "SELFPLAY_META_CREDIT_PATH",
            ]:
                if k not in os.environ and isinstance(obj, dict) and obj.get(k):
                    os.environ[k] = str(obj.get(k))
    except Exception:
        pass
    # Allow environment overrides for key knobs so Make can scale without code edits
    def _env_int(name: str, default: int) -> int:
        try:
            v = os.environ.get(name)
            return int(v) if v is not None and str(v).strip() != "" else int(default)
        except Exception:
            return int(default)

    def _env_float(name: str, default: float) -> float:
        try:
            v = os.environ.get(name)
            return float(v) if v is not None and str(v).strip() != "" else float(default)
        except Exception:
            return float(default)

    def _env_str(name: str, default: str) -> str:
        v = os.environ.get(name)
        return str(v) if v is not None and str(v).strip() != "" else str(default)

    def _env_bool(name: str, default: bool) -> bool:
        v = os.environ.get(name)
        if v is None:
            return bool(default)
        s = str(v).strip().lower()
        return s in ("1", "true", "yes", "y", "on")

    cfg = {
        "model_name": _env_str("SELFPLAY_MODEL", "meta-llama/Llama-3.1-8B-Instruct"),
        "n_samples": _env_int("SELFPLAY_N_SAMPLES", 4),
        "max_tokens": _env_int("SELFPLAY_MAX_TOKENS", 512),
        "lr": _env_float("SELFPLAY_LR", 1e-4),
        "train_steps": _env_int("SELFPLAY_TRAIN_STEPS", 10),
        "neg_steps": _env_int("SELFPLAY_NEG_STEPS", 3),
        "ckpt_every": _env_int("SELFPLAY_CKPT_EVERY", 200),
        # Save/load adapters under repo models/ by default
        "ckpt_path": _env_str("SELFPLAY_CKPT_PATH", "models/selfplay/adapters.pt"),
        "adapter_r": _env_int("SELFPLAY_ADAPTER_R", 8),
        "adapter_alpha": _env_int("SELFPLAY_ADAPTER_ALPHA", 16),
        # Optional dev-loop mode: default to arena (no dev_repo unless provided via env)
        "dev_repo": (_env_str("SELFPLAY_DEV_REPO", "").strip() or None),
        "dev_args": _env_str("SELFPLAY_DEV_ARGS", ""),
        # Evolution mode and parameters
        "evolution_mode": _env_bool("SELFPLAY_EVOLUTION_MODE", False),
        "evo_num_agents": _env_int("SELFPLAY_EVO_NUM_AGENTS", 5),
        "evo_num_generations": _env_int("SELFPLAY_EVO_NUM_GENERATIONS", 10),
        "evo_top_k_survivors": _env_int("SELFPLAY_EVO_TOP_K", 2),
        "evo_max_prompt_len": _env_int("SELFPLAY_EVO_MAX_PROMPT_LEN", 80),
        "evo_max_new_tokens": _env_int("SELFPLAY_EVO_MAX_NEW_TOKENS", 100),
        "evo_train_survivors": _env_bool("SELFPLAY_EVO_TRAIN_SURVIVORS", True),
        "evo_train_steps": _env_int("SELFPLAY_EVO_TRAIN_STEPS", 3),
        # HITL curriculum approval
        "require_curriculum_approval": _env_bool("SELFPLAY_REQUIRE_CURRICULUM_APPROVAL", False),
        "approval_timeout": _env_int("SELFPLAY_APPROVAL_TIMEOUT", 60),
        # HITL import approval (default off for arena primitives/stdlib)
        "require_import_approval": _env_bool("SELFPLAY_REQUIRE_IMPORT_APPROVAL", False),
        # Logging/memory
        "mem_path": _env_str(
            "SELFPLAY_MEM_PATH",
            str(data_path("progress.jsonl")),
        ),
        "log_prompts": _env_bool("SELFPLAY_LOG_PROMPTS", True),
        # Advanced
        "apply_meta": _env_bool("SELFPLAY_APPLY_META", True),
        "enable_metaopt": _env_bool("SELFPLAY_ENABLE_METAOPT", True),
        "force_lora_inject": _env_bool("SELFPLAY_FORCE_LORA", True),
        # Default: enable auto LoRA injection if the model is frozen
        "auto_lora_if_frozen": _env_bool("SELFPLAY_AUTO_LORA_IF_FROZEN", True),
        "adapter_dir": _env_str("SELFPLAY_ADAPTER_DIR", ""),
        # Default: load direct HF model for local trainability
        "direct_model": _env_bool("SELFPLAY_DIRECT_MODEL", True),
        "log_console": _env_bool("SELFPLAY_LOG_CONSOLE", True),
        # Decode policy knobs
        "beam_verify": _env_bool("SELFPLAY_BEAM_VERIFY", False),
        "num_beams": _env_int("SELFPLAY_NUM_BEAMS", 4),
        # Speculative decoding draft model (used when SELFPLAY_SPECULATIVE=1)
        "draft_model": _env_str("SELFPLAY_DRAFT_MODEL", "meta-llama/Llama-3.1-8B-Instruct"),
        # Sampling & verification sensible defaults for self-play
        "sampling_temperature": float(os.environ.get("SAMPLING_TEMPERATURE", "0.3") or 0.3),
        "sampling_top_p": float(os.environ.get("SAMPLING_TOP_P", "0.95") or 0.95),
        "precheck_k": _env_int("SELFPLAY_PRECHECK_K", 8),
        "test_timeout_sec": _env_float("SELFPLAY_TEST_TIMEOUT_SEC", 5.0),
        # Preference and PPO-lite defaults
        "pref_algo": _env_str("SELFPLAY_PREF_ALGO", "dpo"),
        "dpo_beta": _env_float("SELFPLAY_DPO_BETA", 0.1),
        "ppo_ref": _env_bool("SELFPLAY_PPO_REF", True),
        "ppo_kl_coef": _env_float("SELFPLAY_PPO_KL_COEF", 0.01),
    }
    # Export the sampling/verification defaults back to env so modules pick them up
    os.environ.setdefault("SAMPLING_TEMPERATURE", str(cfg["sampling_temperature"]))
    os.environ.setdefault("SAMPLING_TOP_P", str(cfg["sampling_top_p"]))
    os.environ.setdefault("SELFPLAY_PRECHECK_K", str(cfg["precheck_k"]))
    os.environ.setdefault("SELFPLAY_TEST_TIMEOUT_SEC", str(cfg["test_timeout_sec"]))
    os.environ.setdefault("SELFPLAY_PREF_ALGO", str(cfg["pref_algo"]))
    os.environ.setdefault("SELFPLAY_DPO_BETA", str(cfg["dpo_beta"]))
    os.environ.setdefault("SELFPLAY_PPO_REF", "1" if cfg["ppo_ref"] else "0")
    os.environ.setdefault("SELFPLAY_PPO_KL_COEF", str(cfg["ppo_kl_coef"]))
    episode_loop(cfg)

