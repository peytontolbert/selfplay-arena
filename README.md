## Self‑Play Arena — Overview & Usage

This directory hosts the self‑play arena that drives continual improvement. It implements the end‑to‑end loop: sample tasks → generate candidates → sandboxed verification → risk/critique → reward → select → train adapters → update curriculum and memory.

### Why self‑play

- **Core training loop**: self‑play is the primary engine for progress; benchmarks seed/evaluate.
- **Governed data engine**: attempts become trustworthy supervision via verifier‑robust oracles and preference signals.

See the project root `README.md` for the self‑play‑first architecture and KPIs.

### Requirements

- Python 3.10+
- Linux or macOS (Linux recommended)
- NVIDIA GPU with recent CUDA (recommended). CPU works but will be slower.
- Python packages: PyTorch, Hugging Face `transformers` (plus optional extras below).

### Setup

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install PyTorch per your platform/CUDA: see pytorch.org/get-started
# Example (CPU):
# pip install torch --index-url https://download.pytorch.org/whl/cpu

# Core dependencies
pip install -U transformers peft

# Optional extras
# pip install outlines          # grammar-constrained decoding support
# (flash-attn installation is system-specific; skip unless you need it)
```

### Quickstart

```bash
# Run the arena with defaults (LLM name, samples, steps via env)
python -m main --episodes 10

# Help
python main.py --help

# Example: increase samples and enable evolution mode
SELFPLAY_N_SAMPLES=6 SELFPLAY_EVOLUTION_MODE=1 \
python -m main --episodes 20
```

### Configuration (env vars)

All knobs are configurable via environment variables (defaults shown):

- **Model & decoding**
  - `SELFPLAY_MODEL`: meta-llama/Llama-3.1-8B-Instruct
  - `SELFPLAY_MAX_TOKENS`: 512
  - `SELFPLAY_N_SAMPLES`: 4
  - `SELFPLAY_BEAM_VERIFY`: 0
  - `SELFPLAY_NUM_BEAMS`: 4
  - `SELFPLAY_DRAFT_MODEL`: meta-llama/Llama-3.1-8B-Instruct
  - `SAMPLING_TEMPERATURE`: 0.3
  - `SAMPLING_TOP_P`: 0.95
  - `SELFPLAY_PRECHECK_K`: 8
  - `SELFPLAY_TEST_TIMEOUT_SEC`: 5.0
- **Training & adapters**
  - `SELFPLAY_LR`: 1e-4
  - `SELFPLAY_TRAIN_STEPS`: 10
  - `SELFPLAY_NEG_STEPS`: 3
  - `SELFPLAY_ADAPTER_R`: 8
  - `SELFPLAY_ADAPTER_ALPHA`: 16
  - `SELFPLAY_CKPT_EVERY`: 200
  - `SELFPLAY_CKPT_PATH`: models/selfplay/adapters.pt
  - `SELFPLAY_ADAPTER_DIR`: "" (directory override)
  - `SELFPLAY_FORCE_LORA`: 1
  - `SELFPLAY_AUTO_LORA_IF_FROZEN`: 1
- **Modes**
  - `SELFPLAY_EVOLUTION_MODE`: 0
  - `SELFPLAY_EVO_NUM_AGENTS`: 5
  - `SELFPLAY_EVO_NUM_GENERATIONS`: 10
  - `SELFPLAY_EVO_TOP_K`: 2
  - `SELFPLAY_EVO_MAX_PROMPT_LEN`: 80
  - `SELFPLAY_EVO_MAX_NEW_TOKENS`: 100
  - `SELFPLAY_EVO_TRAIN_SURVIVORS`: 1
  - `SELFPLAY_EVO_TRAIN_STEPS`: 3
  - `SELFPLAY_DIRECT_MODEL`: 1 (load model via HF directly)
- **Dev‑repo path (optional)**
  - `SELFPLAY_DEV_REPO`: "" (local repo path to repair)
  - `SELFPLAY_DEV_ARGS`: "" (runner args)
- **Curriculum & approvals**
  - `SELFPLAY_REQUIRE_CURRICULUM_APPROVAL`: 0
  - `SELFPLAY_APPROVAL_TIMEOUT`: 60
- **Imports & prompts**
  - `SELFPLAY_REQUIRE_IMPORT_APPROVAL`: 0
  - `SELFPLAY_LOG_PROMPTS`: 1
  - `SELFPLAY_LOG_CONSOLE`: 1
- **Meta‑optimization**
  - `SELFPLAY_APPLY_META`: 1
  - `SELFPLAY_ENABLE_METAOPT`: 1
- **Logging & data**
  - `SELFPLAY_MEM_PATH`: defaults to `data/progress.jsonl` (via `modules/paths.py`)
  - Preference/DPO/KTO:
    - `SELFPLAY_PREF_ALGO`: dpo | kto
    - `SELFPLAY_DPO_BETA`: 0.1
    - `SELFPLAY_PREF_TOPK`: 1 (top candidates to pair)
    - `SELFPLAY_PREF_BOTTOMK`: 1 (bottom candidates to pair)
    - `SELFPLAY_PREF_TRAIN_PAIRS`: 1 (max pairs to train per step)
  - PPO-lite:
    - `SELFPLAY_PPO_REF`: 1 (enable ref anchor)
    - `SELFPLAY_PPO_KL_COEF`: 0.01 (KL to ref)

Data root can be overridden globally via the environment expected by `modules/paths.py` (e.g., project‑wide data root). If unset, it defaults under the repo `data/` tree.

### Key modules (map)

- `modules/episode.py`: orchestrates the full episode loop (sampling → generation → sandbox → verifier → reward → train).
- `modules/generation.py`: candidate sampling, logits processors, temperature/top‑p.
- `modules/sandbox.py`: hermetic execution, timeouts, policy gates, subprocess runner.
- `modules/healing.py`: multi‑pass repair on failures.
- `modules/train.py`: SFT and contrastive update steps for adapters.
- `modules/reward.py`: composite reward (tests pass gate, penalties/bonuses).
- `modules/curriculum.py`: EMA‑based level adjustment with dwell mechanics.
- `modules/devrepo.py`: dev‑repo repair loop and repo readiness checks.
- `modules/evolution.py`: prompt population evolution and survivors training.
- `modules/model_io.py`: load seeds/save adapters.
- `modules/paths.py`: data root resolution and helpers.
- `modules/wm.py`: world‑model path resolution (optional prior/rerank).
- `modules/tasks.py`: primitives and prompt rendering.
- `modules/verifier_stages.py`: staged verification hooks.

Utilities under `tools/`:

- `analyze_progress.py`: summarize `progress.jsonl` and Elo/win‑rate style stats.
- `dump_traces.py`: export traces for inspection/training.
- `hf_direct_probe.py`: probe models directly outside the arena loop.
- `run_pipeline_once.py`: single pipeline execution for debugging.
- `run_pref_trainer.py`: train preference models over diffs/pairs.
- `sweep_compliance.py`: run compliance checks across configurations.
- `start_new_run.py`: start a new arena run writing to the next `progress_*.jsonl` automatically.

### Tests

- `tests/test_prompt_pipeline.py`: smoke test for prompt and pipeline hygiene.

### Documentation index

- `MVP.md`: current pipeline map, prioritized fixes, governance must‑haves, KPIs, and ablations.
- `01.md`: fundamentals note (probabilities/logits/heads) referenced by verifier/planner heads.

These documents are authoritative for the arena’s design choices and tuning priorities; keep them updated alongside code edits.

### Repository structure (snapshot)

- Top-level
  - `main.py`
  - `README.md`, `MVP.md`, `01.md`
- `modules/`
  - Core: `episode.py`, `generation.py`, `sandbox.py`, `healing.py`, `train.py`, `reward.py`, `curriculum.py`, `devrepo.py`, `evolution.py`, `model_io.py`, `paths.py`, `wm.py`, `tasks.py`, `verifier_stages.py`
  - Adapters: `adapter_cache.py`, `adapter_router.py`, `lora.py`, `early_exit.py`
  - Verifier: `verifier/service.py`, `verifier/llm_verifier.py`
  - Memory: `memory/service.py`, `memory/skills.py`, `memory/episodic.py`, `code_memory.py`
  - HITL: `hitl/approval_queue.py`, `hitl/audit_log.py`
  - Meta‑optimization: `metaopt/gate_grouped.py`, `metaopt/metaopt_grouped.py`
  - Ops/Utils: `ops/tracing.py`, `utils/prompt_logger.py`, `utils/redact.py`, `text_utils.py`, `metrics.py`, `properties.py`, `hints.py`
  - Tasks & APIs: `tasks_bank.py`, `tasks_catalog.py`, `tasks_foundry.py`, `taskgen.py`, `foundry_llm.py`, `world_model_api.py`, `hf_client.py`, `healer_autosurgeon.py`, `__init__.py`
- `tools/`
  - `analyze_progress.py`, `artifact_cache.py`, `build_codenet_subset.py`, `code_index.py`, `cover_and_generate.py`, `dump_traces.py`, `embed_tasks.py`, `enrich_tasks_jsonl.py`, `filter_tasks_language.py`, `generate_primitives.py`, `hf_direct_probe.py`, `index_rank.py`, `run_pipeline_once.py`, `run_pref_trainer.py`, `sweep_compliance.py`, `start_new_run.py`, `derive_primitives.py`
- `tests/`
  - `test_prompt_pipeline.py`
- `datasets/`
  - Utilities: `split_jsonl.py`, `peek_jsonl.py`, `extract_primitives.py`, `download_aiec_140k.py`
  - Data: `AIEC-140K/README.md`
- `data/`
  - Runtime outputs and traces (see env variables in this README)

### GPU/CPU notes

- The client attempts to use GPU automatically when available. Override with `HF_DEVICE_MAP` (e.g., `cuda:0`, `auto`, `cpu`).
- Mixed precision is enabled when possible. Force with `HF_TORCH_DTYPE` = `bfloat16` or `float16`.
- If CUDA OOM occurs, loading falls back to CPU automatically.
- Optional: set `HF_FLASH_ATTN=1` to prefer FlashAttention‑2 when installed; otherwise SDPA is used.

### Logs, traces, and data

- Progress ledger: `progress.jsonl` under `data/` by default (see `SELFPLAY_MEM_PATH`).
- Traces and artifacts: emitted via modules to the same data root. Use `tools/dump_traces.py` to export.

### Start a new run quickly (auto-increment progress file)

```bash
# Basic: chooses next data/progress_*.jsonl and launches
python tools/start_new_run.py --episodes 50

# Override model and adapter dir, pass through extra args to arena main
python tools/start_new_run.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --adapter-dir models/selfplay \
  --episodes 100 -- --some-arena-flag

# Change data root
SELFPLAY_DATA_ROOT=/mnt/ssd/agi_data \
python tools/start_new_run.py
```

Behavior:
- Resolves data root like `modules/paths.py` (env `SELFPLAY_DATA_ROOT` > repo `data/`).
- Picks `data/progress.jsonl` if unused; otherwise `progress_{N+1}.jsonl`.
- Sets `SELFPLAY_MEM_PATH` and launches `python -m main`.
- Also sets run-scoped paths so artifacts don’t collide between runs:
  - `SELFPLAY_NEGATIVES_PATH` → `data/selfplay/negatives_<progress_stem>.jsonl`
  - `SELFPLAY_PREF_PAIRS_PATH` → `data/selfplay/pref_pairs_<progress_stem>.jsonl`
  - `SELFPLAY_TRACES_PATH` → `data/selfplay/traces_<progress_stem>.jsonl`
  - `SELFPLAY_META_CREDIT_PATH` → `data/selfplay/meta_credit_<progress_stem>.jsonl`

### Current run behavior for standalone main

- The launcher writes `data/selfplay/current_run.json` with the active run’s file paths.
- When you run `python -m main` directly, it will read that file and set env defaults for:
  `SELFPLAY_MEM_PATH`, `SELFPLAY_NEGATIVES_PATH`, `SELFPLAY_PREF_PAIRS_PATH`, `SELFPLAY_TRACES_PATH`, `SELFPLAY_META_CREDIT_PATH` if they’re not already set.
- This ensures main.py always continues on the latest started run unless you override env manually.

### Analyze the current run

```bash
# Automatically analyzes the current run (env > current_run.json > fallback)
python tools/analyze_progress.py

# Or specify a path explicitly
python tools/analyze_progress.py --path data/progress_X.jsonl
```

### Run tests

```bash
pip install -U pytest
pytest -q
```

### Safety & policy gates (summary)

- Disallow dangerous modules and syscalls in sandbox; enforce timeouts and resource caps.
- Optional import approval queue and stdlib‑only defaults for primitives.


