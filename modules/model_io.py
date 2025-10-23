from .common_imports import *
from .paths import get_models_root  # type: ignore
from .lora import _inject_lora, _patch_forwards

def _build_device_map_and_max_memory() -> Tuple[Any, Optional[Dict[Any, str]]]:
    """Build (device_map, max_memory) using env overrides, preferring larger GPUs.

    Env controls:
    - HF_DEVICE_MAP: explicit device_map string (e.g., "auto", "balanced_low_0")
    - HF_MAX_MEMORY_JSON: JSON dict like {"0":"23GiB","1":"23GiB","2":"6GiB","cpu":"64GiB"}
    - SELFPLAY_AVOID_GPU_IDS: comma-separated GPU ids to de-prioritize; they get "1GiB"
    - SELFPLAY_MAX_MEM_HEADROOM_GIB: integer GiB to leave free per preferred GPU (default 1)
    """
    # device_map
    dm_env = os.environ.get("HF_DEVICE_MAP", None)
    device_map: Any = (dm_env if (dm_env is not None and str(dm_env).strip() != "") else ("auto" if torch.cuda.is_available() else None))
    # max_memory
    mm_env = os.environ.get("HF_MAX_MEMORY_JSON", None)
    if mm_env:
        try:
            mm = json.loads(mm_env)
            # normalize keys to int where possible
            norm: Dict[Any, str] = {}
            for k, v in mm.items():
                try:
                    kk: Any = int(k)
                except Exception:
                    kk = k
                norm[kk] = str(v)
            return device_map, norm
        except Exception:
            pass
    # Build from GPU properties with avoid list
    max_memory: Dict[Any, str] = {}
    try:
        avoid_env = os.environ.get("SELFPLAY_AVOID_GPU_IDS", "")
        avoid = {int(x) for x in avoid_env.split(",") if x.strip().isdigit()}
    except Exception:
        avoid = set()
    try:
        headroom = int(os.environ.get("SELFPLAY_MAX_MEM_HEADROOM_GIB", "1") or 1)
    except Exception:
        headroom = 1
    if torch.cuda.is_available():
        try:
            n = torch.cuda.device_count()
            for i in range(n):
                props = torch.cuda.get_device_properties(i)
                total_gib = int(max(1, props.total_memory // (1024**3)))
                if i in avoid:
                    # Exclude avoided GPUs entirely from placement by not listing them
                    continue
                cap = max(1, total_gib - headroom)
                max_memory[i] = f"{cap}GiB"
            # allow CPU fallback if needed
            max_memory["cpu"] = os.environ.get("HF_MAX_MEMORY_CPU", "64GiB")
        except Exception:
            max_memory = {}
    return device_map, (max_memory if max_memory else None)

def load_seed(cfg: Dict[str, Any]) -> Tuple[Any, Any]:
    # Resolve best adapter/model defaults under project root
    root = Path(__file__).resolve().parents[1]
    # Prefer explicit adapter_dir in cfg; else try common best paths
    adapter_dir = str(cfg.get("adapter_dir", "") or "").strip()
    if not adapter_dir:
        try:
            # Try verifier_qlora and coder_qlora best/default dirs
            for rel in ("models/coder_qlora", "models/verifier_qlora", "models/coder_qlora.humaneval"):
                p = (root / rel)
                if p.exists():
                    adapter_dir = str(p)
                    break
        except Exception:
            adapter_dir = ""
    # Optional direct HF load if requested
    if bool(cfg.get("direct_model", False)):
        _cache_dir = None
        try:
            _cache_dir = str(get_models_root())
        except Exception:
            _cache_dir = None
        tok = AutoTokenizer.from_pretrained(cfg["model_name"], **({"cache_dir": _cache_dir} if _cache_dir else {}))  # type: ignore
        try:
            if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
                tok.pad_token_id = tok.eos_token_id  # type: ignore[attr-defined]
        except Exception:
            pass
        # Prefer GPU with sharded placement and BF16/FP16 when available
        device_map, max_memory = _build_device_map_and_max_memory()
        # dtype heuristic: BF16 if supported, else FP16 on CUDA
        torch_dtype = None
        if torch.cuda.is_available():
            try:
                if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                    torch_dtype = torch.bfloat16
                else:
                    torch_dtype = torch.float16
            except Exception:
                torch_dtype = torch.float16
        model = AutoModelForCausalLM.from_pretrained(  # type: ignore
            cfg["model_name"],
            device_map=device_map,
            max_memory=max_memory,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            **({"cache_dir": _cache_dir} if _cache_dir else {})
        )
        # If adapter present, attach via AdapterCache for consistency
        try:
            if adapter_dir:
                tok, model = AdapterCache.get(cfg["model_name"], adapter_dir)
        except Exception:
            pass
    else:
        client = HFClient.get_cached(cfg["model_name"])  # HF device/dtype defaults
        tok = client.tokenizer
        try:
            if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
                tok.pad_token_id = tok.eos_token_id  # type: ignore[attr-defined]
        except Exception:
            pass
        # Attach adapter if available
        if adapter_dir:
            try:
                tok, model = AdapterCache.get(cfg["model_name"], adapter_dir)
            except Exception:
                model = client.model
        else:
            model = client.model
    model.eval()
    # Optional gradient checkpointing to reduce activation memory
    try:
        if str(os.environ.get("SELFPLAY_GRAD_CKPT", "0")).strip() not in ("", "0", "false", "False"):
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
    except Exception:
        pass
    # Enable TF32 for speed on supported GPUs
    try:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True  # type: ignore[attr-defined]
            torch.backends.cudnn.allow_tf32 = True  # type: ignore[attr-defined]
    except Exception:
        pass
    # Ensure generation config has proper special token ids and disable unsupported SWA
    try:
        if getattr(model, "generation_config", None) is not None:
            if getattr(model.generation_config, "pad_token_id", None) is None and getattr(tok, "pad_token_id", None) is not None:
                model.generation_config.pad_token_id = tok.pad_token_id  # type: ignore[attr-defined]
            if getattr(model.generation_config, "eos_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
                model.generation_config.eos_token_id = tok.eos_token_id  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        # Some backends log warnings for sliding window attention with SDPA; disable if present
        if getattr(getattr(model, "config", object()), "sliding_window", None) is not None:
            model.config.sliding_window = None  # type: ignore[attr-defined]
    except Exception:
        pass
    # Skip custom LoRA injection if a PEFT adapter is attached unless explicitly forced
    should_inject = bool(cfg.get("force_lora_inject", False))
    is_peft_model = False
    try:
        from peft import PeftModel  # type: ignore
        if isinstance(model, PeftModel):
            is_peft_model = True
            # Only inject custom LoRA if explicitly forced
            should_inject = bool(cfg.get("force_lora_inject", False))
    except Exception:
        is_peft_model = False
    if should_inject:
        model = _inject_lora(model, r=int(cfg.get("adapter_r", 8)), alpha=int(cfg.get("adapter_alpha", 16)))
        model = _patch_forwards(model)
    # Configure trainable parameters:
    # - If we injected custom LoRA: train only A/B; freeze base
    # - If using PEFT adapter: respect PEFT's own trainable flags
    # - Otherwise: freeze all (inference-only)
    if should_inject:
        for n, p in model.named_parameters():
            if ".A" in n or ".B" in n:
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)
    elif is_peft_model:
        pass  # leave PEFT-configured trainable params as-is
    else:
        for _, p in model.named_parameters():
            p.requires_grad_(False)
    # Auto-inject LoRA if no trainable params (gated)
    try:
        has_trainable = any(p.requires_grad for _, p in model.named_parameters())
        if bool(cfg.get("auto_lora_if_frozen", False)) and (not has_trainable):
            model = _inject_lora(model, r=int(cfg.get("adapter_r", 8)), alpha=int(cfg.get("adapter_alpha", 16)))
            model = _patch_forwards(model)
            for n, p in model.named_parameters():
                if ".A" in n or ".B" in n:
                    p.requires_grad_(True)
                else:
                    p.requires_grad_(False)
    except Exception:
        pass
    return tok, model

def save_adapters(model: torch.nn.Module, path: str = "adapters.pt") -> None:
    # Ensure target directory exists for checkpoints
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    adap = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save(adap, path)
    # Sidecar JSON with telemetry
    try:
        sidecar = str(path) + ".json"
        trainable_params = int(sum(int(p.numel()) for p in model.parameters() if p.requires_grad))
        # Try to infer adapter rank from any LoRA A matrix
        adapter_r = None
        try:
            for _n, _m in model.named_modules():
                if isinstance(_m, torch.nn.Linear) and hasattr(_m, "A"):
                    adapter_r = int(getattr(_m, "A").shape[0])  # type: ignore[attr-defined]
                    break
        except Exception:
            adapter_r = None
        with open(sidecar, "w", encoding="utf-8") as f:
            json.dump({"trainable_params": trainable_params, "adapter_r": adapter_r}, f, ensure_ascii=False)
    except Exception:
        pass


def load_adapters(model: torch.nn.Module, path: str) -> int:
    """Load adapter weights saved by save_adapters into matching trainable params.

    Returns number of parameters loaded.
    """
    # Load adapters onto model device when possible; fallback to CPU
    try:
        dev = next(model.parameters()).device
    except Exception:
        dev = "cpu"
    try:
        state = torch.load(path, map_location=dev, weights_only=True)
    except Exception:
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            return 0
    if not isinstance(state, dict):
        return 0
    loaded = 0
    for n, p in model.named_parameters():
        try:
            if n in state:
                src = state[n]
                if isinstance(src, torch.Tensor) and tuple(src.shape) == tuple(p.shape):
                    with torch.no_grad():
                        p.data.copy_(src.to(p.device, dtype=p.dtype))
                    loaded += 1
        except Exception:
            continue
    return loaded

