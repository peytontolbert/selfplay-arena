from .common_imports import *

def _loraify_linear(module: torch.nn.Module, r: int = 8, alpha: int = 16) -> None:
    if not isinstance(module, torch.nn.Linear):
        return
    # Idempotent: if already has LoRA params, skip
    try:
        if hasattr(module, "A") and hasattr(module, "B"):
            return
    except Exception:
        pass
    w = module.weight
    in_f, out_f = w.shape[1], w.shape[0]
    # Create and register LoRA params/buffers on the same device/dtype as base weight
    A = torch.nn.Parameter(torch.zeros(r, in_f, device=w.device, dtype=w.dtype))
    B = torch.nn.Parameter(torch.zeros(out_f, r, device=w.device, dtype=w.dtype))
    module.register_parameter("A", A)
    module.register_parameter("B", B)
    # Register scaling as a buffer to ensure device moves with the module
    module.register_buffer("lora_scaling", torch.tensor(float(alpha / r), dtype=w.dtype, device=w.device))
    module.weight.requires_grad_(False)
    # Mark that LoRA is enabled for this module so we can toggle if needed
    try:
        module._lora_enabled = True  # type: ignore[attr-defined]
    except Exception:
        pass
    # Ensure a pre-hook keeps buffers on the right device/dtype
    def _prehook(_mod, _inp):  # type: ignore
        try:
            if hasattr(_mod, "lora_scaling") and _mod.lora_scaling.device != _mod.weight.device:  # type: ignore[attr-defined]
                _mod.lora_scaling = _mod.lora_scaling.to(_mod.weight.device)  # type: ignore[attr-defined]
        except Exception:
            pass
    try:
        if not hasattr(module, "_lora_hook_added"):
            module.register_forward_pre_hook(_prehook)  # type: ignore[arg-type]
            module._lora_hook_added = True  # type: ignore[attr-defined]
    except Exception:
        pass
    # Single-module only
    return module

def _inject_lora(model: torch.nn.Module, r: int = 8, alpha: int = 16) -> torch.nn.Module:
    # Avoid injecting LoRA into obvious output heads to reduce risk with tied weights
    skip_name_substrings = ("lm_head", "embed_out", "output", "score")
    # Build a reference count map for parameters to detect shared/tied weights
    try:
        param_ref_counts: Dict[int, int] = Counter(int(id(p)) for p in model.parameters())  # type: ignore[assignment]
    except Exception:
        param_ref_counts = {}
    for name, m in model.named_modules():
        if not isinstance(m, torch.nn.Linear):
            continue
        if any(s in name for s in skip_name_substrings):
            continue
        try:
            # Skip modules whose weight is shared/tied
            if hasattr(m, "weight"):
                rc = int(param_ref_counts.get(int(id(m.weight)), 1))
                if rc > 1:
                    continue
        except Exception:
            pass
        _loraify_linear(m, r=r, alpha=alpha)
    return model

def _forward_with_lora_delta(module: torch.nn.Linear, orig_forward, *args, **kwargs):
    """Preserve original forward signature; add LoRA delta to base output.

    The input tensor is expected as the first positional argument for Linear.
    """
    y = orig_forward(*args, **kwargs)
    try:
        if getattr(module, "_lora_enabled", False) and hasattr(module, "A") and hasattr(module, "B"):
            # Extract input tensor from args
            x = args[0] if len(args) > 0 else None
            if isinstance(x, torch.Tensor):
                # Prefer buffer scaling when present
                _scale = getattr(module, "lora_scaling", None)
                scale = float(_scale.detach().item()) if torch.is_tensor(_scale) else float(getattr(module, "scaling", 1.0))
                delta = scale * torch.nn.functional.linear(
                    torch.nn.functional.linear(x, module.A), module.B
                )
                y = y + delta
    except Exception:
        # If anything goes wrong, fall back to base output
        return y
    return y

def _set_lora_enabled(model: torch.nn.Module, enabled: bool) -> None:
    for _name, _m in model.named_modules():
        try:
            if isinstance(_m, torch.nn.Linear) and hasattr(_m, "A"):
                _m._lora_enabled = bool(enabled)  # type: ignore[attr-defined]
        except Exception:
            pass

def _patch_forwards(model: torch.nn.Module) -> torch.nn.Module:
    # Skip patching obvious output heads
    skip_name_substrings = ("lm_head", "embed_out", "output", "score")
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and hasattr(m, "A"):
            if any(s in name for s in skip_name_substrings):
                continue
            try:
                if not hasattr(m, "_orig_fwd"):
                    m._orig_fwd = m.forward  # type: ignore[attr-defined]
                orig = m._orig_fwd  # type: ignore[attr-defined]
                def _wrapped_forward(*args, _m=m, _orig=orig, **kwargs):
                    return _forward_with_lora_delta(_m, _orig, *args, **kwargs)
                m.forward = _wrapped_forward  # type: ignore[assignment]
            except Exception:
                pass
    return model

