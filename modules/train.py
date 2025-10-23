from .common_imports import *
from .lora import _inject_lora, _patch_forwards, _set_lora_enabled

def sft_step(tok, model, prompt: str, target: str, lr: float, steps: int, mem=None) -> float | None:
    # Reduce training-time memory: disable KV cache and enable gradient checkpointing
    try:
        if hasattr(model, "config"):
            try:
                setattr(model.config, "use_cache", False)
            except Exception:
                pass
        if hasattr(model, "generation_config") and getattr(model, "generation_config") is not None:
            try:
                setattr(model.generation_config, "use_cache", False)  # type: ignore[attr-defined]
            except Exception:
                pass
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable()
            except Exception:
                pass
        if hasattr(model, "enable_input_require_grads"):
            try:
                model.enable_input_require_grads()
            except Exception:
                pass
    except Exception:
        pass

    # If no parameters are trainable (e.g., no LoRA injected yet), inject and enable adapters
    try:
        if not any(p.requires_grad for _n, p in model.named_parameters()):
            try:
                r = int(os.environ.get("SELFPLAY_ADAPTER_R", "8") or 8)
            except Exception:
                r = 8
            try:
                alpha = int(os.environ.get("SELFPLAY_ADAPTER_ALPHA", "16") or 16)
            except Exception:
                alpha = 16
            try:
                _inject_lora(model, r=r, alpha=alpha)
                _patch_forwards(model)
            except Exception:
                pass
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
    # Ensure LoRA adapters exist, are enabled, and only A/B are trainable; refresh optimizer
    def _has_lora(m: torch.nn.Module) -> bool:
        try:
            for _n, _mm in m.named_modules():
                if isinstance(_mm, torch.nn.Linear) and hasattr(_mm, "A") and hasattr(_mm, "B"):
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
        try:
            _inject_lora(model, r=r, alpha=alpha)
            _patch_forwards(model)
        except Exception:
            pass
    try:
        # Enable only LoRA params (custom or PEFT) and freeze base
        enabled = 0
        for n, p in model.named_parameters():
            is_custom = (".A" in n) or (".B" in n)
            is_peft = ("lora_" in n) or ("loramodule" in n.lower())
            if is_custom or is_peft:
                p.requires_grad_(True)
                enabled += 1
            else:
                p.requires_grad_(False)
        _set_lora_enabled(model, True)
        # Fallback: if nothing enabled (e.g., PEFT naming mismatch), inject custom LoRA now
        if enabled == 0:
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
            for n, p in model.named_parameters():
                if (".A" in n) or (".B" in n):
                    p.requires_grad_(True)
                else:
                    p.requires_grad_(False)
            _set_lora_enabled(model, True)
    except Exception:
        pass
    # Optional MetaOpt integration: default enabled unless explicitly disabled
    _v_meta = os.environ.get("AGI_METAOPT")
    use_meta = True if _v_meta is None else (str(_v_meta).strip().lower() in ("1","true","yes","y","on"))
    meta_opt = None
    if use_meta:
        try:
            from modules.metaopt.metaopt_grouped import MixtureMetaOptGrouped  # type: ignore
            from modules.metaopt.gate_grouped import GateNetGrouped  # type: ignore
            trainable = [p for p in model.parameters() if p.requires_grad]
            device = next(model.parameters()).device.type
            # Cache and reuse meta optimizer to keep state
            meta_opt = getattr(model, "_sft_meta", None)
            if meta_opt is None:
                gate = GateNetGrouped(n_groups=1, hidden=128)
                meta_opt = MixtureMetaOptGrouped(model, param_groups=[{"params": trainable}], gate=gate, base_lr=lr, base_wd=0.01, device=device)
                setattr(model, "_sft_meta", meta_opt)
        except Exception:
            use_meta = False
            meta_opt = None
    # Fallback/default: AdamW (reuse optimizer across calls to preserve momentum)
    opt = None
    if not use_meta:
        opt = getattr(model, "_sft_opt", None)
        if opt is None:
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
            setattr(model, "_sft_opt", opt)
    # Gradient accumulation
    try:
        grad_accum = max(1, int(os.environ.get("SELFPLAY_GRAD_ACCUM", "1") or 1))
    except Exception:
        grad_accum = 1
    # Optional KL clamp vs frozen baseline
    ref_model = None
    try:
        if bool(os.environ.get("SELFPLAY_KL_CLAMP", "0") == "1"):
            ref_model = copy.deepcopy(model).eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
    except Exception:
        ref_model = None
    model.train()
    last_loss: float | None = None
    device = next(model.parameters()).device
    _dtype = next(model.parameters()).dtype
    # Pre-tokenize concatenated text once to avoid double tokenization
    text = prompt + "\n" + target
    # Truncate to cap activation size during training
    try:
        max_len = int(os.environ.get("SELFPLAY_TRAIN_MAX_LEN", "2048") or 2048)
    except Exception:
        max_len = 2048
    def _tokenize_with_cap(cap_len: int):
        e = tok(text, return_tensors="pt", truncation=True, max_length=int(cap_len))
        e_prompt = tok(prompt + "\n", return_tensors="pt", truncation=True, max_length=int(cap_len))
        return e, e_prompt
    enc, enc_prompt = _tokenize_with_cap(max_len)
    enc = {k: v.to(device) for k, v in enc.items()}
    labels = enc["input_ids"].clone()
    prompt_len = int(enc_prompt["input_ids"].shape[1])
    labels[:, :prompt_len] = -100
    # Mask EOS tokens from contributing to loss
    try:
        eos_id = getattr(tok, "eos_token_id", None)
        if eos_id is not None:
            labels[labels == int(eos_id)] = -100
    except Exception:
        pass
    # If no valid supervised tokens after shift, skip step to avoid constant loss
    try:
        valid_positions = int(((labels[:, 1:] != -100).sum()).item())
        if valid_positions == 0:
            return None
    except Exception:
        pass
    # Training loop with accumulation
    grad_norm_val: float | None = None
    kl_val: float | None = None
    for it in range(steps):
        if it % grad_accum == 0:
            if opt is not None:
                opt.zero_grad()
        if device.type == "cuda" and _dtype in (getattr(torch, "float16"), getattr(torch, "bfloat16")):
            with _autocast_cuda(_dtype):
                with torch.set_grad_enabled(True):
                    try:
                        out = model(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"), labels=labels)
                        loss = out.loss
                    except RuntimeError as e:
                        # Dynamic fallback on OOM: reduce max length and retry once per step
                        if "CUDA out of memory" in str(e):
                            try:
                                torch.cuda.empty_cache()
                            except Exception:
                                pass
                            try:
                                max_len = max(256, int(max_len * 3 // 4))
                                enc, enc_prompt = _tokenize_with_cap(max_len)
                                enc = {k: v.to(device) for k, v in enc.items()}
                                labels = enc["input_ids"].clone()
                                prompt_len = int(enc_prompt["input_ids"].shape[1])
                                labels[:, :prompt_len] = -100
                                try:
                                    eos_id = getattr(tok, "eos_token_id", None)
                                    if eos_id is not None:
                                        labels[labels == int(eos_id)] = -100
                                except Exception:
                                    pass
                                out = model(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"), labels=labels)
                                loss = out.loss
                            except Exception:
                                raise e
                        else:
                            raise
                    # Fallback: if loss is detached, recompute CE from logits
                    try:
                        if not getattr(loss, "requires_grad", True):
                            import torch.nn.functional as F  # type: ignore
                            out2 = model(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"))
                            logits = out2.logits  # [B, T, V]
                            shift_logits = logits[:, :-1, :].contiguous()
                            shift_labels = labels[:, 1:].contiguous()
                            mask = shift_labels != -100
                            if mask.any():
                                loss = F.cross_entropy(shift_logits[mask], shift_labels[mask], reduction="mean")
                            else:
                                loss = logits.new_tensor(0.0)
                    except Exception:
                        pass
                    # Optional KL clamp
                    if ref_model is not None:
                        with torch.inference_mode():
                            ref = ref_model(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"))
                        p = torch.log_softmax(out.logits.float(), dim=-1)
                        q = torch.log_softmax(ref.logits.float(), dim=-1)
                        kl = torch.sum(torch.exp(p) * (p - q), dim=-1).mean()
                        try:
                            kl_val = float(kl.detach().item())
                        except Exception:
                            kl_val = None
                        try:
                            kl_max = float(os.environ.get("SELFPLAY_KL_MAX", "1.0") or 1.0)
                        except Exception:
                            kl_max = 1.0
                        loss = loss + torch.clamp(kl, max=kl_max)
        else:
            with torch.set_grad_enabled(True):
                try:
                    out = model(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"), labels=labels)
                except RuntimeError as e:
                    if "CUDA out of memory" in str(e):
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            pass
                        try:
                            max_len = max(256, int(max_len * 3 // 4))
                            enc, enc_prompt = _tokenize_with_cap(max_len)
                            enc = {k: v.to(device) for k, v in enc.items()}
                            labels = enc["input_ids"].clone()
                            prompt_len = int(enc_prompt["input_ids"].shape[1])
                            labels[:, :prompt_len] = -100
                            try:
                                eos_id = getattr(tok, "eos_token_id", None)
                                if eos_id is not None:
                                    labels[labels == int(eos_id)] = -100
                            except Exception:
                                pass
                            out = model(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"), labels=labels)
                        except Exception:
                            raise e
                    else:
                        raise
                loss = out.loss
                try:
                    if not getattr(loss, "requires_grad", True):
                        import torch.nn.functional as F  # type: ignore
                        out2 = model(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"))
                        logits = out2.logits
                        shift_logits = logits[:, :-1, :].contiguous()
                        shift_labels = labels[:, 1:].contiguous()
                        mask = shift_labels != -100
                        if mask.any():
                            loss = F.cross_entropy(shift_logits[mask], shift_labels[mask], reduction="mean")
                        else:
                            loss = logits.new_tensor(0.0)
                except Exception:
                    pass
        # If loss is still detached (no trainable path), skip this micro-step safely
        try:
            if not getattr(loss, "requires_grad", True):
                continue
        except Exception:
            pass
        loss.backward()
        # Step on accumulation interval
        if (it % grad_accum) == (grad_accum - 1):
            if use_meta and meta_opt is not None:
                try:
                    meta_opt.step(float(loss.detach().item()))
                except Exception:
                    pass
                # zero grads for next accumulation window
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.detach_(); p.grad.zero_()
            else:
                try:
                    clip = float(os.environ.get("SELFPLAY_CLIP_NORM", "1.0") or 1.0)
                except Exception:
                    clip = 1.0
                try:
                    _gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)  # type: ignore
                    try:
                        grad_norm_val = float(getattr(_gn, "item", lambda: _gn)()) if _gn is not None else None  # type: ignore
                    except Exception:
                        grad_norm_val = None
                except Exception:
                    grad_norm_val = None
                if opt is not None:
                    opt.step()
        try:
            last_loss = float(loss.detach().item())
        except Exception:
            pass
    model.eval()
    # Log training metrics once per call
    try:
        if mem is not None:
            mem.log({"train_metrics": {"kind": "sft", "loss": (float(last_loss) if last_loss is not None else None), "grad_norm": grad_norm_val, "kl_to_ref": kl_val}})
    except Exception:
        pass
    return last_loss

def contrastive_step(tok, model, prompt: str, neg: str, lr: float, steps: int, margin: float = 0.1, mem=None) -> float | None:
    # Ensure LoRA adapters exist, are enabled, and only A/B are trainable; refresh optimizer
    def _has_lora(m: torch.nn.Module) -> bool:
        try:
            for _n, _mm in m.named_modules():
                if isinstance(_mm, torch.nn.Linear) and hasattr(_mm, "A") and hasattr(_mm, "B"):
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
        try:
            _inject_lora(model, r=r, alpha=alpha)
            _patch_forwards(model)
        except Exception:
            pass
    try:
        enabled = 0
        for n, p in model.named_parameters():
            is_custom = (".A" in n) or (".B" in n)
            is_peft = ("lora_" in n) or ("loramodule" in n.lower())
            if is_custom or is_peft:
                p.requires_grad_(True)
                enabled += 1
            else:
                p.requires_grad_(False)
        _set_lora_enabled(model, True)
        if enabled == 0:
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
            for n, p in model.named_parameters():
                if (".A" in n) or (".B" in n):
                    p.requires_grad_(True)
                else:
                    p.requires_grad_(False)
            _set_lora_enabled(model, True)
    except Exception:
        pass
    # Optional MetaOpt integration: default enabled unless explicitly disabled
    _v_meta = os.environ.get("AGI_METAOPT")
    use_meta = True if _v_meta is None else (str(_v_meta).strip().lower() in ("1","true","yes","y","on"))
    meta_opt = None
    if use_meta:
        try:
            from modules.metaopt.metaopt_grouped import MixtureMetaOptGrouped  # type: ignore
            from modules.metaopt.gate_grouped import GateNetGrouped  # type: ignore
            trainable = [p for p in model.parameters() if p.requires_grad]
            device = next(model.parameters()).device.type
            meta_opt = getattr(model, "_ctr_meta", None)
            if meta_opt is None:
                gate = GateNetGrouped(n_groups=1, hidden=128)
                meta_opt = MixtureMetaOptGrouped(model, param_groups=[{"params": trainable}], gate=gate, base_lr=lr, base_wd=0.01, device=device)
                setattr(model, "_ctr_meta", meta_opt)
        except Exception:
            use_meta = False
            meta_opt = None
    opt = None
    if not use_meta:
        opt = getattr(model, "_ctr_opt", None)
        if opt is None:
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
            setattr(model, "_ctr_opt", opt)
    try:
        grad_accum = max(1, int(os.environ.get("SELFPLAY_GRAD_ACCUM", "1") or 1))
    except Exception:
        grad_accum = 1
    model.train()
    last_loss: float | None = None
    device = next(model.parameters()).device
    _dtype = next(model.parameters()).dtype
    # Pre-tokenize once
    text = prompt + "\n" + neg
    enc = tok(text, return_tensors="pt")
    enc_prompt = tok(prompt + "\n", return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    labels = enc["input_ids"].clone()
    prompt_len = int(enc_prompt["input_ids"].shape[1])
    labels[:, :prompt_len] = -100
    # If no valid supervised tokens (e.g., empty neg), skip to avoid no-grad loss
    try:
        if int((labels != -100).sum().item()) == 0:
            return None
    except Exception:
        pass
    try:
        eos_id = getattr(tok, "eos_token_id", None)
        if eos_id is not None:
            labels[labels == int(eos_id)] = -100
    except Exception:
        pass
    # If no valid supervised positions after shift, skip to avoid constant, no-grad loss
    try:
        valid_positions = int(((labels[:, 1:] != -100).sum()).item())
        if valid_positions == 0:
            return None
    except Exception:
        pass
    grad_norm_val: float | None = None
    for it in range(steps):
        if it % grad_accum == 0:
            if opt is not None:
                opt.zero_grad()
        if device.type == "cuda" and _dtype in (getattr(torch, "float16"), getattr(torch, "bfloat16")):
            with _autocast_cuda(_dtype):
                with torch.set_grad_enabled(True):
                    out = model(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"), labels=labels)
                    # Encourage model to keep negative likelihood below margin by making loss zero once margin reached
                    base_loss = out.loss
                    try:
                        if not getattr(base_loss, "requires_grad", True):
                            import torch.nn.functional as F  # type: ignore
                            out2 = model(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"))
                            logits = out2.logits
                            shift_logits = logits[:, :-1, :].contiguous()
                            shift_labels = labels[:, 1:].contiguous()
                            mask = shift_labels != -100
                            if mask.any():
                                base_loss = F.cross_entropy(shift_logits[mask], shift_labels[mask], reduction="mean")
                            else:
                                base_loss = logits.new_tensor(0.0)
                    except Exception:
                        pass
                    loss = torch.relu(margin - base_loss)
        else:
            with torch.set_grad_enabled(True):
                out = model(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"), labels=labels)
                base_loss = out.loss
                try:
                    if not getattr(base_loss, "requires_grad", True):
                        import torch.nn.functional as F  # type: ignore
                        out2 = model(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"))
                        logits = out2.logits
                        shift_logits = logits[:, :-1, :].contiguous()
                        shift_labels = labels[:, 1:].contiguous()
                        mask = shift_labels != -100
                        if mask.any():
                            base_loss = F.cross_entropy(shift_logits[mask], shift_labels[mask], reduction="mean")
                        else:
                            base_loss = logits.new_tensor(0.0)
                except Exception:
                    pass
                loss = torch.relu(margin - base_loss)
        try:
            if not getattr(loss, "requires_grad", True):
                continue
        except Exception:
            pass
        loss.backward()
        if (it % grad_accum) == (grad_accum - 1):
            if use_meta and meta_opt is not None:
                try:
                    meta_opt.step(float(loss.detach().item()))
                except Exception:
                    pass
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.detach_(); p.grad.zero_()
            else:
                try:
                    clip = float(os.environ.get("SELFPLAY_CLIP_NORM", "1.0") or 1.0)
                except Exception:
                    clip = 1.0
                try:
                    _gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)  # type: ignore
                    try:
                        grad_norm_val = float(getattr(_gn, "item", lambda: _gn)()) if _gn is not None else None  # type: ignore
                    except Exception:
                        grad_norm_val = None
                except Exception:
                    grad_norm_val = None
                if opt is not None:
                    opt.step()
        try:
            last_loss = float(loss.detach().item())
        except Exception:
            pass
    model.eval()
    try:
        if mem is not None:
            mem.log({"train_metrics": {"kind": "contrastive", "loss": (float(last_loss) if last_loss is not None else None), "grad_norm": grad_norm_val}})
    except Exception:
        pass
    return last_loss

def _autocast_cuda(dtype: torch.dtype):
    """Return a CUDA autocast context, compatible with both torch.amp.autocast and torch.autocast."""
    try:
        return torch.amp.autocast("cuda", dtype=dtype)  # type: ignore[attr-defined]
    except AttributeError:
        return torch.autocast("cuda", dtype=dtype)  # type: ignore[attr-defined]


# ========================= New training utilities =========================

def _enable_lora_train_only(model: torch.nn.Module) -> None:
    try:
        enabled = 0
        for n, p in model.named_parameters():
            is_custom = (".A" in n) or (".B" in n)
            is_peft = ("lora_" in n) or ("loramodule" in n.lower())
            if is_custom or is_peft:
                p.requires_grad_(True)
                enabled += 1
            else:
                p.requires_grad_(False)
        _set_lora_enabled(model, True)
    except Exception:
        pass

def _token_logprobs(tok, model, prompt: str, completion: str, *, requires_grad: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    device = next(model.parameters()).device
    # Cap sequence length to avoid excessive activations
    try:
        max_len = int(os.environ.get("SELFPLAY_TRAIN_MAX_LEN", "2048") or 2048)
    except Exception:
        max_len = 2048
    full = (prompt or "") + (completion or "")
    enc = tok(full, return_tensors="pt", truncation=True, max_length=int(max_len))
    enc = {k: v.to(device) for k, v in enc.items()}
    # Compute with or without grad, but prefer autocast on CUDA
    _dtype = next(model.parameters()).dtype
    if requires_grad:
        if device.type == "cuda" and _dtype in (getattr(torch, "float16"), getattr(torch, "bfloat16")):
            with _autocast_cuda(_dtype):
                out = model(**enc)
        else:
            out = model(**enc)
        logits = out.logits  # (1, T, V)
    else:
        if device.type == "cuda" and _dtype in (getattr(torch, "float16"), getattr(torch, "bfloat16")):
            with torch.no_grad():
                with _autocast_cuda(_dtype):
                    out = model(**enc)
        else:
            with torch.no_grad():
                out = model(**enc)
        logits = out.logits  # (1, T, V)
    ids = enc["input_ids"][0]
    # Use same cap for prompt length computation to align indices
    prompt_len = len(tok(prompt, return_tensors="pt", truncation=True, max_length=int(max_len))["input_ids"][0])
    target_ids = ids[prompt_len:]
    logits_shifted = logits[:, prompt_len - 1 : -1, :]
    logprobs = logits_shifted.log_softmax(-1)[0]
    tgt = target_ids
    lp = logprobs.gather(-1, tgt.view(-1, 1)).squeeze(-1)
    return lp, tgt

def dpo_step(tok, model, prompt: str, good: str, bad: str, lr: float, beta: float = 0.1) -> float | None:
    """One DPO-style step on a single (prompt, good, bad) pair."""
    try:
        _enable_lora_train_only(model)
    except Exception:
        pass
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(lr))
    model.train()
    opt.zero_grad(set_to_none=True)
    lp_g, _ = _token_logprobs(tok, model, prompt, good, requires_grad=True)
    lp_b, _ = _token_logprobs(tok, model, prompt, bad, requires_grad=True)
    logp_g = lp_g.sum()
    logp_b = lp_b.sum()
    pref_margin = (logp_g - logp_b)
    loss = torch.nn.functional.softplus(-float(beta) * pref_margin)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.detach().item())

def kto_step(tok, model, prompt: str, good: str, bad: str, lr: float, tau: float = 1.0) -> float | None:
    """KTO-style pairwise margin loss: max(0, tau - (logp_good - logp_bad))."""
    try:
        _enable_lora_train_only(model)
    except Exception:
        pass
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(lr))
    model.train()
    opt.zero_grad(set_to_none=True)
    lp_g, _ = _token_logprobs(tok, model, prompt, good, requires_grad=True)
    lp_b, _ = _token_logprobs(tok, model, prompt, bad, requires_grad=True)
    logp_g = lp_g.sum()
    logp_b = lp_b.sum()
    margin = float(tau)
    loss = torch.clamp(margin - (logp_g - logp_b), min=0.0)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.detach().item())

# ---------------- UL2 span corruption ----------------

def ul2_mask_spans(ids: torch.LongTensor, mask_frac: float = 0.15, mean_span: int = 3, sentinel_id: int = 32000, pad_id: Optional[int] = None) -> Tuple[torch.LongTensor, torch.LongTensor]:
    """Create UL2-style span masks and replace masked spans with sentinel tokens.

    Returns (corrupted_ids, target_ids) where target_ids contains original tokens for masked positions and -100 elsewhere.
    """
    T = int(ids.shape[0])
    num_to_mask = max(1, int(T * float(mask_frac)))
    rng = torch.randint(0, T, (num_to_mask,))
    mask = torch.zeros(T, dtype=torch.bool, device=ids.device)
    for i in rng.tolist():
        span = max(1, int(torch.poisson(torch.tensor(float(mean_span))).item()))
        j = min(T, i + span)
        mask[i:j] = True
    target = torch.full_like(ids, -100)
    target[mask] = ids[mask]
    corrupted = ids.clone()
    # Collapse contiguous masked runs to a single sentinel token; fill rest with pad if provided
    runs: List[Tuple[int, int]] = []
    in_run = False
    a = 0
    for t in range(T):
        if mask[t] and not in_run:
            in_run = True
            a = t
        elif (not mask[t]) and in_run:
            runs.append((a, t))
            in_run = False
    if in_run:
        runs.append((a, T))
    for a, b in runs:
        corrupted[a] = int(sentinel_id)
        if b - a > 1 and pad_id is not None:
            corrupted[a + 1 : b] = int(pad_id)
    return corrupted, target

def ul2_span_corruption_loss(tok, model, prompt: str, *, mask_frac: float = 0.15, mean_span: int = 3, sentinel_id: int = 32000, lr: Optional[float] = None) -> float:
    device = next(model.parameters()).device
    enc = tok(prompt, return_tensors="pt")
    input_ids = enc["input_ids"][0].to(device)
    pad_id = getattr(tok, "pad_token_id", None)
    corrupted, target = ul2_mask_spans(input_ids, mask_frac=mask_frac, mean_span=mean_span, sentinel_id=sentinel_id, pad_id=pad_id)
    attn = torch.ones_like(corrupted).unsqueeze(0)
    out = model(input_ids=corrupted.unsqueeze(0), attention_mask=attn)
    logits = out.logits[0]
    loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), target.view(-1), ignore_index=-100)
    if lr is not None:
        _enable_lora_train_only(model)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(lr))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return float(loss.detach().item())

# ---------------- Retriever head + triplet training ----------------

class SimpleRetrieverHead(torch.nn.Module):
    def __init__(self, hidden_size: int, proj_dim: int = 768):
        super().__init__()
        self.proj = torch.nn.Linear(hidden_size, proj_dim, bias=False)

    def forward(self, hidden_states: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        mask = attn_mask.unsqueeze(-1).float()
        summed = (hidden_states * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / denom
        return torch.nn.functional.normalize(self.proj(pooled), p=2, dim=-1)

def retriever_triplet_step(tok, model, retr_head: SimpleRetrieverHead, q: str, pos: str, neg: str, *, margin: float = 0.2, lr: float = 1e-4) -> float:
    device = next(model.parameters()).device
    model.eval()
    retr_head.train().to(device)
    opt = torch.optim.AdamW(retr_head.parameters(), lr=float(lr))
    def _encode(txt: str) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = tok(txt, return_tensors="pt", truncation=True, max_length=512)
        return enc["input_ids"].to(device), enc.get("attention_mask", torch.ones_like(enc["input_ids"])) .to(device)
    qi, qm = _encode(q)
    pi, pm = _encode(pos)
    ni, nm = _encode(neg)
    with torch.no_grad():
        qhs = model(input_ids=qi, attention_mask=qm, output_hidden_states=True).hidden_states[-1]
        phs = model(input_ids=pi, attention_mask=pm, output_hidden_states=True).hidden_states[-1]
        nhs = model(input_ids=ni, attention_mask=nm, output_hidden_states=True).hidden_states[-1]
    qz = retr_head(qhs, qm)
    pz = retr_head(phs, pm)
    nz = retr_head(nhs, nm)
    d_pos = torch.nn.functional.pairwise_distance(qz, pz)
    d_neg = torch.nn.functional.pairwise_distance(qz, nz)
    loss = torch.clamp(d_pos - d_neg + float(margin), min=0.0).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return float(loss.detach().item())

# ---------------- Tool policy imitation ----------------

class ToolPolicyHead(torch.nn.Module):
    def __init__(self, hidden_size: int, num_tools: int):
        super().__init__()
        self.classifier = torch.nn.Linear(hidden_size, num_tools, bias=True)

    def forward(self, hidden_states: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        mask = attn_mask.unsqueeze(-1).float()
        pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.classifier(pooled)

def tool_imitation_step(tok, model, tool_head: ToolPolicyHead, prompt: str, api_index: int, lr: float = 1e-4) -> float:
    device = next(model.parameters()).device
    model.eval()
    tool_head.train().to(device)
    opt = torch.optim.AdamW(tool_head.parameters(), lr=float(lr))
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=512)
    ids = enc["input_ids"].to(device)
    mask = enc.get("attention_mask", torch.ones_like(ids)).to(device)
    with torch.no_grad():
        hs = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[-1]
    logits = tool_head(hs, mask)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([int(api_index)], device=device))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return float(loss.detach().item())

# ---------------- PPO-lite (execution-guided RL) ----------------

def _sequence_kl(tok, model, ref_model, prompt: str, completion: str) -> torch.Tensor:
    """Compute token-level KL(new || ref) over the completion segment.

    Returns a scalar tensor (mean over positions) for stability.
    """
    if ref_model is None:
        return torch.tensor(0.0, device=next(model.parameters()).device)
    device = next(model.parameters()).device
    full = (prompt or "") + (completion or "")
    enc = tok(full, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out_ref = ref_model(**enc)
        q = torch.log_softmax(out_ref.logits.float(), dim=-1)
    out_new = model(**enc)
    p = torch.log_softmax(out_new.logits.float(), dim=-1)
    # Only include completion positions in the KL
    prompt_len = len(tok(prompt, return_tensors="pt")["input_ids"][0])
    p_seg = p[:, prompt_len - 1 : -1, :]
    q_seg = q[:, prompt_len - 1 : -1, :]
    kl = torch.sum(torch.exp(p_seg) * (p_seg - q_seg), dim=-1).mean()
    return kl

def ppo_lite_step(
    tok,
    model,
    prompt: str,
    completion: str,
    *,
    advantage: float,
    lr: float = 1e-4,
    kl_coef: float = 0.01,
    ref_model: Optional[torch.nn.Module] = None,
) -> float:
    """A minimal PPO-like single-example update.

    Optimizes: L = - advantage * sum_t log p_theta(y_t | x, y_<t) + kl_coef * KL(π_theta || π_ref)
    Gradient only flows through LoRA/adapter parameters.
    """
    try:
        _enable_lora_train_only(model)
    except Exception:
        pass
    device = next(model.parameters()).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(lr))
    model.train()
    opt.zero_grad(set_to_none=True)
    lp, _ = _token_logprobs(tok, model, prompt, completion)
    adv = float(advantage)
    pg_loss = - lp.sum() * adv
    # Optional KL anchor to a reference model
    kl_loss = torch.tensor(0.0, device=device)
    if ref_model is not None and float(kl_coef) > 0.0:
        try:
            kl_val = _sequence_kl(tok, model, ref_model, prompt, completion)
            kl_loss = float(kl_coef) * kl_val
        except Exception:
            kl_loss = torch.tensor(0.0, device=device)
    loss = pg_loss + kl_loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    try:
        return float(loss.detach().item())
    except Exception:
        return 0.0


# ---------------- Combined single-step multi-signal training ----------------

def combined_step(
    tok,
    model,
    prompt: str,
    *,
    sft: Optional[str] = None,
    pref_pairs: Optional[List[Tuple[str, str]]] = None,
    negatives: Optional[List[str]] = None,
    ppo_completion: Optional[str] = None,
    weights: Optional[Dict[str, float]] = None,
    lr: float = 1e-4,
    beta: float = 0.1,
    margin: float = 0.1,
    kl_coef: float = 0.01,
    ref_model: Optional[torch.nn.Module] = None,
) -> Dict[str, float]:
    """Compute a weighted sum of SFT, DPO/KTO-like, contrastive, and PPO-lite losses and do one optimizer step (LoRA only).

    Returns a dict of component losses and the total.
    """
    try:
        _enable_lora_train_only(model)
    except Exception:
        pass
    device = next(model.parameters()).device
    # Reduce training-time memory: disable KV cache and enable gradient checkpointing
    try:
        if hasattr(model, "config"):
            try:
                setattr(model.config, "use_cache", False)
            except Exception:
                pass
        if hasattr(model, "generation_config") and getattr(model, "generation_config") is not None:
            try:
                setattr(model.generation_config, "use_cache", False)  # type: ignore[attr-defined]
            except Exception:
                pass
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable()
            except Exception:
                pass
        if hasattr(model, "enable_input_require_grads"):
            try:
                model.enable_input_require_grads()
            except Exception:
                pass
    except Exception:
        pass

    # Ensure LoRA adapters exist and only adapter params are trainable
    try:
        def _has_any_lora(m: torch.nn.Module) -> bool:
            try:
                for _n, _mm in m.named_modules():
                    if isinstance(_mm, torch.nn.Linear) and hasattr(_mm, "A") and hasattr(_mm, "B"):
                        return True
            except Exception:
                pass
            try:
                for _n, _p in m.named_parameters():
                    if ("lora_" in _n) or ("loramodule" in _n.lower()):
                        return True
            except Exception:
                pass
            return False
        if not _has_any_lora(model):
            try:
                r = int(os.environ.get("SELFPLAY_ADAPTER_R", "8") or 8)
            except Exception:
                r = 8
            try:
                alpha = int(os.environ.get("SELFPLAY_ADAPTER_ALPHA", "16") or 16)
            except Exception:
                alpha = 16
            try:
                _inject_lora(model, r=r, alpha=alpha)
                _patch_forwards(model)
            except Exception:
                pass
        # Enable only LoRA params (custom or PEFT) and freeze base
        enabled = 0
        for n, p in model.named_parameters():
            is_custom = (".A" in n) or (".B" in n)
            is_peft = ("lora_" in n) or ("loramodule" in n.lower())
            if is_custom or is_peft:
                p.requires_grad_(True)
                enabled += 1
            else:
                p.requires_grad_(False)
        _set_lora_enabled(model, True)
    except Exception:
        pass
    opt = getattr(model, "_combo_opt", None)
    if opt is None:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(lr), weight_decay=0.01)
        setattr(model, "_combo_opt", opt)
    model.train()
    opt.zero_grad(set_to_none=True)

    w = {"sft": 1.0, "dpo": 1.0, "ctr": 1.0, "ppo": 1.0}
    if isinstance(weights, dict):
        for k in list(w.keys()):
            try:
                if k in weights:
                    w[k] = float(weights[k])
            except Exception:
                pass

    # Accumulate grads component-wise to keep graphs small; track totals as floats
    out: Dict[str, float] = {"sft": 0.0, "dpo": 0.0, "ctr": 0.0, "ppo": 0.0, "total": 0.0}
    total_val: float = 0.0

    # SFT component
    if sft and w["sft"] > 0.0:
        lp_s, _ = _token_logprobs(tok, model, prompt, sft, requires_grad=True)
        n_tokens = max(1, int(lp_s.numel()))
        sft_loss = - lp_s.sum() / float(n_tokens)
        (float(w["sft"]) * sft_loss).backward()
        try:
            out["sft"] = float(sft_loss.detach().item())
            total_val += float(w["sft"]) * out["sft"]
        except Exception:
            pass

    # Preference pairs (DPO-style)
    if pref_pairs and w["dpo"] > 0.0:
        dpo_vals: List[float] = []
        for (good, bad) in pref_pairs:
            if (not good) or (not bad) or good == bad:
                continue
            lp_g, _ = _token_logprobs(tok, model, prompt, good, requires_grad=True)
            lp_b, _ = _token_logprobs(tok, model, prompt, bad, requires_grad=True)
            pref_margin = (lp_g.sum() - lp_b.sum())
            dpo_loss = torch.nn.functional.softplus(- float(beta) * pref_margin)
            (float(w["dpo"]) * dpo_loss).backward()
            try:
                dpo_vals.append(float(dpo_loss.detach().item()))
            except Exception:
                pass
        if dpo_vals:
            out["dpo"] = float(sum(dpo_vals) / len(dpo_vals))
            total_val += float(w["dpo"]) * out["dpo"]

    # Contrastive on negatives (margin - CE)
    if negatives and w["ctr"] > 0.0:
        ctr_vals: List[float] = []
        for neg in negatives:
            if not neg:
                continue
            lp_n, _ = _token_logprobs(tok, model, prompt, neg, requires_grad=True)
            n_tokens = max(1, int(lp_n.numel()))
            base_ce = - lp_n.sum() / float(n_tokens)
            ctr_loss = torch.relu(float(margin) - base_ce)
            (float(w["ctr"]) * ctr_loss).backward()
            try:
                ctr_vals.append(float(ctr_loss.detach().item()))
            except Exception:
                pass
        if ctr_vals:
            out["ctr"] = float(sum(ctr_vals) / len(ctr_vals))
            total_val += float(w["ctr"]) * out["ctr"]

    # PPO-lite component (single completion)
    if ppo_completion and w["ppo"] > 0.0:
        lp_p, _ = _token_logprobs(tok, model, prompt, ppo_completion, requires_grad=True)
        adv = 0.0
        try:
            if isinstance(weights, dict) and ("ppo_adv" in weights):
                adv = float(weights["ppo_adv"])  # signed
        except Exception:
            adv = 0.0
        pg_loss = - lp_p.sum() * float(adv)
        kl_loss = torch.tensor(0.0, device=device)
        if (ref_model is not None) and float(kl_coef) > 0.0:
            try:
                kl_val = _sequence_kl(tok, model, ref_model, prompt, ppo_completion)
                kl_loss = float(kl_coef) * kl_val
            except Exception:
                kl_loss = torch.tensor(0.0, device=device)
        ppo_loss = pg_loss + kl_loss
        (float(w["ppo"]) * ppo_loss).backward()
        try:
            out["ppo"] = float(ppo_loss.detach().item())
            total_val += float(w["ppo"]) * out["ppo"]
        except Exception:
            pass

    try:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    except Exception:
        pass
    opt.step()
    out["total"] = float(total_val)
    return out