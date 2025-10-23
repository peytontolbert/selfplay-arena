from .common_imports import *
from .text_utils import extract_first_fenced_block
from .paths import data_path
from .metrics import add_tokens  # token accounting

def _trace_io(kind: str, data: Dict[str, Any]) -> None:
    try:
        p = data_path("traces", ("dev_loop.jsonl" if kind == "text" else "loop_run.jsonl"))
        p.parent.mkdir(parents=True, exist_ok=True)
        obj = {"kind": kind, **data}
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except Exception:
        pass

class SanitizeLogits(LogitsProcessor):
    """Clamp and sanitize logits to avoid NaN/Inf during sampling on CUDA.

    Replaces NaN with a large negative and +/-Inf with finite limits, then clamp tightly
    """

    def __call__(self, input_ids: torch.LongTensor, scores: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        # Replace NaN with a large negative and +/-Inf with finite limits, then clamp tightly
        scores = torch.nan_to_num(scores, nan=-50.0, neginf=-50.0, posinf=50.0)
        # Clamp to keep logits within a safe, numerically stable range
        return scores.clamp(min=-50.0, max=50.0)

def _apply_stops(text: str, stops: Optional[List[str]]) -> str:
    if not stops:
        return text
    try:
        cut = len(text)
        for s in stops:
            if not s:
                continue
            i = text.find(s)
            if i != -1:
                cut = min(cut, i)
        return text[:cut]
    except Exception:
        return text

def beam_candidates(tok, model, prompt: str, num_beams: int, max_new_tokens: int, *, early_stopping: bool = True) -> List[str]:
    """Generate beam candidates using deterministic beam search.

    Returns list of raw decoded texts (not post-processed into code blocks).
    """
    device = next(model.parameters()).device
    enc = tok(prompt, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    logits_processor = LogitsProcessorList([SanitizeLogits()])
    gen_kwargs: Dict[str, Any] = {
        "do_sample": False,
        "num_beams": max(1, int(num_beams)),
        "num_return_sequences": max(1, int(num_beams)),
        "max_new_tokens": int(max_new_tokens),
        "early_stopping": bool(early_stopping),
        "eos_token_id": getattr(tok, "eos_token_id", None),
        "pad_token_id": getattr(tok, "pad_token_id", getattr(tok, "eos_token_id", None)),
        "logits_processor": logits_processor,
        "use_cache": True,
    }
    with torch.inference_mode():
        out = model.generate(**enc, **{k: v for k, v in gen_kwargs.items() if v is not None})
    in_len = int(enc["input_ids"].shape[1])
    texts = [tok.decode(o[in_len :], skip_special_tokens=True) for o in out]
    # Token accounting
    try:
        comp_tokens = int(sum(int(o.shape[0]) - int(in_len) for o in out))
        add_tokens(prompt_tokens=int(in_len) * int(num_beams), completion_tokens=comp_tokens, stage="beam")
    except Exception:
        pass
    try:
        _trace_io("text", {"stage": "beam_candidates", "prompt_head": (prompt or "")[:800], "num_beams": int(num_beams), "max_new_tokens": int(max_new_tokens)})
    except Exception:
        pass
    return texts

def speculative_accept_reject(tok, big_model, draft_model, prompt: str, max_new_tokens: int = 128, alpha: int = 4) -> str:
    """Speculative decoding: draft proposes tokens; big model accepts with cheap validation.

    alpha: validate every alpha draft tokens with the big model.
    Simplified accept/reject heuristic: if big model's top-1 matches draft token(s) over the alpha window, accept; else force big model step.
    """
    device = next(big_model.parameters()).device
    enc = tok(prompt, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    ids = enc["input_ids"]
    out_ids = ids.clone()
    steps = 0
    draft_cache = None
    while steps < int(max_new_tokens):
        with torch.inference_mode():
            # Draft propose alpha tokens
            d_out = draft_model.generate(**enc, max_new_tokens=max(1, int(alpha)), do_sample=True, num_return_sequences=1)
            draft_new = d_out[0, ids.shape[1] :]
            # Validate with big model on the same prefix
            b_out = big_model(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"))
            logits = b_out.logits[:, -1, :]
            next_id = int(logits.argmax(-1)[0].item())
            # Heuristic: accept first draft token if matches big's argmax; else use big's token
            if draft_new.numel() > 0 and int(draft_new[0].item()) == next_id:
                out_ids = torch.cat([out_ids, draft_new[:1].unsqueeze(0)], dim=1)
                steps += 1
            else:
                out_ids = torch.cat([out_ids, torch.tensor([[next_id]], device=out_ids.device)], dim=1)
                steps += 1
            enc["input_ids"] = out_ids
            if enc.get("attention_mask") is not None:
                am = enc["attention_mask"]
                enc["attention_mask"] = torch.cat([am, torch.ones_like(am[:, :1])], dim=1)
    text = tok.decode(out_ids[0][ids.shape[1] :], skip_special_tokens=True)
    # Token accounting
    try:
        comp_tokens = int(out_ids.shape[1]) - int(ids.shape[1])
        add_tokens(prompt_tokens=int(ids.shape[1]), completion_tokens=int(max(0, comp_tokens)), stage="speculative")
    except Exception:
        pass
    return text

def sample(tok, model, prompt: str, n: int, max_new_tokens: int, *, temperature: Optional[float] = None, top_p: Optional[float] = None, stop: Optional[List[str]] = None) -> List[str]:
    device = next(model.parameters()).device
    enc = tok(prompt, return_tensors="pt")
    # Move full encoding to device (input_ids and attention_mask)
    enc = {k: v.to(device) for k, v in enc.items()}
    # Add logits sanitizer to guard against NaN/Inf leading to CUDA asserts
    logits_processor = LogitsProcessorList([SanitizeLogits()])
    # Sampling knobs from env/meta
    try:
        temp_env = float(os.environ.get("SAMPLING_TEMPERATURE", "0.2") or 0.2)
    except Exception:
        temp_env = 0.2
    try:
        topp_env = float(os.environ.get("SAMPLING_TOP_P", "0.9") or 0.9)
    except Exception:
        topp_env = 0.9
    # Clamp temperature to a sane floor to avoid zero-temp edge cases
    try:
        temp_env = max(0.1, float(temp_env))
    except Exception:
        temp_env = 0.8
    gen_kwargs: Dict[str, Any] = {
        "do_sample": True,
        "temperature": (float(temperature) if temperature is not None else temp_env),
        "top_p": (float(top_p) if top_p is not None else topp_env),
        "num_return_sequences": n,
        "max_new_tokens": max_new_tokens,
        "eos_token_id": getattr(tok, "eos_token_id", None),
        "pad_token_id": getattr(tok, "pad_token_id", getattr(tok, "eos_token_id", None)),
        "logits_processor": logits_processor,
        "use_cache": True,
    }
    with torch.inference_mode():
        out = model.generate(**enc, **{k: v for k, v in gen_kwargs.items() if v is not None})
    # Trace I/O
    try:
        _trace_io("code", {"stage": "sample", "prompt_head": (prompt or "")[:800], "n": int(n), "max_new_tokens": int(max_new_tokens)})
    except Exception:
        pass
    # Use input length from encoding for prompt trimming
    in_len = int(enc["input_ids"].shape[1])
    texts = [tok.decode(o[in_len :], skip_special_tokens=True) for o in out]
    # Token accounting
    try:
        comp_tokens = int(sum(int(o.shape[0]) - int(in_len) for o in out))
        add_tokens(prompt_tokens=int(in_len) * int(n), completion_tokens=comp_tokens, stage="sample")
    except Exception:
        pass
    # Apply stop strings to raw texts first
    texts = [_apply_stops(t, stop) for t in texts]
    codes: List[str] = []
    # Prefer exactly one fenced code block per output: extract and accept that block
    # early to capture the model's intended single solution.
    for t in texts:
        blk = extract_first_fenced_block(t)
        if blk is not None:
            codes.append(blk)
    if codes:
        return codes
    def _extract_blocks(txt: str) -> List[str]:
        blocks: List[str] = []
        # Prefer a shared fenced extraction to keep behavior consistent.
        blk = extract_first_fenced_block(txt)
        if blk is not None:
            txt = blk
        # Drop a leading language header line if present (e.g., 'python')
        try:
            _lines_probe = [ln for ln in txt.splitlines()]
            j = next((i for i, ln in enumerate(_lines_probe) if ln.strip()), None)
            if j is not None and _lines_probe[j].strip().lower() in ("python", "python3", "py"):
                txt = "\n".join(_lines_probe[j + 1 :])
        except Exception:
            pass
        # Find the line with def solve(...):
        lines = txt.splitlines()
        idx = -1
        for i, ln in enumerate(lines):
            if re.match(r"^\s*def\s+solve\s*\([^)]*\)\s*(?:->\s*[^:]+)?\s*:\s*(?:#.*)?$", ln):
                idx = i
                break
        if idx == -1:
            return blocks
        # Determine indentation of function body (next non-empty line after signature)
        sig_line = lines[idx]
        body_lines: List[str] = [sig_line]
        i = idx + 1
        # Consume indented body lines only; stop at first non-indented, non-empty top-level line
        while i < len(lines):
            ln = lines[i]
            if not ln.strip():
                body_lines.append(ln)
                i += 1
                continue
            # top-level when no leading whitespace or startswith 'def ' or 'class '
            if re.match(r"^\S", ln) or re.match(r"^def\s+|^class\s+", ln):
                break
            body_lines.append(ln)
            i += 1
        block = "\n".join(body_lines).rstrip()
        # Drop trailing main-guard if somehow included
        block = re.split(r"^\s*if\s+__name__\s*==\s*['\"]__main__['\"]\s*:\s*$", block, maxsplit=1, flags=re.MULTILINE)[0].rstrip()
        if block.strip():
            blocks.append(block)
        return blocks
    for t in texts:
        blocks = _extract_blocks(t)
        codes.extend(blocks)
        try:
            _trace_io("code", {"stage": "sample_out", "text_head": (t or "")[:800], "blocks": len(blocks)})
        except Exception:
            pass
    # Fallback: if nothing extracted, try a looser parse for any function and rename to solve
    if not codes:
        for t in texts:
            # get first fenced block or entire text
            txt = t
            if txt.strip().startswith("```"):
                try:
                    first_nl = txt.find("\n"); last_fence = txt.rfind("```")
                    if first_nl != -1 and last_fence != -1 and last_fence > first_nl:
                        txt = txt[first_nl+1:last_fence]
                except Exception:
                    pass
            m = re.search(r"^\s*def\s+([A-Za-z_]\w*)\s*\(.*\):", txt, flags=re.MULTILINE)
            if not m:
                continue
            name = m.group(1)
            blocks = _extract_blocks(txt)
            if not blocks:
                continue
            block = blocks[0]
            if name != "solve":
                block = re.sub(r"^\s*def\s+" + re.escape(name) + r"\s*\(", "def solve(", block, count=1, flags=re.MULTILINE)
            codes.append(block)
    # Final fallback: treat fenced block or raw text as body-only code
    if not codes:
        for t in texts:
            txt = t
            blk2 = extract_first_fenced_block(txt)
            if blk2 is not None:
                txt = blk2
            codes.append(txt.strip()[:2000])
    # Deduplicate by AST shape to encourage diversity
    try:
        import ast as _ast
        def _ast_key(s: str) -> str:
            try:
                t = _ast.parse(s)
                return json.dumps(ast_to_tuple(t))
            except Exception:
                return s.strip()[:80]
        def ast_to_tuple(node):
            if isinstance(node, list):
                return [ast_to_tuple(x) for x in node]
            try:
                import ast as __ast
                fields = []
                for name in getattr(node, '_fields', []):
                    val = getattr(node, name)
                    if name in ('lineno','col_offset','end_lineno','end_col_offset'):
                        continue
                    fields.append((name, ast_to_tuple(val)))
                return (node.__class__.__name__, tuple(fields))
            except Exception:
                return str(node)
        seen: set[str] = set()
        uniq: list[str] = []
        for c in codes:
            k = _ast_key(c)
            if k in seen:
                continue
            seen.add(k)
            uniq.append(c)
        codes = uniq
    except Exception:
        pass
    # Signature-primed retry: if still no def solve block, ask model to complete the signature
    if not any(re.search(r"^\s*def\s+solve\s*\([^)]*\)\s*(?:->\s*[^:]+)?\s*:\s*", c, flags=re.MULTILINE) for c in codes):
        try:
            # heuristically extract signature from prompt if present
            m = re.search(r"^\s*def\s+solve\s*\([^)]*\)\s*(?:->\s*[^:]+)?\s*:\s*", prompt, flags=re.MULTILINE)
            if m:
                sig = m.group(0)
                primed = prompt.rstrip() + "\n\nComplete the following function:\n" + sig + "\n"
                t2 = generate_text(tok, model, primed, max_new_tokens=max_new_tokens)
                blocks2 = _extract_blocks(t2)
                if blocks2:
                    codes.extend(blocks2)
                else:
                    # As a last resort, if the primed output contains a def solve, accept it
                    if re.search(r"^\s*def\s+solve\s*\([^)]*\)\s*(?:->\s*[^:]+)?\s*:\s*", t2, flags=re.MULTILINE):
                        codes.append(t2)
        except Exception:
            pass
    return codes

def _parse_first_json(text: str) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    try:
        i = text.find("{")
        j = text.rfind("}")
        if i != -1 and j != -1 and j > i:
            sub = text[i:j+1]
            obj = json.loads(sub)
            if isinstance(obj, dict):
                return obj
    except Exception:
        return None
    return None

def chat_json(tok, model, messages: List[Dict[str, str]], max_new_tokens: int, *, temperature: Optional[float] = 0.2, top_p: Optional[float] = 0.9, stop: Optional[List[str]] = None, retries: int = 1) -> Dict[str, Any]:
    outs = chat_sample(tok, model, messages, n=max(1, 1 + int(retries)), max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, stop=stop)
    for t in outs:
        obj = _parse_first_json(t.strip())
        if obj is not None:
            return obj
    # Best-effort: return empty dict if nothing parsed
    return {}

def json_from_prompt(tok, model, prompt: str, max_new_tokens: int, *, temperature: Optional[float] = 0.2, top_p: Optional[float] = 0.9, stop: Optional[List[str]] = None, retries: int = 1) -> Dict[str, Any]:
    texts = sample(tok, model, prompt, n=max(1, 1 + int(retries)), max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, stop=stop)
    for t in texts:
        obj = _parse_first_json(t.strip())
        if obj is not None:
            return obj
    return {}

def generate_text(tok, model, prompt: str, max_new_tokens: int, *, temperature: Optional[float] = None, top_p: Optional[float] = None, stop: Optional[List[str]] = None) -> str:
    device = next(model.parameters()).device
    enc = tok(prompt, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    logits_processor = LogitsProcessorList([SanitizeLogits()])
    try:
        temp_env = float(os.environ.get("SAMPLING_TEMPERATURE", "0.2") or 0.2)
    except Exception:
        temp_env = 0.2
    try:
        topp_env = float(os.environ.get("SAMPLING_TOP_P", "0.9") or 0.9)
    except Exception:
        topp_env = 0.9
    try:
        temp_env = max(0.1, float(temp_env))
    except Exception:
        temp_env = 0.2
    gen_kwargs: Dict[str, Any] = {
        "do_sample": True,
        "temperature": (float(temperature) if temperature is not None else temp_env),
        "top_p": (float(top_p) if top_p is not None else topp_env),
        "num_return_sequences": 1,
        "max_new_tokens": max_new_tokens,
        "eos_token_id": getattr(tok, "eos_token_id", None),
        "pad_token_id": getattr(tok, "pad_token_id", getattr(tok, "eos_token_id", None)),
        "logits_processor": logits_processor,
        "use_cache": True,
    }
    with torch.inference_mode():
        out = model.generate(**enc, **{k: v for k, v in gen_kwargs.items() if v is not None})
    in_len = int(enc["input_ids"].shape[1])
    text = tok.decode(out[0][in_len :], skip_special_tokens=True)
    text = _apply_stops(text, stop)
    # Token accounting
    try:
        comp_tokens = int(out[0].shape[0]) - int(in_len)
        add_tokens(prompt_tokens=int(in_len), completion_tokens=int(max(0, comp_tokens)), stage="text")
    except Exception:
        pass
    try:
        _trace_io("text", {"stage": "generate_text", "prompt_head": (prompt or "")[:800], "max_new_tokens": int(max_new_tokens), "text_head": (text or "")[:800]})
    except Exception:
        pass
    return text

def chat_sample(tok, model, messages: List[Dict[str, str]], n: int, max_new_tokens: int, *, temperature: Optional[float] = None, top_p: Optional[float] = None, stop: Optional[List[str]] = None) -> List[str]:
    # Build a chat-formatted prompt using tokenizer chat template when available
    prompt = None
    if hasattr(tok, "apply_chat_template"):
        try:
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            prompt = None
    if prompt is None:
        parts: List[str] = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            parts.append(f"{role}: {content}")
        prompt = "\n".join(parts) + "\nassistant:"
    return sample(tok, model, prompt, n=n, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, stop=stop)


