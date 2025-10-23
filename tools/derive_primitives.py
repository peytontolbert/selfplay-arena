#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CODENET_INPUT = str((_ROOT / "datasets" / "codenet_stdio_py_r2" / "tasks_enriched.en.jsonl").resolve())
DEFAULT_OUTPUT_DERIVED = str((_ROOT / "data" / "derived_primitives.jsonl").resolve())
DEFAULT_CATALOG_PATH = str((_ROOT / "data" / "tasks.jsonl").resolve())


def build_prompt(description: str, count: int, *, spec_only: bool = False) -> str:
    target = ""
    try:
        if int(count) > 0:
            target = f"Aim to produce around {int(count)} distinct primitives.\n"
    except Exception:
        target = ""
    if spec_only:
        return (
            "You are to derive a small library of simple primitive functions that would help implement the following programming task description.\n"
            "Each primitive must be a self-contained Python function-only task (LeetCode-like), suitable for supervised training.\n"
            "Return ONLY a JSON array. No prose, no markdown, no code fences.\n\n"
            f"Task description:\n{description.strip()}\n\n"
            "Output a JSON array of objects; each object must contain exactly: name, signature, description.\n"
            "Constraints:\n"
            "- signature: Python function signature for solve, e.g., def solve(n:int)->int: or def solve(s:str)->str: or def solve(a:int,b:int)->int:\n"
            "- Allowed types in signature: int, bool, str, and list[...] of those (e.g., list[int]).\n"
            "- description: one concise imperative English sentence describing the primitive.\n"
            "- Prefer primitives like parity checks, arithmetic series, gcd/lcm, factorial, palindrome checks, counting characters, simple parsing, etc.\n"
            "- Produce as many useful primitives as are natural for the task.\n"
            + target
        )
    else:
        return (
            "You are to derive a small library of simple primitive functions that would help implement the following programming task description.\n"
            "Each primitive must be a self-contained Python function-only task (LeetCode-like), suitable for supervised training.\n"
            "Return ONLY a JSON array. No prose, no markdown, no code fences.\n\n"
            f"Task description:\n{description.strip()}\n\n"
            "Output a JSON array of objects; each object must contain exactly: name, signature, description, ref_code.\n"
            "Constraints:\n"
            "- signature: Python function signature for solve, e.g., def solve(n:int)->int: or def solve(s:str)->str: or def solve(a:int,b:int)->int:\n"
            "- Allowed types in signature: int, bool, str, and list[...] of those (e.g., list[int]).\n"
            "- description: one concise imperative English sentence describing the primitive.\n"
            "- ref_code: ONLY the function implementation for solve matching the signature; pure, deterministic; standard library allowed (e.g., math).\n"
            "- Prefer primitives like parity checks, arithmetic series, gcd/lcm, factorial, palindrome checks, counting characters, simple parsing, etc.\n"
            "- Produce as many useful primitives as are natural for the task.\n"
            + target
        )


def _env_str(name: str, default: str) -> str:
    v = os.environ.get(name)
    return str(v) if v is not None and str(v).strip() != "" else str(default)


_TOK_CACHE: Any = None
_MODEL_CACHE: Any = None


def _get_tok_model(model_name: str) -> Tuple[Any, Any]:
    global _TOK_CACHE, _MODEL_CACHE
    if _TOK_CACHE is not None and _MODEL_CACHE is not None:
        return _TOK_CACHE, _MODEL_CACHE
    from modules.hf_client import HFClient  # type: ignore
    import torch  # type: ignore

    client = HFClient.get_cached(model_name)
    tok = client.tokenizer
    model = client.model
    if torch.cuda.is_available():
        try:
            model = model.to(torch.bfloat16)
        except Exception:
            try:
                model = model.to(torch.float16)
            except Exception:
                pass
    _TOK_CACHE, _MODEL_CACHE = tok, model
    return tok, model


def _gen_with_model(prompt: str, *, model_name: str, max_new_tokens: int = 2048, tok: Any = None, model: Any = None) -> Optional[str]:
    try:
        if tok is None or model is None:
            tok, model = _get_tok_model(model_name)
        import torch  # type: ignore
        enc = tok(prompt, return_tensors="pt")
        enc = {k: v.to(next(model.parameters()).device) for k, v in enc.items()}
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                do_sample=True,
                temperature=0.3,
                top_p=0.9,
                max_new_tokens=int(max_new_tokens),
                eos_token_id=getattr(tok, "eos_token_id", None),
                pad_token_id=getattr(tok, "pad_token_id", getattr(tok, "eos_token_id", None)),
            )
        text = tok.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
        return text
    except Exception:
        return None


def _extract_json_array(txt: str) -> Optional[List[Dict[str, Any]]]:
    try:
        s = str(txt or "")
        # Strip common code-fence wrappers
        s = re.sub(r"```[\w-]*", "", s)
        s = s.replace("\r", "")
        # Try direct parse
        try:
            arr = json.loads(s)
            if isinstance(arr, list):
                return arr  # type: ignore[return-value]
        except Exception:
            pass
        # Fallback: slice between first '[' and last ']'
        i = s.find('['); j = s.rfind(']')
        if i != -1 and j != -1 and j > i:
            frag = s[i:j+1]
            arr = json.loads(frag)
            if isinstance(arr, list):
                return arr  # type: ignore[return-value]
    except Exception:
        return None
    return None


def _repair_to_json(prev: str) -> str:
    return (
        "Reformat the following content into ONLY a JSON array (no prose, no markdown fences).\n"
        "Each item must have keys: name, signature, description, ref_code.\n\n"
        + str(prev)
    )


def _parse_signature(sig: str) -> Optional[Tuple[List[Tuple[str, str]], str]]:
    try:
        m = re.match(r"^\s*def\s+solve\s*\(([^)]*)\)\s*->\s*([^:]+)\s*:\s*$", sig)
        if not m:
            return None
        args_s = m.group(1).strip()
        ret = m.group(2).strip()
        args: List[Tuple[str, str]] = []
        if args_s:
            parts = [p.strip() for p in args_s.split(",") if p.strip()]
            for p in parts:
                mm = re.match(r"^([a-zA-Z_]\w*)\s*:\s*(int|bool|str|list\s*\[\s*(?:int|bool|str)\s*\])\s*$", p)
                if not mm:
                    return None
                args.append((mm.group(1), mm.group(2)))
        if not re.match(r"^(int|bool|str|list\s*\[\s*(?:int|bool|str)\s*\])$", ret):
            return None
        return args, ret
    except Exception:
        return None


def _compile_ref(ref_code: str) -> Optional[Any]:
    try:
        import builtins
        g: Dict[str, Any] = {"__builtins__": {}}
        for k in [
            "abs","all","any","enumerate","len","min","max","sum",
            "range","reversed","sorted","map","filter","zip","bool","int","float","str",
        ]:
            try:
                g["__builtins__"][k] = getattr(builtins, k)
            except Exception:
                pass
        loc: Dict[str, Any] = {}
        exec(ref_code, g, loc)
        fn = loc.get("solve")
        return fn if callable(fn) else None
    except Exception:
        return None


def _rand_arg(tp: str) -> Any:
    if tp == "int":
        return random.randint(-1000, 1000)
    if tp == "bool":
        return random.choice([True, False])
    if tp == "str":
        n = random.randint(0, 12)
        alphabet = "abcdefghijklmnopqrstuvwxyz"
        return "".join(random.choice(alphabet) for _ in range(n))
    m = re.match(r"^list\s*\[\s*(int|bool|str)\s*\]$", tp)
    if m:
        base = m.group(1)
        k = random.randint(0, 10)
        return [_rand_arg(base) for _ in range(k)]
    return None


def _make_tests(fn: Any, sig: Tuple[List[Tuple[str, str]], str], n: int = 8) -> Optional[List[Dict[str, Any]]]:
    args_spec, _ret = sig
    tests: List[Dict[str, Any]] = []
    for _ in range(n):
        inp = [_rand_arg(tp) for (_name, tp) in args_spec]
        try:
            out = fn(*inp)
        except Exception:
            return None
        tests.append({"inp": inp, "out": out})
    return tests


def _slug(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "prim"


def _append_catalog(catalog_path: str, spec: Dict[str, Any], difficulty: int = 1, tags: Optional[List[str]] = None) -> None:
    try:
        name = str(spec.get("name", "primitive")).strip()
        signature = str(spec.get("signature", "")).strip()
        desc = str(spec.get("description", "")).strip()
        tests = spec.get("tests") or []
        example = None
        if isinstance(tests, list) and tests:
            t0 = tests[0]
            if isinstance(t0, dict) and ("inp" in t0) and ("out" in t0):
                example = {"inp": t0.get("inp"), "out": t0.get("out")}
        slug = _slug(name)[:48]
        rnd = random.randint(1, 10**9)
        tid = f"pt/derived/{slug}@v1"
        short_id = f"PD-{rnd:06d}"[-8:]
        obj = {
            "id": tid,
            "short_id": short_id,
            "name": name,
            "signature": signature,
            "description": desc,
            "domain_path": ["derived", "primitive"],
            "difficulty": int(difficulty),
            "prohibitions": [],
            "requirements": [],
            "tags": list(tags or ["derived", "primitive", "io-free"]),
            "split": "train",
            "eval_only": False,
            "generator": "derived_primitives_v1",
            "metamorphics": [],
        }
        if example is not None:
            obj["examples"] = [example]
        with open(catalog_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except Exception:
        pass


def generate(count: int, description: str, out_path: str, add_to_bank: bool, catalog_append: Optional[str] = None, catalog_difficulty: int = 1, catalog_tags: Optional[List[str]] = None, *, spec_only: bool = False) -> None:
    model_name = _env_str("SELFPLAY_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
    tok, model = _get_tok_model(model_name)
    prompt = build_prompt(description, count, spec_only=bool(spec_only))
    txt = _gen_with_model(prompt, model_name=model_name, tok=tok, model=model)
    if not txt:
        raise SystemExit("model_generation_failed")
    arr = _extract_json_array(txt)
    if arr is None:
        # One repair attempt
        repair_prompt = _repair_to_json(txt)
        txt2 = _gen_with_model(repair_prompt, model_name=model_name, tok=tok, model=model)
        arr = _extract_json_array(txt2 or "") if txt2 else None
    if arr is None:
        raise SystemExit("model_output_not_json_array")
    items: List[Dict[str, str]] = []
    for o in arr:
        if not isinstance(o, dict):
            continue
        name = str(o.get("name", "")).strip()
        sig = str(o.get("signature", "")).strip()
        desc = str(o.get("description", "")).strip()
        if spec_only:
            if name and sig and desc:
                items.append({"name": name, "signature": sig, "description": desc})
        else:
            ref = str(o.get("ref_code", "")).strip()
            if name and sig and desc and ref:
                items.append({"name": name, "signature": sig, "description": desc, "ref_code": ref})
    if not items:
        raise SystemExit("no_valid_items_from_model")
    # No truncation: accept all valid items returned by the model
    outp = Path(out_path)
    outp.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with outp.open("a", encoding="utf-8") as f:
        for it in items:
            sig = _parse_signature(it.get("signature", ""))
            if not sig:
                continue
            tests: Optional[List[Dict[str, Any]]] = None
            if not spec_only:
                fn = _compile_ref(it.get("ref_code", ""))
                if not fn:
                    continue
                tests = _make_tests(fn, sig, n=8)
                if not tests:
                    continue
            spec = {
                "name": it.get("name", "primitive"),
                "signature": it.get("signature", ""),
                "tests": (tests or []),
                "description": it.get("description", ""),
            }
            f.write(json.dumps(spec, ensure_ascii=False) + "\n")
            try:
                f.flush()
                os.fsync(f.fileno())
            except Exception:
                pass
            written += 1
            if add_to_bank:
                try:
                    from modules.tasks_bank import task_bank_add  # type: ignore
                    task_bank_add(spec)
                except Exception:
                    pass
            if catalog_append:
                _append_catalog(str(catalog_append), spec, difficulty=int(catalog_difficulty), tags=catalog_tags)
    print(f"generated_specs={written} -> {outp}")


def batch_generate(input_path: str, count: int, out_path: str, add_to_bank: bool, limit: int = 0, start: int = 0, catalog_append: Optional[str] = None, catalog_difficulty: int = 1, catalog_tags: Optional[List[str]] = None, *, spec_only: bool = False) -> None:
    model_name = _env_str("SELFPLAY_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
    tok, model = _get_tok_model(model_name)
    inp = Path(input_path)
    if not inp.exists():
        raise SystemExit(f"input_not_found: {inp}")
    outp = Path(out_path)
    outp.parent.mkdir(parents=True, exist_ok=True)
    wrote = 0
    total = 0
    with inp.open("r", encoding="utf-8") as f_in, outp.open("a", encoding="utf-8") as f_out:
        for ln_idx, ln in enumerate(f_in):
            if ln_idx < int(max(0, start)):
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            total += 1
            if int(limit) > 0 and wrote >= int(limit):
                break
            desc = str(obj.get("description", "") or obj.get("name", "")).strip()
            if not desc:
                continue
            prompt = build_prompt(desc, count, spec_only=bool(spec_only))
            txt = _gen_with_model(prompt, model_name=model_name, tok=tok, model=model)
            if not txt:
                continue
            arr = _extract_json_array(txt)
            if arr is None:
                # One repair attempt
                repair_prompt = _repair_to_json(txt)
                txt2 = _gen_with_model(repair_prompt, model_name=model_name, tok=tok, model=model)
                arr = _extract_json_array(txt2 or "") if txt2 else None
            if arr is None:
                continue
            pid = str(obj.get("id", "") or obj.get("name", "") or f"task_{ln_idx}").strip()
            kept = 0
            for o in arr:
                if not isinstance(o, dict):
                    continue
                name = str(o.get("name", "")).strip()
                sig = str(o.get("signature", "")).strip()
                desc2 = str(o.get("description", "")).strip()
                if not (name and sig and desc2):
                    continue
                sig_parsed = _parse_signature(sig)
                if not sig_parsed:
                    continue
                tests: Optional[List[Dict[str, Any]]] = None
                if not spec_only:
                    ref = str(o.get("ref_code", "")).strip()
                    if not ref:
                        continue
                    fn = _compile_ref(ref)
                    if not fn:
                        continue
                    tests = _make_tests(fn, sig_parsed, n=8)
                    if not tests:
                        continue
                prim_name = f"{pid}__{name}"
                spec = {"name": prim_name, "signature": sig, "tests": (tests or []), "description": desc2}
                f_out.write(json.dumps(spec, ensure_ascii=False) + "\n")
                try:
                    f_out.flush()
                    os.fsync(f_out.fileno())
                except Exception:
                    pass
                kept += 1
                if add_to_bank:
                    try:
                        from modules.tasks_bank import task_bank_add  # type: ignore
                        task_bank_add(spec)
                    except Exception:
                        pass
                if catalog_append:
                    _append_catalog(str(catalog_append), spec, difficulty=int(catalog_difficulty), tags=catalog_tags)
            if (ln_idx - start) % 20 == 0:
                print(f"processed_tasks={ln_idx+1} kept={wrote} last_pid={pid}")
            if kept > 0:
                wrote += kept
    print(f"batch_generated_specs={wrote} from_tasks={total} -> {outp}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Use the model to derive primitive function tasks from descriptions (e.g., CodeNet problems)")
    ap.add_argument("--count", type=int, default=0, help="Target primitives per description (0 = unbounded)")
    ap.add_argument("--description", default="", help="Inline task description text")
    ap.add_argument("--desc-file", default="", help="File containing task description text")
    ap.add_argument("--input", default=DEFAULT_CODENET_INPUT, help="Path to JSONL with a 'description' field per line")
    ap.add_argument("--limit", type=int, default=0, help="Max number of primitives to write (0=all)")
    ap.add_argument("--start", type=int, default=0, help="Start offset for input")
    ap.add_argument("--output", default=DEFAULT_OUTPUT_DERIVED)
    ap.add_argument("--add-to-bank", action="store_true")
    ap.add_argument("--spec_only", action="store_true", help="Generate only name/signature/description (no code)")
    # Optional: append to catalog tasks.jsonl as new entries
    ap.add_argument("--catalog_append", default=DEFAULT_CATALOG_PATH, help="Path to tasks.jsonl to append derived entries (opt-in)")
    ap.add_argument("--catalog_difficulty", type=int, default=1)
    ap.add_argument("--catalog_tags", default="derived,primitive,io-free", help="Comma-separated tags for catalog entries")
    args = ap.parse_args()
    if str(args.input or "").strip():
        tags = [s.strip() for s in str(args.catalog_tags or "").split(",") if s.strip()]
        batch_generate(
            str(args.input),
            int(args.count),
            str(args.output),
            bool(args.add_to_bank),
            limit=int(args.limit),
            start=int(args.start),
            catalog_append=(str(args.catalog_append).strip() or None),
            catalog_difficulty=int(args.catalog_difficulty),
            catalog_tags=tags,
            spec_only=bool(args.spec_only),
        )
        return
    desc = str(args.description or "").strip()
    if (not desc) and args.desc_file:
        p = Path(str(args.desc_file)).resolve()
        desc = p.read_text(encoding="utf-8") if p.exists() else ""
    if not desc.strip():
        raise SystemExit("missing_description: provide --description/--desc-file or --input for batch mode")
    tags = [s.strip() for s in str(args.catalog_tags or "").split(",") if s.strip()]
    generate(int(args.count), desc, str(args.output), bool(args.add_to_bank), catalog_append=(str(args.catalog_append).strip() or None), catalog_difficulty=int(args.catalog_difficulty), catalog_tags=tags, spec_only=bool(args.spec_only))


if __name__ == "__main__":
    main()


