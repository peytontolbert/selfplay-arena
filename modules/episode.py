from .common_imports import *
from .text_utils import extract_first_fenced_block

from .healing import _strip_triple_quoted
from .model_io import load_seed, save_adapters, load_adapters
from .wm import _resolve_best_wm_model_path
from .curriculum import Memory, Curriculum, _maybe_gate_curriculum
from .evolution import evolution_loop, sft_step
from .tasks import sample_task, render_prompt
from .generation import sample, generate_text, beam_candidates, speculative_accept_reject
from .early_exit import generate_with_early_exit, EarlyExitHead
from .taskgen import model_generate_task
from .foundry_llm import llm_sample_task
from .reward import _compute_reward
from .tasks_bank import (
    task_bank_add,
    task_bank_pick,
    task_bank_stats,
    task_bank_update,
    task_hash,
    summarize_tests,
)
from .train import contrastive_step, sft_step, dpo_step, kto_step, ul2_span_corruption_loss, ppo_lite_step, combined_step
from .tasks_bank import task_bank_update_assim, task_bank_load
from .healing import is_disallowed, heal_code
from .hints import generate_hints
from .sandbox import run_and_test, _worker_run_one_subproc, run_subset_tests
from .verifier_stages import grade_staged, stage_reward
from .healer_autosurgeon import diagnose, apply_fix
from .paths import data_path
from .metrics import add_episode  # daily episode accounting
# Temporary shim module to decouple episode loop from reward computation.
# In a follow-up step, the episode loop implementation and helpers will be
# moved here fully; for now, re-export from reward to keep behavior stable.
from modules.adapter_router import pick_from_bank
from modules.adapter_cache import AdapterCache

import ast
from collections import deque
from pathlib import Path
import time as _time

def _extract_imports(code_text: str) -> List[str]:
    try:
        tree = ast.parse(code_text.lstrip("\ufeff"))
    except Exception:
        # Fallback: simple regex scan
        try:
            mods: List[str] = []
            for m in re.finditer(r"^\s*(?:from\s+([\w\.]+)\s+import\s+|import\s+([\w\.,\s]+))", code_text, flags=re.MULTILINE):
                if m.group(1):
                    mods.append(m.group(1))
                elif m.group(2):
                    for name in str(m.group(2)).split(','):
                        name = name.strip()
                        if name:
                            mods.append(name.split('.')[0])
            return sorted(set(mods))
        except Exception:
            return []
    mods: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                if getattr(n, 'name', ''):
                    mods.append(str(n.name).split('.')[0])
        elif isinstance(node, ast.ImportFrom):
            mod = getattr(node, 'module', None)
            if isinstance(mod, str) and mod:
                mods.append(mod.split('.')[0])
    return sorted(set(mods))

def _dbg(msg: str) -> None:
    try:
        v = os.environ.get("SELFPLAY_DEBUG")
        if v is None or str(v).strip() in ("", "0", "false", "False"):
            return
    except Exception:
        return
    try:
        print(f"[selfplay][debug] {msg}")
    except Exception:
        pass

def _extract_solve_with_imports(code_text: str) -> str | None:
    # Attempt to parse module and reconstruct top-level imports + solve() definition
    try:
        tree = ast.parse(code_text.lstrip("\ufeff"))
    except Exception:
        return None

def _maybe_plan_prompt(ptxt: str, spec: Dict[str, Any], tok_planner, model_planner, cfg: Dict[str, Any], prior_json: Optional[str] = None, tok_world=None, model_world=None) -> str:
    try:
        t = str(spec.get("name", ""))
        sig = str(spec.get("signature", ""))
        desc = str(spec.get("description", "")).strip()
        k = 1
        try:
            k = max(1, int(os.environ.get("SELFPLAY_PLAN_K", "2") or 2))
        except Exception:
            k = 2
        prior_block = ("Prior (from world model):\n" + str(prior_json).strip() + "\n\n") if (prior_json and str(prior_json).strip()) else ""
        prompt = (
            "You are a planning assistant. Produce a concise JSON plan with keys: steps, invariants, edge_cases.\n"
            + prior_block +
            f"Task: {t}\n" + (f"Description: {desc}\n" if desc else "") + f"Signature:\n{sig}\n" + "Plan JSON:"
        )
        plans: List[str] = []
        tries = max(1, k)
        for _ in range(tries):
            txt = generate_text(tok_planner, model_planner, prompt, max_new_tokens=int(os.environ.get("SELFPLAY_PLAN_TOKENS", "128") or 128))
            s = (txt or "").strip()
            if s:
                plans.append(s)
        if not plans:
            return ptxt
        # Optionally rank with WM_post if enabled
        choose = None
        try:
            if tok_world is not None and model_world is not None:
                choose = _wm_rank_plans(spec, plans, tok_world, model_world)
        except Exception:
            choose = None
        best = (choose if (choose and choose in plans) else min(plans, key=len))
        return (ptxt or "") + "\n# PLAN\n" + best + "\n"
    except Exception:
        return ptxt

def _wm_prior_hint(spec: Dict[str, Any], tok_world, model_world) -> Optional[str]:
    try:
        t = str(spec.get("name", ""))
        sig = str(spec.get("signature", ""))
        desc = str(spec.get("description", "")).strip()
        prompt = (
            "You are a world model prior. Return a minimal JSON with keys: risk_budget (low|medium|high), likely_strategy, complexity.\n"
            f"Task: {t}\n" + (f"Description: {desc}\n" if desc else "") + f"Signature:\n{sig}\n" + "Prior JSON:"
        )
        txt = generate_text(tok_world, model_world, prompt, max_new_tokens=int(os.environ.get("SELFPLAY_WM_TOKENS", "96") or 96))
        return (txt or "").strip()
    except Exception:
        return None

def _wm_rank_plans(spec: Dict[str, Any], plans: List[str], tok_world, model_world) -> Optional[str]:
    """Score plans using world-model head and return the best plan text.

    Expects the model to return JSON: {"success_prob": float, "risk": float}.
    """
    try:
        t = str(spec.get("name", ""))
        sig = str(spec.get("signature", ""))
        desc = str(spec.get("description", "")).strip()
        best_plan = None
        best_score = -1e9
        for p in plans:
            prompt = (
                "You are a world model prior. Rate this plan for the task.\n"
                "Return JSON with fields success_prob (0..1) and risk (0..1).\n"
                f"Task: {t}\n" + (f"Description: {desc}\n" if desc else "") + f"Signature:\n{sig}\n"
                "Plan:\n" + p + "\nJSON:"
            )
            txt = generate_text(tok_world, model_world, prompt, max_new_tokens=int(os.environ.get("SELFPLAY_WM_TOKENS", "96") or 96))
            sp, rk = 0.5, 0.5
            try:
                obj = json.loads((txt or "").strip())
                sp = float(obj.get("success_prob", 0.5))
                rk = float(obj.get("risk", 0.5))
            except Exception:
                # Best-effort regex fallback
                try:
                    m1 = re.search(r"success_prob\D*([01]?(?:\.\d+)?)", str(txt))
                    m2 = re.search(r"risk\D*([01]?(?:\.\d+)?)", str(txt))
                    if m1:
                        sp = float(m1.group(1))
                    if m2:
                        rk = float(m2.group(1))
                except Exception:
                    sp, rk = 0.5, 0.5
            score = float(sp) - float(rk)
            if score > best_score:
                best_score = score
                best_plan = p
        return best_plan
    except Exception:
        return None
    try:
        t = str(spec.get("name", ""))
        sig = str(spec.get("signature", ""))
        desc = str(spec.get("description", "")).strip()
        prompt = (
            "You are a world model prior. Return a minimal JSON with keys: risk_budget (low|medium|high), likely_strategy, complexity.\n"
            f"Task: {t}\n" + (f"Description: {desc}\n" if desc else "") + f"Signature:\n{sig}\n" + "Prior JSON:"
        )
        txt = generate_text(tok_world, model_world, prompt, max_new_tokens=int(os.environ.get("SELFPLAY_WM_TOKENS", "96") or 96))
        return (txt or "").strip()
    except Exception:
        return None
    try:
        lines = code_text.splitlines()
        # Collect top-level import blocks in original order
        import_spans: List[Tuple[int, int]] = []
        for node in getattr(tree, "body", []):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                start = max(1, getattr(node, "lineno", 1))
                end = max(start, getattr(node, "end_lineno", start))
                import_spans.append((start, end))
        # Find the solve() function
        solve_node = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and getattr(node, "name", "") == "solve":
                solve_node = node
                break
        if solve_node is None:
            return None
        s_start = max(1, getattr(solve_node, "lineno", 1))
        s_end = max(s_start, getattr(solve_node, "end_lineno", s_start))
        # Build output: imports (deduped by text) + blank line + solve function block
        chunks: List[str] = []
        seen_import_block: set[str] = set()
        for a, b in import_spans:
            block = "\n".join(lines[a - 1 : b])
            if block.strip() and block not in seen_import_block:
                seen_import_block.add(block)
                chunks.append(block)
        solve_block = "\n".join(lines[s_start - 1 : s_end])
        if chunks:
            chunks.append("")
        chunks.append(solve_block)
        return "\n".join(chunks)
    except Exception:
        return None

def _imports_approved_path() -> Path:
    try:
        return data_path("selfplay", "imports_approved.json")
    except Exception:
        return Path("imports_approved.json")

def _load_approved_imports() -> set[str]:
    try:
        p = _imports_approved_path()
        if p.exists():
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                return set(str(x) for x in obj)
    except Exception:
        pass
    return set()

def _save_approved_imports(s: set[str]) -> None:
    try:
        p = _imports_approved_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(sorted(list(s)), ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass

def _maybe_gate_imports(modules: List[str], require_approval: bool, timeout_sec: int) -> bool:
    """Return True if imports are approved or approval not required; else False."""
    # Hard block: if env requests primitive-only code, reject any imports
    try:
        if str(os.environ.get("SELFPLAY_BLOCK_IMPORTS", "")).strip() not in ("", "0", "false", "False"):
            mods = [m for m in (modules or []) if isinstance(m, str) and m.strip()]
            if mods:
                return False
    except Exception:
        pass
    mods = [m for m in (modules or []) if isinstance(m, str) and m.strip()]
    if not mods:
        return True
    if not require_approval:
        return True
    approved = _load_approved_imports()
    pending = sorted(set(m for m in mods if m not in approved))
    if not pending:
        return True
    try:
        from modules.hitl.approval_queue import ApprovalQueue, ApprovalItem  # type: ignore
        from modules.paths import get_data_root  # type: ignore
        root = get_data_root().parents[0]
        q = ApprovalQueue(root)
        if not q.exists():  # type: ignore[attr-defined]
            return False
        ts = __import__("datetime").datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        meta = {"modules": pending}
        item = ApprovalItem(id=f"imports_{ts}", ts=ts, status="pending", kind="imports", preview_path="", repo="", meta=meta)
        q.write(item)
        dec = q.wait_for_decision(item.id, timeout_sec=int(timeout_sec))
        ok = bool(dec and str(dec.get("decision", "")).lower() in ("approved", "approve"))
        if ok:
            approved.update(pending)
            _save_approved_imports(approved)
        return ok
    except Exception:
        return False

def _policy_reason(code: str) -> str:
    try:
        txt = _strip_triple_quoted(code)
    except Exception:
        txt = code
    try:
        if re.search(r"^\s*(import\s+|from\s+\w+\s+import\s+)(os|sys|subprocess)\b", txt, re.MULTILINE):
            return "disallowed_import"
        if re.search(r"^\s*(exec|eval)\s*\(", txt, re.MULTILINE):
            return "exec_eval"
        if re.search(r"\bopen\s*\(", txt):
            return "file_io"
        if re.search(r"^\s*subprocess\.", txt, re.MULTILINE):
            return "subprocess"
        if re.search(r"while\s*(True|1)\s*:\s*", txt):
            return "infinite_loop"
        # C-style infinite for loops (flagged by is_disallowed)
        if re.search(r"for\s*\(\s*;\s*;\s*\)\s*:\s*", txt):
            return "infinite_loop"
        # Attempts to change recursion limit
        if re.search(r"recursionlimit", txt, re.IGNORECASE):
            return "recursionlimit"
        # Match is_disallowed length threshold (2000 chars)
        if len(code) > 2000:
            return "oversize"
    except Exception:
        pass
    return "unknown"



def _load_ref_model_for_ppo(model: torch.nn.Module, cfg: Dict[str, Any]) -> torch.nn.Module | None:
    """Load a frozen reference model onto selected GPUs (e.g., only 24GB cards).

    Respects:
    - SELFPLAY_PPO_REF_GPU_IDS (e.g., "0,1"), default "0,1".
    - SELFPLAY_PPO_REF_HEADROOM_GIB (int, default 2 GiB headroom per GPU).
    Falls back to deepcopy(model) if loading fails.
    """
    try:
        # Resolve model name
        name = None
        try:
            name = str(getattr(getattr(model, "config", object()), "_name_or_path", "") or "")
        except Exception:
            name = None
        if not name:
            name = str(os.environ.get("SELFPLAY_MODEL", cfg.get("model_name", "")) or cfg.get("model_name", ""))
        if not name:
            return copy.deepcopy(model).eval()
        # Build max_memory for selected GPU ids
        try:
            ids_env = str(os.environ.get("SELFPLAY_PPO_REF_GPU_IDS", "0,1") or "0,1")
            gpu_ids = [int(x) for x in ids_env.split(',') if x.strip().isdigit()]
        except Exception:
            gpu_ids = [0, 1]
        try:
            headroom = int(os.environ.get("SELFPLAY_PPO_REF_HEADROOM_GIB", "2") or 2)
        except Exception:
            headroom = 2
        max_memory: Dict[Any, str] = {}
        if torch.cuda.is_available() and gpu_ids:
            try:
                for i in gpu_ids:
                    props = torch.cuda.get_device_properties(i)
                    total_gib = int(max(1, props.total_memory // (1024**3)))
                    cap = max(1, total_gib - headroom)
                    max_memory[i] = f"{cap}GiB"
                max_memory["cpu"] = os.environ.get("HF_MAX_MEMORY_CPU", "64GiB")
            except Exception:
                max_memory = {}
        # Match dtype to active model
        try:
            torch_dtype = next(model.parameters()).dtype
        except Exception:
            torch_dtype = None
        # Load fresh frozen baseline
        # Import here to avoid importing HF at module import time
        # Use shared HF client to keep loading logic consistent and cached
        from modules.hf_client import HFClient  # type: ignore
        client_ref = HFClient.get_cached(name)
        ref = client_ref.model
        if max_memory:
            try:
                # If a device map/max_memory policy is provided, reinit a model instance respecting it
                from transformers import AutoModelForCausalLM  # type: ignore
                from .paths import get_models_root  # type: ignore
                _cache_dir = str(get_models_root())
                ref = AutoModelForCausalLM.from_pretrained(  # type: ignore
                    name,
                    device_map=("auto" if torch.cuda.is_available() else None),
                    max_memory=max_memory,
                    torch_dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                    **({"cache_dir": _cache_dir} if _cache_dir else {})
                ).eval()
            except Exception:
                pass
        ref.eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        return ref
    except Exception:
        try:
            r = copy.deepcopy(model).eval()
            for p in r.parameters():
                p.requires_grad_(False)
            return r
        except Exception:
            return None

def _normalize_code_candidate(txt: str) -> str | None:
    """Normalize raw model text to a code-only candidate.

    Priority:
    1) First fenced block sans language header
    2) The first def solve(...) block with its indented body
    3) If neither found, return None
    """
    try:
        blk = extract_first_fenced_block(txt)
        if blk is not None and blk.strip():
            return blk.strip()
    except Exception:
        pass
    try:
        s = str(txt)
        lines = s.splitlines()
        # Find the line with def solve(...):
        idx = -1
        for i, ln in enumerate(lines):
            if re.match(r"^\s*def\s+solve\s*\([^)]*\)\s*(?:->\s*[^:]+)?\s*:\s*(?:#.*)?$", ln):
                idx = i
                break
        if idx == -1:
            return None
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
            if re.match(r"^\S", ln) or re.match(r"^def\s+|^class\s+", ln):
                break
            body_lines.append(ln)
            i += 1
        block = "\n".join(body_lines).rstrip()
        # Drop trailing main-guard if somehow included
        block = re.split(r"^\s*if\s+__name__\s*==\s*['\"]__main__['\"]\s*:\s*$", block, maxsplit=1, flags=re.MULTILINE)[0].rstrip()
        return block.strip() if block.strip() else None
    except Exception:
        return None

def _suggest_stdlib_imports(code_text: str) -> str:
    """Heuristically prepend missing stdlib imports for common helpers.

    Safe, minimal, and only for benign modules. No effect if primitive-only/block-imports enabled.
    """
    try:
        # Respect primitive/block-import modes
        if str(os.environ.get("SELFPLAY_BLOCK_IMPORTS", "")).strip() not in ("", "0", "false", "False"):
            return code_text
        if str(os.environ.get("SELFPLAY_IMPORT_SUGGEST", "1")).strip() in ("0", "false", "False"):
            return code_text
    except Exception:
        pass
    txt = code_text
    # Simple text checks to avoid heavy parsing and keep deterministic
    wants: list[str] = []
    lower = txt
    # functools.reduce / lru_cache
    if (re.search(r"\breduce\s*\(", lower) is not None) and ("from functools import reduce" not in txt):
        wants.append("from functools import reduce")
    if (re.search(r"\blru_cache\b", lower) is not None) and ("from functools import lru_cache" not in txt):
        wants.append("from functools import lru_cache")
    # collections.Counter / deque
    if (re.search(r"\bCounter\s*\(", lower) is not None) and ("from collections import Counter" not in txt):
        wants.append("from collections import Counter")
    if (re.search(r"\bdeque\s*\(", lower) is not None) and ("from collections import deque" not in txt):
        wants.append("from collections import deque")
    # heapq
    if ("heapq." in lower or re.search(r"\bheappush\s*\(|\bheappop\s*\(", lower) is not None) and ("import heapq" not in txt):
        wants.append("import heapq")
    # bisect
    if ("bisect." in lower or re.search(r"\bbisect\s*\(", lower) is not None) and ("import bisect" not in txt):
        wants.append("import bisect")
    # math
    if ("math." in lower) and ("import math" not in txt):
        wants.append("import math")
    # itertools
    if ("itertools." in lower) and ("import itertools" not in txt):
        wants.append("import itertools")
    if not wants:
        return code_text
    # Prepend unique imports above the first non-empty line (top-level)
    try:
        wants_uniq = []
        seen = set()
        for w in wants:
            if w not in seen:
                seen.add(w)
                wants_uniq.append(w)
        lines = txt.splitlines()
        first_nz = 0
        for i, ln in enumerate(lines):
            if ln.strip():
                first_nz = i
                break
        new_txt = "\n".join(wants_uniq) + "\n" + ("\n".join(lines[first_nz:]) if lines else txt)
        return new_txt
    except Exception:
        return code_text


def _autofix_reduce_initializer(code_text: str) -> str:
    """Auto-fix common bug: reduce without initializer over additive lambda.

    If we detect patterns like reduce(lambda x, y: x + y, <iter>) with no
    initializer, append ", 0)" to avoid empty-sequence errors (e.g., n=0).
    Conservative: only apply when the lambda contains '+' and not '*', and
    when reduce call appears to have two top-level arguments.
    """
    try:
        txt = code_text
        # Detect if solve signature indicates string argument (e.g., def solve(s:str)->str:)
        try:
            m_sig = re.search(r"^\s*def\s+solve\s*\(\s*([A-Za-z_]\w*)\s*:\s*str\b", txt, flags=re.MULTILINE)
            str_arg = (m_sig.group(1) if m_sig else None)
        except Exception:
            str_arg = None
        # Quick check to avoid unnecessary regex work
        if "reduce(" not in txt:
            return txt
        # Regex to capture reduce(lambda x, y: x + y, <iter>) with two args
        # It avoids nested parentheses greediness by a balanced heuristic up to closing )
        pat = re.compile(r"reduce\(\s*(lambda[^)]*\+[^)]*)\,\s*([^\)]+)\)")
        def repl(m: re.Match[str]) -> str:
            lam = m.group(1)
            it = m.group(2)
            # Only add initializer if lambda looks additive and not multiplicative
            lam_s = lam.replace(" ", "")
            if "+" in lam_s and "*" not in lam_s:
                it_s = it.strip()
                # Heuristics:
                # - If iterable looks like range(...), treat as numeric -> 0
                # - If solve takes a str arg and iterable is that arg, use empty string initializer
                # - Else, default to 0 as safe numeric initializer
                if it_s.startswith("range("):
                    return f"reduce({lam}, {it}, 0)"
                if str_arg and (it_s == str_arg):
                    return f"reduce({lam}, {it}, \"\")"
                return f"reduce({lam}, {it}, 0)"
            return m.group(0)
        new_txt = pat.sub(repl, txt)
        return new_txt
    except Exception:
        return code_text


def _ledger_path() -> Path:
    try:
        return data_path("selfplay", "ledger.md")
    except Exception:
        return Path("ledger.md")


def _ledger_append(line: str) -> None:
    try:
        p = _ledger_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(line.rstrip() + "\n")
    except Exception:
        pass


def _ledger_tail(n: int = 20) -> List[str]:
    try:
        p = _ledger_path()
        if not p.exists():
            return []
        lines = p.read_text(encoding="utf-8").splitlines()[-max(1, int(n)) :]
        return [ln for ln in lines if ln.strip()][: max(1, int(n))]
    except Exception:
        return []

def _negatives_path() -> Path:
    # Allow run-scoped override via env
    try:
        v = os.environ.get("SELFPLAY_NEGATIVES_PATH")
        if v and str(v).strip():
            return Path(str(v)).resolve()
    except Exception:
        pass
    try:
        return data_path("selfplay", "negatives.jsonl")
    except Exception:
        return Path("negatives.jsonl")


def _normalize_failure(text: Any, max_len: int = 120) -> str:
    try:
        s = str(text or "").strip()
        return s[: max_len]
    except Exception:
        return ""



def _write_negative_example(task: str, prompt: str, body: str, rep: Dict[str, Any], policy_reason: Optional[str]) -> None:
    try:
        fam = _normalize_failure((rep or {}).get("first_failure")) or str(policy_reason or "other")
        obj = {
            "task": str(task or ""),
            "family": fam,
            "prompt_head": (prompt or "")[:1000],
            "body_head": (body or "")[:1000],
            "rep": {k: rep.get(k) for k in ("passed", "total", "timeouts", "first_failure", "elapsed_ms") if isinstance(rep, dict)},
        }
        p = _negatives_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _sample_family_negative(family: str) -> Optional[str]:
    try:
        p = _negatives_path()
        if not p.exists():
            return None
        import random as _r  # type: ignore
        bodies: List[str] = []
        for ln in p.read_text(encoding="utf-8").splitlines()[-1000:]:
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if str(obj.get("family", "")) == str(family or ""):
                b = str(obj.get("body_head", ""))
                if b:
                    bodies.append(b)
        return _r.choice(bodies) if bodies else None
    except Exception:
        return None




def _maybe_inject_structured(prompt_text: str, task_name: str, cfg: Dict[str, Any]) -> str:
    try:
        use_struct = str(os.environ.get("SELFPLAY_LEDGER_IN_PROMPT", "0")).strip() not in ("", "0", "false", "False")
    except Exception:
        use_struct = False
    if not use_struct:
        # Optional WM/P/A/V/U scaffold (disabled by default)
        try:
            use_wmpavu = str(os.environ.get("SELFPLAY_STRUCT_WMPAVU", "0")).strip() not in ("", "0", "false", "False")
        except Exception:
            use_wmpavu = False
        if not use_wmpavu:
            return prompt_text
        try:
            # Add commented scaffold so it won't pollute code output
            parts = [prompt_text]
            parts.append(
                "\n" + "\n".join([
                    "# WM: Short working memory bullets for constraints or hints",
                    "# P: High-level plan (2-3 steps max)",
                    "# A: Key actions/transforms to apply to reach the solution",
                    "# V: Self-checks or unit-test-like invariants to verify",
                    "# U: If uncertain, simplify or fall back conservatively",
                ]) + "\n"
            )
            return "".join(parts)
        except Exception:
            return prompt_text
    try:
        ledger_lines = _ledger_tail(int(os.environ.get("SELFPLAY_LEDGER_TAIL", "12") or 12))
        ledger_block = "\n".join(["# LEDGER " + ln for ln in ledger_lines]) if ledger_lines else ""
        stats = {}
        try:
            stats = task_bank_stats(task_name)
        except Exception:
            stats = {}
        try:
            temp = float(os.environ.get("SAMPLING_TEMPERATURE", cfg.get("temperature", 0.2) or 0.2))
        except Exception:
            temp = 0.2
        assim = stats.get("assim_ema")
        assim_n = stats.get("assim_n")
        stats_lines = [
            f"# STATS task={task_name} n={stats.get('n', 0)} wins={stats.get('wins', 0)} ucb={round(float(stats.get('ucb', 0.0) or 0.0), 3)}",
            f"# STATS assim_ema={round(float(assim or 0.0),3)} assim_n={int(assim_n or 0)}",
            f"# STATS n_samples={int(cfg.get('n_samples', 8))} temp={temp} wm_rank={bool(cfg.get('wm_plan_rank', False))}",
        ]
        stats_block = "\n".join(stats_lines)
        parts = [prompt_text]
        if ledger_block:
            parts.append("\n" + ledger_block)
        parts.append("\n" + stats_block + "\n")
        # Optional WM/P/A/V/U scaffold coupled with ledger
        try:
            use_wmpavu = str(os.environ.get("SELFPLAY_STRUCT_WMPAVU", "0")).strip() not in ("", "0", "false", "False")
        except Exception:
            use_wmpavu = False
        if use_wmpavu:
            parts.append(
                "".join([
                    "# WM: Short working memory bullets for constraints or hints\n",
                    "# P: High-level plan (2-3 steps max)\n",
                    "# A: Key actions/transforms to apply to reach the solution\n",
                    "# V: Self-checks or unit-test-like invariants to verify\n",
                    "# U: If uncertain, simplify or fall back conservatively\n",
                ])
            )
        return "".join(parts)
    except Exception:
        return prompt_text

def episode_loop(cfg: Dict[str, Any]) -> None:
    # Default-enable AGI features: meta, WM prior, approval, meta-optimizer
    try:
        if cfg.get("apply_meta") is None:
            cfg["apply_meta"] = True
        if cfg.get("meta_state") is None:
            cfg["meta_state"] = str(data_path("sandbox", "tmp", "meta_state.json"))
        if cfg.get("wm_plan_rank") is None:
            cfg["wm_plan_rank"] = True
        if not cfg.get("wm_model"):
            cfg["wm_model"] = _resolve_best_wm_model_path()
        if cfg.get("require_approval") is None:
            cfg["require_approval"] = False
        if bool(cfg.get("enable_metaopt", True)):
            os.environ.setdefault("AGI_METAOPT", "1")
        # Default-enable optional features unless explicitly disabled by env/cfg
        os.environ.setdefault("SELFPLAY_ENABLE_MODEL_TASKGEN", "1")
        os.environ.setdefault("SELFPLAY_TASK_EXPLORE_P", "0.6")
        os.environ.setdefault("SELFPLAY_LEDGER_IN_PROMPT", "0")
        os.environ.setdefault("SELFPLAY_USE_VERIFIER_PRECHECK", "1")
        os.environ.setdefault("SELFPLAY_USE_VERIFIER", "1")
        os.environ.setdefault("SELFPLAY_ADAPTIVE_MODE", "1")
        # Unified enable-all (default on): turn on decode policies unless explicitly disabled
        os.environ.setdefault("SELFPLAY_ENABLE_ALL", "1")
        try:
            _ena_all = str(os.environ.get("SELFPLAY_ENABLE_ALL", "1")).strip().lower() not in ("", "0", "false", "no", "off")
        except Exception:
            _ena_all = True
        if _ena_all:
            os.environ.setdefault("SELFPLAY_BEAM_VERIFY", "1")
            os.environ.setdefault("SELFPLAY_SPECULATIVE", "1")
            os.environ.setdefault("SELFPLAY_EARLY_EXIT", "1")
        # Lower-cost defaults for subset precheck and per-test timeout to reduce CPU load
        os.environ.setdefault("SELFPLAY_PRECHECK_K", "2")
        os.environ.setdefault("SELFPLAY_TEST_TIMEOUT_SEC", "1.0")
        # Healing default on
        if cfg.get("heal_mode") is None:
            cfg["heal_mode"] = True
        # Code memory default off unless explicitly enabled
        if cfg.get("use_code_memory") is None:
            cfg["use_code_memory"] = False
        # Gradient-free assimilation mode default OFF unless explicitly enabled via env
        if cfg.get("gradient_free") is None:
            try:
                _gf = os.environ.get("SELFPLAY_GRADIENT_FREE")
                if _gf is None or str(_gf).strip() == "":
                    cfg["gradient_free"] = False
                else:
                    cfg["gradient_free"] = (str(_gf).strip().lower() not in ("0", "false", "no", "off"))
            except Exception:
                cfg["gradient_free"] = False
        # Inner/outer loop defaults for gradient-free reasoning
        try:
            if cfg.get("inner_n") is None:
                cfg["inner_n"] = int(os.environ.get("SELFPLAY_INNER_N", "3") or 3)
            if cfg.get("budget_K") is None:
                cfg["budget_K"] = int(os.environ.get("SELFPLAY_BUDGET_K", "3") or 3)
            if cfg.get("tol") is None:
                cfg["tol"] = float(os.environ.get("SELFPLAY_TOL", "1e-3") or 1e-3)
            if cfg.get("min_steps") is None:
                cfg["min_steps"] = int(os.environ.get("SELFPLAY_MIN_STEPS", "1") or 1)
            if cfg.get("patience") is None:
                cfg["patience"] = int(os.environ.get("SELFPLAY_PATIENCE", "1") or 1)
            if cfg.get("ema_alpha") is None:
                cfg["ema_alpha"] = float(os.environ.get("SELFPLAY_EMA_ALPHA", "0.3") or 0.3)
        except Exception:
            pass
    except Exception:
        pass
    # Initialize default safelist for import approval if enabled and list empty
    try:
        if bool(cfg.get("require_import_approval", False)):
            approved = _load_approved_imports()
            if not approved:
                safelist = {
                    "functools","collections","itertools","math","heapq","bisect","operator","statistics","typing"
                }
                _save_approved_imports(set(safelist))
    except Exception:
        pass
    # Optional: apply meta-controller state (ToT, temperature, budgets) like dev loop
    if bool(cfg.get("apply_meta", False)):
        try:
            mpath = str(cfg.get("meta_state", str(data_path("sandbox", "tmp", "meta_state.json"))))
            m = json.loads(Path(mpath).read_text(encoding="utf-8"))
            os.environ["PLANNER_TOT"] = "1" if bool(m.get("enable_tot", False)) else "0"
            os.environ["SAMPLING_TEMPERATURE"] = str(float(m.get("sampling_temperature", 0.2)))
            os.environ["PLANNER_STEP_BUDGET"] = str(int(m.get("planner_step_budget", 1)))
        except Exception:
            pass
    # Optional CodeMemory integration (episodic/code memory)
    code_mem = None
    code_mem_dir = None
    try:
        if bool(cfg.get("use_code_memory", False)):
            from modules.code_memory import CodeMemory  # type: ignore
            code_mem_dir = str(cfg.get("code_memory_dir", str(data_path("memory"))))
            code_mem = CodeMemory.load(code_mem_dir)
    except Exception:
        code_mem = None
        code_mem_dir = None
    tok, model = load_seed(cfg)
    # Optionally load adapter weights from checkpoint path if present (persist improvements across runs)
    try:
        ckpt_p = str(cfg.get("ckpt_path", "") or "").strip()
        if ckpt_p and Path(ckpt_p).exists():
            try:
                _ = load_adapters(model, ckpt_p)
            except Exception:
                pass
    except Exception:
        pass
    # Log trainable parameter count and adapter rank once
    try:
        trainable_params = int(sum(int(p.numel()) for p in model.parameters() if p.requires_grad))
    except Exception:
        trainable_params = -1
    adapter_r = None
    try:
        for _n, _m in model.named_modules():
            if isinstance(_m, torch.nn.Linear) and hasattr(_m, "A"):
                adapter_r = int(getattr(_m, "A").shape[0])  # type: ignore[attr-defined]
                break
    except Exception:
        adapter_r = None
    # Optional World Model prior for reranking
    wm_prior = None
    try:
        wm_path = str(cfg.get("wm_model", "") or "").strip()
        if wm_path and Path(wm_path).exists():
            from modules.world_model_api import WorldModelPrior  # type: ignore
            wm_prior = WorldModelPrior.load(wm_path)
    except Exception:
        wm_prior = None
    try:
        default_mem_path = str(data_path("progress.jsonl"))
    except Exception:
        default_mem_path = "progress.jsonl"
    mem = Memory(cfg.get("mem_path", default_mem_path))
    try:
        mem.log({"init": True, "trainable_params": trainable_params, "adapter_r": adapter_r})
    except Exception:
        pass
    curr = Curriculum()
    # Seed control (reproducibility)
    try:
        seed = cfg.get("seed")
        if seed is None:
            v = os.environ.get("SELFPLAY_SEED")
            seed = int(v) if v is not None and str(v).strip() != "" else None
        if seed is not None:
            s = int(seed)
            import random as _rnd  # type: ignore
            _rnd.seed(s)
            try:
                import numpy as _np  # type: ignore
                _np.random.seed(s)
            except Exception:
                pass
            try:
                torch.manual_seed(s)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(s)
            except Exception:
                pass
    except Exception:
        pass
    step = 0
    dev_fail_count = 0
    last_pass_ratio: Optional[float] = None
    max_steps = int(cfg.get("max_steps", int(os.environ.get("SELFPLAY_MAX_STEPS", "0") or 0)))
    stop_file = str(cfg.get("stop_file", str(data_path("sandbox", "tmp", "selfplay.stop"))))
    # Evolution mode: run evolutionary self-play loop, then return
    try:
        if bool(cfg.get("evolution_mode", False)):
            evolution_loop(tok, model, mem, cfg)
            return
    except Exception:
        pass
    # task bank and summary helpers moved to tasks_bank.py

    # Track recent tasks to avoid immediate repeats
    try:
        _cooldown_n = int(os.environ.get("SELFPLAY_TASK_COOLDOWN", "5") or 5)
    except Exception:
        _cooldown_n = 5
    recent_tasks = deque(maxlen=max(1, _cooldown_n))
    while True:
        # Optional retention probe: periodically replay older tasks without training
        try:
            ret_every = int(os.environ.get("SELFPLAY_RETENTION_EVERY", "0") or 0)
        except Exception:
            ret_every = 0
        if ret_every > 0 and step > 0 and (step % ret_every == 0):
            try:
                bank = task_bank_load()
                old = [v for v in bank.values() if isinstance(v.get("spec"), dict)]
                if old:
                    old_sorted = sorted(old, key=lambda x: int(x.get("last_ts", 0)))
                    spec = old_sorted[0]["spec"]
                    base_prompt = render_prompt(spec)
                    task_name = str(spec.get("name", ""))
                    ptxt = base_prompt
                    # Optional: planner/world-model heads with adapter bank routing
                    try:
                        _root_repo = Path(__file__).resolve().parents[2]
                        _bank_name = (os.environ.get("SELFPLAY_ADAPTER_BANK") or "selfplay").strip()
                        bank = pick_from_bank(_root_repo, _bank_name)
                        if not bank:
                            raise RuntimeError(f"adapter_bank_not_found: '{_bank_name}'")
                    except Exception as _e:
                        raise RuntimeError(f"adapter_bank_required: set SELFPLAY_ADAPTER_BANK to a valid bank (got error: {_e})")
                    # World-model prior (pre) and planner head (defaults ON)
                    try:
                        # Prepare role adapters
                        plan_adap = bank.get("planner")
                        world_adap = bank.get("world")
                        tok_pl, mdl_pl = (AdapterCache.get(cfg["model_name"], plan_adap) if plan_adap else (tok, model))
                        tok_wm, mdl_wm = (AdapterCache.get(cfg["model_name"], world_adap) if world_adap else (tok, model))
                        # WM_pre prior JSON
                        prior_json = _wm_prior_hint(spec, tok_wm, mdl_wm)
                        # Planner prompt with prior context; pass world head for WM_post ranking
                        ptxt = _maybe_plan_prompt(ptxt, spec, tok_pl, mdl_pl, cfg, prior_json=prior_json, tok_world=tok_wm, model_world=mdl_wm)
                    except Exception:
                        ptxt = ptxt
                    # Optional Memory Service augmentation for retention probes
                    try:
                        if bool(cfg.get("use_memory", False)):
                            try:
                                from modules.memory.service import MemoryAugmentConfig, augment_observation  # type: ignore
                                mem_cfg = MemoryAugmentConfig(
                                    use_memory=True,
                                    mem_path=str(cfg.get("episodic_mem_path", "") or "") or None,
                                    mem_topk=int(cfg.get("episodic_mem_topk", 3)),
                                    mem_recency=float(cfg.get("episodic_mem_recency", 0.0)),
                                    mem_query=str(cfg.get("episodic_mem_query", "") or "") or None,
                                    index_k=int(cfg.get("index_k", 0)),
                                    index_path=str(cfg.get("index_path", "") or "") or None,
                                )
                                obs = {"kind": "code", "content": base_prompt, "meta": {}}
                                from modules.paths import get_data_root  # type: ignore
                                root_dir = get_data_root().parents[0]
                                obs_aug, _, _ = augment_observation(obs, root_dir, mem_cfg)
                                mem_lines: List[str] = []
                                for txt in (obs_aug.get("memory", []) if isinstance(obs_aug, dict) else []):
                                    if not txt:
                                        continue
                                    for ln in str(txt).splitlines()[:40]:
                                        mem_lines.append("# MEM " + ln)
                                if mem_lines:
                                    ptxt = base_prompt + "\n\n" + "\n".join(mem_lines) + "\n"
                            except Exception:
                                ptxt = base_prompt
                    except Exception:
                        ptxt = base_prompt
                    try:
                        ptxt = _maybe_inject_structured(ptxt, task_name, cfg)
                    except Exception:
                        pass
                    # One-shot probe, small n to keep cost low
                    cands = sample(tok, model, ptxt, n=1, max_new_tokens=int(cfg.get("max_tokens", 256)), stop=["```"])
                    ok_r, rep_r = (False, {"passed": 0, "total": len(spec.get("tests", []))})
                    if cands:
                        code0 = cands[0]
                        # Syntax precheck
                        try:
                            _ = ast.parse(code0.lstrip("\ufeff"))
                            syn_ok = True
                        except Exception:
                            syn_ok = False
                        if syn_ok:
                            ok_r, rep_r = run_and_test(code0, spec)
                    mem.log({
                        "step": step,
                        "mode": "retention",
                        "level": curr.level,
                        "task": task_name,
                        "status": ("pass" if ok_r else "fail"),
                        "rep": rep_r,
                    })
                    step += 1
                    # Proceed to next iteration; do not train or adjust curriculum from retention
                    continue
            except Exception:
                pass
        level_before = curr.level
        if cfg.get("dev_repo"):
            # Ensure local repo exists when using default/specified local path
            try:
                repo_uri = str(cfg.get("dev_repo"))
                repo_uri = _ensure_local_repo(repo_uri)
                cfg["dev_repo"] = repo_uri
            except Exception:
                pass
            # Compose dev loop args with optional WM/approval flags
            user_args = str(cfg.get("dev_args", "") or "").strip()
            glue: List[str] = []
            try:
                if bool(cfg.get("wm_plan_rank", False)):
                    glue.append("--wm-plan-rank")
                wm_model = str(cfg.get("wm_model", "") or "").strip()
                if wm_model:
                    glue.extend(["--wm-model", wm_model])
                if bool(cfg.get("require_approval", False)):
                    glue.append("--require-approval")
            except Exception:
                pass
            extra = " ".join([t for t in [user_args, " ".join(glue)] if t]).strip()
            # Fallback logic: if repo is not usable, skip to code-body this step
            repo_uri = str(cfg.get("dev_repo"))
            if not _is_local_repo_usable(repo_uri):
                ok = False
                info = {"returncode": 2, "stdout": "", "stderr": "repo_unusable"}
            else:
                ok, info = _dev_episode(str(cfg["dev_repo"]), extra_args=extra)
            # Capture first non-empty stderr line for easier debugging
            try:
                stderr_txt = str(info.get("stderr", "") or "")
                first_stderr_line = next((ln for ln in stderr_txt.splitlines() if ln.strip()), "")
            except Exception:
                first_stderr_line = ""
            mem.log({
                "step": step,
                "mode": "dev",
                "level": level_before,
                "status": ("pass" if ok else "fail"),
                "info": {
                    "rc": info.get("returncode", 0),
                    "stdout_tail": info.get("stdout", "")[-400:],
                    "stderr_tail": info.get("stderr", "")[-200:],
                    "stderr_head": first_stderr_line,
                },
            })
            # Simple reward signal: 1.0 on success, else 0.0
            curr.observe(pass1=bool(ok), score=(1.0 if ok else 0.0))
            # Track failures to trigger temporary fallback to code-body
            if ok:
                dev_fail_count = 0
                # proceed; skip fallback
            else:
                dev_fail_count += 1
                # If repo unusable or consecutive failures exceed 3, run one code-body episode this step
                if (not _is_local_repo_usable(repo_uri)) or (dev_fail_count >= 3):
                    # Backoff: temporarily reduce curriculum level to stabilize
                    try:
                        if curr.level > 0:
                            curr.level -= 1
                            curr._since_change = 0
                    except Exception:
                        pass
                    # Run one code-body episode immediately to keep progress moving
                    spec = sample_task(curr.level)
                    base_prompt = render_prompt(spec)
                    task_name = str(spec.get("name", ""))
                    ptxt = base_prompt
                    try:
                        if bool(cfg.get("use_memory", False)):
                            from modules.memory.service import MemoryAugmentConfig, augment_observation  # type: ignore
                            mem_cfg = MemoryAugmentConfig(use_memory=True, mem_path=str(cfg.get("episodic_mem_path", "") or "") or None, mem_topk=int(cfg.get("episodic_mem_topk", 3)), mem_recency=float(cfg.get("episodic_mem_recency", 0.0)), mem_query=str(cfg.get("episodic_mem_query", "") or "") or None, index_k=int(cfg.get("index_k", 0)), index_path=str(cfg.get("index_path", "") or "") or None)
                            obs = {"kind": "code", "content": base_prompt, "meta": {}}
                            from modules.paths import get_data_root  # type: ignore
                            root_dir = get_data_root().parents[0]
                            obs_aug, _, _ = augment_observation(obs, root_dir, mem_cfg)
                            mem_lines: List[str] = []
                            for txt in (obs_aug.get("memory", []) if isinstance(obs_aug, dict) else []):
                                if not txt:
                                    continue
                                for ln in str(txt).splitlines()[:40]:
                                    mem_lines.append("# MEM " + ln)
                            if mem_lines:
                                ptxt = base_prompt + "\n\n" + "\n".join(mem_lines) + "\n"
                    except Exception:
                        ptxt = base_prompt
                    # Optional structured injection (ledger + stats)
                    try:
                        ptxt = _maybe_inject_structured(ptxt, task_name, cfg)
                    except Exception:
                        pass
                    cands = sample(tok, model, ptxt, n=int(cfg.get("n_samples", 8)), max_new_tokens=int(cfg.get("max_tokens", 256)), stop=["```"])
                    results: List[Tuple[str, str, Dict[str, Any]]] = []
                    # Telemetry counters
                    total = len(cands)
                    rejected = 0
                    evaluated = 0
                    timeouts = 0
                    prompt_head_fb = (ptxt or "")
                    for idx, code in enumerate(cands):
                        # Prefilter: allow body-only or fenced code; only reject truly empty snippets
                        try:
                            first_line = next((ln for ln in (code or "").splitlines() if ln.strip()), "")
                        except Exception:
                            first_line = ""
                        if not first_line:
                            rejected += 1
                            results.append(("reject", code, {"reason": "empty_code", "score": 0.0}))
                            try:
                                mem.log({
                                    "step": step,
                                    "mode": "arena",
                                    "cand": int(idx),
                                    "status": "reject",
                                    "policy_reason": "empty_code",
                                    "prompt_head": prompt_head_fb,
                                    "code_head": (code or ""),
                                })
                            except Exception:
                                pass
                            try:
                                if bool(cfg.get("log_console", False)):
                                    print(f"[selfplay] cand[{idx}] reject reason=empty_code")
                            except Exception:
                                pass
                            continue
                        # Policy check should consider the actual code, not trailing prose/explanations
                        code_for_policy = code.lstrip("\ufeff")
                        try:
                            if code_for_policy.count("```") >= 2:
                                s = code_for_policy
                                first_nl = s.find("\n")
                                next_fence = s.find("```", first_nl + 1) if first_nl != -1 else -1
                                fence_end = next_fence if next_fence != -1 else s.rfind("```")
                                if first_nl != -1 and fence_end != -1 and fence_end > first_nl:
                                    inner = s[first_nl + 1:fence_end]
                                    lines = inner.splitlines()
                                    if lines and re.match(r"^[a-zA-Z0-9_+-]+$", lines[0].strip()):
                                        inner = "\n".join(lines[1:])
                                    code_for_policy = inner.strip()
                        except Exception:
                            pass
                        # Drop common non-code separators and language headers
                        try:
                            cleaned_lines_pf: List[str] = []
                            for ln in code_for_policy.splitlines():
                                s = ln.strip()
                                if not s:
                                    cleaned_lines_pf.append(ln)
                                    continue
                                if s.startswith("```"):
                                    continue
                                if s.lower() in ("python", "python3"):
                                    continue
                                if re.match(r"^[-=]{3,}$", s):
                                    continue
                                cleaned_lines_pf.append(ln)
                            code_for_policy = "\n".join(cleaned_lines_pf)
                        except Exception:
                            pass
                        if is_disallowed(code_for_policy):
                            rejected += 1
                            results.append(("reject", code, {"reason": "policy", "policy_reason": _policy_reason(code_for_policy), "score": 0.0}))
                            try:
                                mem.log({
                                    "step": step,
                                    "mode": "arena",
                                    "cand": int(idx),
                                    "status": "reject",
                                    "policy_reason": _policy_reason(code_for_policy),
                                    "prompt_head": prompt_head_fb,
                                    "code_head": (code or ""),
                                })
                            except Exception:
                                pass
                            try:
                                if bool(cfg.get("log_console", False)):
                                    print(f"[selfplay] cand[{idx}] reject reason=policy:{_policy_reason(code_for_policy)}")
                            except Exception:
                                pass
                            continue
                # HITL import approval gate (fallback arena path)
                try:
                    # Sanitize candidate code to extract imports from fenced block as well
                    _code_eval_pre = code.lstrip("\ufeff")
                    try:
                        if _code_eval_pre.count("```") >= 2:
                            _parts_e = _code_eval_pre.split("```")
                            _inner_e = _parts_e[1] if len(_parts_e) > 1 else ""
                            if _inner_e:
                                _lines_e = _inner_e.splitlines()
                                if _lines_e and re.match(r"^[a-zA-Z0-9_+-]+$", _lines_e[0].strip()):
                                    _inner_e = "\n".join(_lines_e[1:])
                                _code_eval_pre = _inner_e.strip()
                        _cleaned_lines_e: List[str] = []
                        for _ln in _code_eval_pre.splitlines():
                            _s_e = _ln.strip()
                            if not _s_e:
                                _cleaned_lines_e.append(_ln); continue
                            if _s_e.startswith("```"):
                                continue
                            if _s_e.lower() in ("python", "python3"):
                                continue
                            if re.match(r"^[-=]{3,}$", _s_e):
                                continue
                            _cleaned_lines_e.append(_ln)
                        _code_eval_pre = "\n".join(_cleaned_lines_e)
                    except Exception:
                        pass
                    _mods_union = sorted(set((_extract_imports(code) or []) + (_extract_imports(_code_eval_pre) or [])))
                    if not _maybe_gate_imports(_mods_union, bool(cfg.get("require_import_approval", False)), int(cfg.get("approval_timeout", 60))):
                        rejected += 1
                        results.append(("reject", code, {"reason": "imports_unapproved", "score": 0.0}))
                        try:
                            mem.log({
                                "step": step,
                                "mode": "arena",
                                "fallback": True,
                                "cand": int(idx),
                                "status": "reject",
                                "policy_reason": "imports_unapproved",
                                "prompt_head": prompt_head_fb,
                                "code_head": (code or ""),
                            })
                        except Exception:
                            pass
                        try:
                            if bool(cfg.get("log_console", False)):
                                print(f"[selfplay] cand[{idx}] reject reason=imports_unapproved")
                        except Exception:
                            pass
                        continue
                except Exception:
                    pass
                # Evaluate sanitized first fenced code block (preserves imports) to avoid trailing prose/fences
                try:
                    code_eval = code.lstrip("\ufeff")
                    if code_eval.count("```") >= 2:
                        parts_e = code_eval.split("```")
                        inner_e = parts_e[1] if len(parts_e) > 1 else ""
                        if inner_e:
                            lines_e = inner_e.splitlines()
                            if lines_e and re.match(r"^[a-zA-Z0-9_+-]+$", lines_e[0].strip()):
                                inner_e = "\n".join(lines_e[1:])
                            code_eval = inner_e.strip()
                    # Drop separators/language headers that break parsing
                    cleaned_lines_e: List[str] = []
                    for ln in code_eval.splitlines():
                        s_e = ln.strip()
                        if not s_e:
                            cleaned_lines_e.append(ln)
                            continue
                        if s_e.startswith("```"):
                            continue
                        if s_e.lower() in ("python", "python3"):
                            continue
                        if re.match(r"^[-=]{3,}$", s_e):
                            continue
                        cleaned_lines_e.append(ln)
                    code_eval = "\n".join(cleaned_lines_e)
                    code_eval = _suggest_stdlib_imports(_autofix_reduce_initializer(code_eval))
                except Exception:
                    code_eval = code
                ok2, rep2 = run_and_test(code_eval, spec)
                evaluated += 1
                sc2 = float(rep2.get("passed", 0)) / float(max(1, rep2.get("total", 1))) if isinstance(rep2, dict) else 0.0
                try:
                    timeouts += int(rep2.get("timeouts", 0)) if isinstance(rep2, dict) else 0
                except Exception:
                    pass
                meta2: Dict[str, Any] = {"rep": rep2, "score": sc2, "elapsed_ms": rep2.get("elapsed_ms") if isinstance(rep2, dict) else None}
                # Enrich governed meta fields for reward consistency
                try:
                    meta2.setdefault("diff_loc", float(0.0))
                    meta2.setdefault("risk_score", float(meta2.get("v_risk", 0.0) or 0.0))
                    meta2.setdefault("lint_score", float(0.0))
                    meta2.setdefault("perf_delta", float(0.0))
                except Exception:
                    pass
                # Compute composite reward
                rew, comps = _compute_reward(meta2)
                meta2["reward"] = float(rew)
                meta2["reward_components"] = comps
                results.append(("ok" if ok2 else "fail", code, meta2))
                try:
                    mem.log({
                        "step": step,
                        "mode": "arena",
                        "cand": int(idx),
                        "status": ("ok" if ok2 else "fail"),
                        "score": float(sc2),
                        "reward": float(rew),
                        "reward_components": comps,
                        "prompt_head": prompt_head_fb,
                        "code_head": (code or ""),
                        "rep": {
                            "passed": rep2.get("passed") if isinstance(rep2, dict) else None,
                            "total": rep2.get("total") if isinstance(rep2, dict) else None,
                            "timeouts": rep2.get("timeouts") if isinstance(rep2, dict) else None,
                            "first_failure": rep2.get("first_failure") if isinstance(rep2, dict) else None,
                            "elapsed_ms": rep2.get("elapsed_ms") if isinstance(rep2, dict) else None,
                        },
                        "governance": {
                            "task_id": task_name,
                            "seed_hash": None,
                            "repo_hash": None,
                            "plan_txt": None,
                            "retrieval_ctx_hashes": [],
                            "patch": None,
                            "patch_stats": {"loc": 0, "files": 1, "risk": meta2.get("risk_score", 0.0)},
                            "tests_passed": bool(ok2),
                            "flaky_flag": False,
                            "verifier_suite": {"lint": meta2.get("lint_score", 0.0), "sa": 0.0, "sec": 0.0, "style": 0.0},
                            "time_budget": {"max_steps": int(cfg.get("inner_n", 1)), "timeouts_s": float(os.environ.get("SELFPLAY_TEST_TIMEOUT_SEC", "2.5") or 2.5)},
                            "tool_calls": [],
                            "env_fingerprint": sys.version.split(" ")[0],
                        },
                    })
                    try:
                        if bool(cfg.get("log_console", False)):
                            passed = int(rep2.get("passed", 0)) if isinstance(rep2, dict) else 0
                            total = int(rep2.get("total", 0)) if isinstance(rep2, dict) else 0
                            v_risk = float(meta2.get("v_risk", 0.0) or 0.0)
                            v_sp = float(meta2.get("v_sp", 0.0) or 0.0)
                            print(f"[selfplay] cand[{idx}] status={'ok' if ok2 else 'fail'} score={sc2:.3f} reward={rew:.3f} pass={passed}/{total} v_risk={v_risk:.3f} v_sp={v_sp:.3f}")
                    except Exception:
                        pass
                    # Persist failure-family negative example for future contrastive mining
                    try:
                        if not ok2:
                            _write_negative_example(task_name, ptxt, code, rep2, None)
                    except Exception:
                        pass
                except Exception:
                    pass
                    try:
                        logger = get_prompt_logger("selfplay", bool(cfg.get("log_prompts", False)))
                        logger.log_text("telemetry", json.dumps({"candidates": total, "rejected": rejected, "evaluated": evaluated, "timeouts": timeouts, "fallback": True}))
                    except Exception:
                        pass
                    # Per-step summary for fallback arena
                    try:
                        pass_count = int(sum(1 for r in results if r[0] == "ok"))
                        fail_count = int(sum(1 for r in results if r[0] == "fail"))
                        mem.log({
                            "step": step,
                            "mode": "arena_summary",
                            "level": level_before,
                            "fallback": True,
                            "counts": {"candidates": total, "rejected": rejected, "evaluated": evaluated, "timeouts": timeouts, "pass": pass_count, "fail": fail_count},
                        })
                        # Append compact ledger and meta-credit entries
                        try:
                            pr = (float(pass_count) / float(max(1, evaluated))) if isinstance(evaluated, int) else 0.0
                            _ledger_append(f"step={step}\tL={level_before}\ttask={task_name}\tpass={pass_count}/{evaluated}\trejected={rejected}\ttimeouts={timeouts}\tpr={round(pr,3)}\tfallback=1")
                            try:
                                temp = float(os.environ.get("SAMPLING_TEMPERATURE", cfg.get("temperature", 0.2) or 0.2))
                            except Exception:
                                temp = 0.2
                            credit = {
                                "step": int(step),
                                "level": int(level_before),
                                "task": task_name,
                                "pass_ratio": pr,
                                "delta_pass_ratio": (None if (last_pass_ratio is None) else (pr - float(last_pass_ratio))),
                                "n_samples": int(cfg.get("n_samples", 8)),
                                "temperature": float(temp),
                                "heal_mode": bool(cfg.get("heal_mode", True)),
                                "wm_plan_rank": bool(cfg.get("wm_plan_rank", False)),
                                "fallback": True,
                            }
                            _mc_env = os.environ.get("SELFPLAY_META_CREDIT_PATH")
                            mpath = Path(_mc_env).resolve() if (_mc_env and str(_mc_env).strip()) else data_path("selfplay", "meta_credit.jsonl")
                            mpath.parent.mkdir(parents=True, exist_ok=True)
                            with mpath.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(credit, ensure_ascii=False) + "\n")
                            last_pass_ratio = pr
                        except Exception:
                            pass
                    except Exception:
                        pass
                    if not results:
                        # Ensure at least one evaluable candidate to avoid -1/null telemetry
                        results = [("fail", "pass", {"rep": {"passed": 0, "total": len(spec.get("tests", []))}, "score": 0.0})]
                    winners2 = [r for r in results if r[0] == "ok"]
                    if winners2:
                        best2 = max(winners2, key=lambda r: r[2]["score"])
                        last_loss2 = sft_step(tok, model, ptxt, best2[1], lr=float(cfg.get("lr", 1e-4)), steps=int(cfg.get("train_steps", 10)), mem=mem)
                        try:
                            healed_flag = bool(best2[2].get("healed", False))
                        except Exception:
                            healed_flag = False
                        mem.log({"step": step, "mode": "arena", "level": level_before, "status": "pass", "score": float(best2[2]["score"]), "train_loss": (float(last_loss2) if last_loss2 is not None else None), "fallback": True, "healed": healed_flag})
                        curr.observe(pass1=True, score=float(best2[2]["score"]))
                        try:
                            task_bank_update(task_name, passed=True)
                        except Exception:
                            pass
                    else:
                        worst2 = min(results, key=lambda r: r[2].get("score", -1.0)) if results else ("fail", "", {"score": -1.0})
                        last_neg2 = None
                        if worst2[1]:
                            last_neg2 = contrastive_step(tok, model, ptxt, neg=worst2[1], lr=float(cfg.get("lr", 1e-4)), steps=int(cfg.get("neg_steps", 3)), mem=mem)
                        mem.log({"step": step, "mode": "arena", "level": level_before, "status": "fail", "score": float(worst2[2].get("score", -1.0)), "train_loss": (float(last_neg2) if last_neg2 is not None else None), "fallback": True})
                        curr.observe(pass1=False, score=float(worst2[2].get("score", -1.0)))
                        try:
                            task_bank_update(task_name, passed=False)
                        except Exception:
                            pass
                    # Continue to next iteration after fallback
                    step += 1
                    try:
                        if max_steps > 0 and step >= max_steps:
                            break
                        if stop_file and Path(stop_file).exists():
                            break
                    except Exception:
                        pass
                    continue
        else:
            # Choose task source: model-driven when enabled, else static sampler
            # Default ON for best performance unless explicitly disabled via env
            use_model_tasks = True
            try:
                # Prefer SELFPLAY_ENABLE_MODEL_TASKGEN if set; fallback to legacy var
                flag = os.environ.get("SELFPLAY_ENABLE_MODEL_TASKGEN")
                if flag is not None and str(flag).strip() != "":
                    use_model_tasks = str(flag).strip() not in ("0", "false", "False")
                else:
                    legacy = os.environ.get("SELFPLAY_MODEL_TASKS")
                    if legacy is not None and str(legacy).strip() != "":
                        use_model_tasks = bool(int(legacy))
            except Exception:
                use_model_tasks = True
            if use_model_tasks:
                # Prefer LLM-driven foundry selection; fallback to model-generated reference
                try:
                    tag_env = str(os.environ.get("SELFPLAY_TASK_TAGS", "")).strip()
                    want_tags = [s.strip() for s in tag_env.split(",") if s.strip()] if tag_env else []
                    # Helper: pick from bank with bins, top-k random, and cooldown
                    def _pick_from_bank_with_bins(bank: Dict[str, Any]) -> Dict[str, Any] | None:
                        try:
                            wb = str(os.environ.get("SELFPLAY_REPLAY_BINS", "0.4,0.4,0.2")).split(",")
                            w_fresh, w_recent, w_long = [float(wb[i]) if i < len(wb) else 0.0 for i in range(3)]
                        except Exception:
                            w_fresh, w_recent, w_long = 0.4, 0.4, 0.2
                        try:
                            topk = int(os.environ.get("SELFPLAY_REPLAY_TOPK", "5") or 5)
                        except Exception:
                            topk = 5
                        import random as _r  # type: ignore
                        r = _r.random()
                        cum_fresh = max(0.0, w_fresh)
                        cum_recent = cum_fresh + max(0.0, w_recent)
                        picked = "fresh"
                        if r < cum_fresh:
                            picked = "fresh"
                        elif r < cum_recent:
                            picked = "recent"
                        else:
                            picked = "longtail"
                        if (not bank) or picked == "fresh":
                            return None
                        entries = [v for v in bank.values() if isinstance(v.get("spec"), dict)]
                        if not entries:
                            return None
                        if picked == "recent":
                            entries.sort(key=lambda x: (-(int(x.get("n", 0))), float(x.get("wins", 0)) / float(max(1, int(x.get("n", 0))))) )
                        else:
                            entries.sort(key=lambda x: (int(x.get("n", 0)), int(x.get("wins", 0))))
                        pool = entries[: max(1, topk)]
                        # Cooldown filter
                        cooled = [e for e in pool if str(e.get("name", "")) not in set(recent_tasks)]
                        # If cooldown filters out everything, signal to fall back to fresh path
                        if not cooled:
                            return None
                        pick = _r.choice(cooled)
                        return pick.get("spec") if isinstance(pick.get("spec"), dict) else None

                    # Attempt to pick with cooldown avoidance; fallback to foundry selection
                    spec = None
                    tries = 3
                    while tries > 0 and spec is None:
                        tries -= 1
                        try:
                            bank = task_bank_load()
                        except Exception:
                            bank = {}
                        spec = _pick_from_bank_with_bins(bank)
                        if spec is None:
                            cand = llm_sample_task(tok, model, curr.level, tags=want_tags, log_prompts=bool(cfg.get("log_prompts", False)))
                            # Apply cooldown: if chosen name is hot, discard once to explore
                            if str(cand.get("name", "")) in set(recent_tasks):
                                cand = None
                            spec = cand
                    # If still no spec, fallback to exploration/model-gen
                    if spec is None:
                        try:
                            explore_p = float(os.environ.get("SELFPLAY_TASK_EXPLORE_P", "0.3") or 0.3)
                        except Exception:
                            explore_p = 0.3
                        spec = task_bank_pick(explore_p)
                        if not spec:
                            # Prefer primitives for guaranteed freshness
                            spec = sample_task(curr.level)
                        if not spec:
                            spec = model_generate_task(tok, model, curr.level, target_sr=(0.4, 0.7), log_fn=lambda o: mem.log(o))
                except Exception:
                    # Try bandit pick from task bank (exploit) or generate (explore)
                    try:
                        explore_p = float(os.environ.get("SELFPLAY_TASK_EXPLORE_P", "0.3") or 0.3)
                    except Exception:
                        explore_p = 0.3
                    # Apply replay bins even in fallback path
                    spec = None
                    try:
                        bank = task_bank_load()
                        spec = _pick_from_bank_with_bins(bank)
                    except Exception:
                        spec = None
                    if not spec:
                        spec = task_bank_pick(explore_p)
                    if not spec:
                        # Target a learning band 40%-70% to keep challenge adaptive
                        spec = model_generate_task(tok, model, curr.level, target_sr=(0.4, 0.7), log_fn=lambda o: mem.log(o))
            else:
                # Apply replay bins in static sampler path
                spec = None
                try:
                    bank = task_bank_load()
                    # Reuse helper
                    def _pick_from_bank_with_bins(bank: Dict[str, Any]) -> Dict[str, Any] | None:
                        try:
                            wb = str(os.environ.get("SELFPLAY_REPLAY_BINS", "0.4,0.4,0.2")).split(",")
                            w_fresh, w_recent, w_long = [float(wb[i]) if i < len(wb) else 0.0 for i in range(3)]
                        except Exception:
                            w_fresh, w_recent, w_long = 0.4, 0.4, 0.2
                        try:
                            topk = int(os.environ.get("SELFPLAY_REPLAY_TOPK", "5") or 5)
                        except Exception:
                            topk = 5
                        import random as _r  # type: ignore
                        r = _r.random()
                        cum_fresh = max(0.0, w_fresh)
                        cum_recent = cum_fresh + max(0.0, w_recent)
                        picked = "fresh"
                        if r < cum_fresh:
                            picked = "fresh"
                        elif r < cum_recent:
                            picked = "recent"
                        else:
                            picked = "longtail"
                        if (not bank) or picked == "fresh":
                            return None
                        entries = [v for v in bank.values() if isinstance(v.get("spec"), dict)]
                        if not entries:
                            return None
                        if picked == "recent":
                            entries.sort(key=lambda x: (-(int(x.get("n", 0))), float(x.get("wins", 0)) / float(max(1, int(x.get("n", 0))))) )
                        else:
                            entries.sort(key=lambda x: (int(x.get("n", 0)), int(x.get("wins", 0))))
                        pool = entries[: max(1, topk)]
                        cooled = [e for e in pool if str(e.get("name", "")) not in set(recent_tasks)]
                        if not cooled:
                            return None
                        pick = _r.choice(cooled)
                        return pick.get("spec") if isinstance(pick.get("spec"), dict) else None
                    spec = _pick_from_bank_with_bins(bank)
                except Exception:
                    spec = None
                if spec is None:
                    spec = sample_task(curr.level)
            base_prompt = render_prompt(spec)
            task_name = str(spec.get("name", ""))
            try:
                recent_tasks.append(task_name)
            except Exception:
                pass
            # Telemetry: summarize selected task
            try:
                mem.log({
                    "task_select": {
                        "name": task_name,
                        "hash": task_hash(spec),
                        "bank": task_bank_stats(task_name),
                        "summary": summarize_tests(spec),
                    }
                })
            except Exception:
                pass
            ptxt = base_prompt
            # Optionally enhance prompt with Memory Service episodic/index and CodeMemory examples
            try:
                # Core Memory Service augmentation
                if bool(cfg.get("use_memory", False)):
                    try:
                        from modules.memory.service import MemoryAugmentConfig, augment_observation  # type: ignore
                        mem_cfg = MemoryAugmentConfig(
                            use_memory=True,
                            mem_path=str(cfg.get("episodic_mem_path", "") or "") or None,
                            mem_topk=int(cfg.get("episodic_mem_topk", 3)),
                            mem_recency=float(cfg.get("episodic_mem_recency", 0.0)),
                            mem_query=str(cfg.get("episodic_mem_query", "") or "") or None,
                            index_k=int(cfg.get("index_k", 0)),
                            index_path=str(cfg.get("index_path", "") or "") or None,
                        )
                        obs = {"kind": "code", "content": base_prompt, "meta": {}}
                        from modules.paths import get_data_root  # type: ignore
                        root_dir = get_data_root().parents[0]
                        obs_aug, snips, _ = augment_observation(obs, root_dir, mem_cfg)
                        # Prepend memory snippets as commented references to avoid code pollution
                        mem_lines: List[str] = []
                        for txt in (obs_aug.get("memory", []) if isinstance(obs_aug, dict) else []):
                            if not txt:
                                continue
                            for ln in str(txt).splitlines()[:40]:
                                mem_lines.append("# MEM " + ln)
                        if mem_lines:
                            ptxt = base_prompt + "\n\n" + "\n".join(mem_lines) + "\n"
                        else:
                            ptxt = base_prompt
                    except Exception:
                        ptxt = base_prompt
                # CodeMemory example augmentation (disable for model-generated tasks to avoid leaking solutions)
                if code_mem is not None:
                    try:
                        prob_id = str(spec.get("name", ""))
                        if not prob_id.startswith("gen_"):
                            ptxt = code_mem.enhance_prompt(ptxt, problem_id=prob_id)
                    except Exception:
                        ptxt = ptxt
            except Exception:
                ptxt = base_prompt
            # Optional structured injection (ledger + stats)
            try:
                ptxt = _maybe_inject_structured(ptxt, task_name, cfg)
            except Exception:
                pass
            # Optional prompt logging (prompt hygiene: strip trailing whitespace, cap visible head)
            try:
                logger = get_prompt_logger("selfplay", bool(cfg.get("log_prompts", False)))
                head = (ptxt or "").rstrip()
                if len(head) > 4000:
                    head = head[:4000]
                logger.log_text("prompt", head)
            except Exception:
                logger = None  # type: ignore
            # Candidate generation: optionally enable verifier-guided beam refinement
            try:
                dev = str(next(model.parameters()).device)
                dt = str(next(model.parameters()).dtype)
                _dbg(f"device={dev} dtype={dt}")
            except Exception:
                pass
            use_beam_verify = False
            try:
                use_beam_verify = bool(int(os.environ.get("SELFPLAY_BEAM_VERIFY", str(int(bool(cfg.get("beam_verify", False))))) or 0))
            except Exception:
                use_beam_verify = bool(cfg.get("beam_verify", False))
            if use_beam_verify:
                t0 = _time.perf_counter()
                _dbg("decode=beam start")
                try:
                    beams = int(os.environ.get("SELFPLAY_NUM_BEAMS", str(cfg.get("num_beams", 4))) or 4)
                except Exception:
                    beams = 4
                raw_beams = beam_candidates(tok, model, ptxt, num_beams=max(2, beams), max_new_tokens=int(cfg.get("max_tokens", 256)))
                _dbg(f"decode=beam done beams={len(raw_beams)} ms={( _time.perf_counter()-t0 )*1000:.0f}")
                # Normalize beams to code-only before scoring
                scored: List[Tuple[float, str, Dict[str, Any]]] = []
                for btxt in raw_beams:
                    norm = _normalize_code_candidate(btxt)
                    if not norm:
                        continue
                    try:
                        pr, rep = run_subset_tests(norm, spec, k=int(os.environ.get("SELFPLAY_PRECHECK_K", "3") or 3))
                        scored.append((float(pr), norm, {"score": float(pr), "rep": rep}))
                    except Exception:
                        scored.append((0.0, norm, {"score": 0.0}))
                # Keep top-N unique by content; then proceed to full evaluation below
                scored.sort(key=lambda t: t[0], reverse=True)
                uniq: List[str] = []
                seen: set[str] = set()
                for _, txt, _ in scored:
                    if txt and (txt not in seen):
                        uniq.append(txt)
                        seen.add(txt)
                # Fall back to sampling if beams are empty
                cands = uniq if uniq else sample(tok, model, ptxt, n=int(cfg.get("n_samples", 8)), max_new_tokens=int(cfg.get("max_tokens", 256)), stop=["```"])
            else:
                # Optional speculative accept/reject decoding
                use_spec = False
                try:
                    use_spec = bool(int(os.environ.get("SELFPLAY_SPECULATIVE", "0") or 0))
                except Exception:
                    use_spec = False
                if use_spec:
                    t0 = _time.perf_counter()
                    _dbg("decode=spec start")
                    try:
                        draft_name = str(os.environ.get("SELFPLAY_DRAFT_MODEL", cfg.get("draft_model", "meta-llama/Llama-3.1-8B-Instruct")))
                        from modules.hf_client import HFClient  # type: ignore
                        if not hasattr(episode_loop, "_draft_model_cache") or getattr(episode_loop, "_draft_name_cache", None) != draft_name:
                            setattr(episode_loop, "_draft_model_cache", HFClient.get_cached(draft_name).model)
                            setattr(episode_loop, "_draft_name_cache", draft_name)
                        draft = getattr(episode_loop, "_draft_model_cache")
                        txt = speculative_accept_reject(tok, model, draft, ptxt, max_new_tokens=int(cfg.get("max_tokens", 256)))
                        norm = _normalize_code_candidate(txt)
                        cands = ([norm] if norm else [])
                        _dbg(f"decode=spec done ms={( _time.perf_counter()-t0 )*1000:.0f}")
                    except Exception:
                        _dbg("decode=spec error -> fallback sample")
                        cands = sample(tok, model, ptxt, n=int(cfg.get("n_samples", 8)), max_new_tokens=int(cfg.get("max_tokens", 256)), stop=["```"])
                else:
                    # Optional early-exit decoding
                    use_ee = False
                    try:
                        use_ee = bool(int(os.environ.get("SELFPLAY_EARLY_EXIT", "0") or 0))
                    except Exception:
                        use_ee = False
                    if use_ee:
                        t0 = _time.perf_counter()
                        _dbg("decode=early_exit start")
                        try:
                            # Simple head: assume hidden size from final layer
                            with torch.inference_mode():
                                dummy = tok(ptxt[:128], return_tensors="pt").to(next(model.parameters()).device)
                                hs = model(**dummy, output_hidden_states=True).hidden_states[-1]
                                hidden_size = int(hs.shape[-1])
                            ee_head = EarlyExitHead(hidden_size)
                            txt = generate_with_early_exit(tok, model, ptxt, ee_head, threshold=float(os.environ.get("SELFPLAY_EE_THRESH", "0.9") or 0.9), max_new_tokens=int(cfg.get("max_tokens", 256)))
                            norm = _normalize_code_candidate(txt)
                            cands = ([norm] if norm else [])
                            _dbg(f"decode=early_exit done ms={( _time.perf_counter()-t0 )*1000:.0f}")
                        except Exception:
                            _dbg("decode=early_exit error -> fallback sample")
                            cands = sample(tok, model, ptxt, n=int(cfg.get("n_samples", 8)), max_new_tokens=int(cfg.get("max_tokens", 256)), stop=["```"])
                    else:
                        t0 = _time.perf_counter()
                        _dbg("decode=sample start")
                        cands = sample(tok, model, ptxt, n=int(cfg.get("n_samples", 8)), max_new_tokens=int(cfg.get("max_tokens", 256)), stop=["```"])
                        _dbg(f"decode=sample done n={len(cands)} ms={( _time.perf_counter()-t0 )*1000:.0f}")
            # Optional cheap top-k retry: add a few more samples with slightly higher temperature
            try:
                retry_k = int(os.environ.get("SELFPLAY_TOPK_RETRY", "0") or 0)
            except Exception:
                retry_k = 0
            if retry_k > 0:
                try:
                    t_base = float(os.environ.get("SAMPLING_TEMPERATURE", cfg.get("temperature", 0.2) or 0.2))
                except Exception:
                    t_base = 0.2
                try:
                    extra_raw = sample(tok, model, ptxt, n=retry_k, max_new_tokens=int(cfg.get("max_tokens", 256)), temperature=(t_base + 0.1), stop=["```"])
                    seen = set(cands)
                    for e in extra_raw:
                        norm = _normalize_code_candidate(e)
                        if norm and (norm not in seen):
                            cands.append(norm)
                            seen.add(norm)
                except Exception:
                    pass
            try:
                if logger and cands:
                    for idx, code in enumerate(cands[:8]):
                        logger.log_text(f"cand_{idx}", code)
            except Exception:
                pass
            # Optional console logging of candidate heads
            try:
                if bool(cfg.get("log_console", False)) and cands:
                    print("[selfplay] prompt_head:", (ptxt or ""))
                    for _i, _c in enumerate(cands[:8]):
                        ch = (_c or "").splitlines()
                        head = "\n".join(ch[:min(10, len(ch))])
                        print(f"[selfplay] cand[{_i}] head:\n{head}\n---")
            except Exception:
                pass
            results: List[Tuple[str, str, Dict[str, Any]]] = []
            # Per-step quick verifier cache to avoid repeated calls on identical prompts
            _qv_cache: Dict[str, float] = {}
            # Telemetry counters
            total = len(cands)
            rejected = 0
            evaluated = 0
            timeouts = 0
            prompt_head = (ptxt or "")
            for idx, code in enumerate(cands):
                # Prefilter: first non-empty line must start with def solve(
                try:
                    first_line = next((ln for ln in (code or "").splitlines() if ln.strip()), "")
                except Exception:
                    first_line = ""
                # Allow body-only or fenced code; only reject truly empty snippets
                if not first_line:
                    rejected += 1
                    results.append(("reject", code, {"reason": "empty_code", "score": 0.0}))
                    try:
                        mem.log({
                            "step": step,
                            "mode": "arena",
                            "cand": int(idx),
                            "status": "reject",
                            "policy_reason": "empty_code",
                            "prompt_head": prompt_head,
                            "code_head": (code or ""),
                        })
                    except Exception:
                        pass
                    try:
                        if bool(cfg.get("log_console", False)):
                            print(f"[selfplay] cand[{idx}] reject reason=empty_code")
                    except Exception:
                        pass
                    continue
                # Policy check should consider the actual code, not trailing prose/explanations
                code_for_policy2 = code.lstrip("\ufeff")
                try:
                    if code_for_policy2.count("```") >= 2:
                        parts2 = code_for_policy2.split("```")
                        inner2 = parts2[1] if len(parts2) > 1 else ""
                        if inner2:
                            lines2 = inner2.splitlines()
                            if lines2 and re.match(r"^[a-zA-Z0-9_+-]+$", lines2[0].strip()):
                                inner2 = "\n".join(lines2[1:])
                            code_for_policy2 = inner2.strip()
                except Exception:
                    pass
                try:
                    cleaned_lines_pf2: List[str] = []
                    for ln in code_for_policy2.splitlines():
                        s2 = ln.strip()
                        if not s2:
                            cleaned_lines_pf2.append(ln)
                            continue
                        if s2.startswith("```"):
                            continue
                        if s2.lower() in ("python", "python3"):
                            continue
                        if re.match(r"^[-=]{3,}$", s2):
                            continue
                        cleaned_lines_pf2.append(ln)
                    code_for_policy2 = "\n".join(cleaned_lines_pf2)
                except Exception:
                    pass
                if is_disallowed(code_for_policy2):
                    rejected += 1
                    results.append(("reject", code, {"reason": "policy", "policy_reason": _policy_reason(code_for_policy2), "score": 0.0}))
                    try:
                        mem.log({
                            "step": step,
                            "mode": "arena",
                            "cand": int(idx),
                            "status": "reject",
                            "policy_reason": _policy_reason(code_for_policy2),
                            "prompt_head": prompt_head,
                            "code_head": (code or ""),
                        })
                    except Exception:
                        pass
                    try:
                        if bool(cfg.get("log_console", False)):
                            print(f"[selfplay] cand[{idx}] reject reason=policy:{_policy_reason(code_for_policy2)}")
                    except Exception:
                        pass
                    continue
                # Prefilter: extract solution; accept raw code with def solve or fenced block
                def _extract_fenced(txt: str) -> str | None:
                    if txt.count("```") < 2:
                        return None
                    try:
                        s = txt
                        first_nl = s.find("\n")
                        next_fence = s.find("```", first_nl + 1) if first_nl != -1 else -1
                        fence_end = next_fence if next_fence != -1 else s.rfind("```")
                        if first_nl == -1 or fence_end == -1 or fence_end <= first_nl:
                            return None
                        inner = s[first_nl + 1:fence_end]
                        lines = inner.splitlines()
                        if lines and re.match(r"^[a-zA-Z0-9_+-]+$", lines[0].strip()):
                            inner = "\n".join(lines[1:])
                        inner = inner.strip()
                        return inner if inner else None
                    except Exception:
                        return None
                # Try to extract first fenced code block from raw text before sanitizing
                raw_for_extract = code.lstrip("\ufeff")
                body = extract_first_fenced_block(raw_for_extract) or _extract_fenced(raw_for_extract)
                # If no fenced block, fall back to sanitizing raw text and heuristics
                # Allow a leading language header line in raw outputs (e.g., "python")
                code_sanitized = code.lstrip("\ufeff")
                try:
                    first_nonempty = next((ln for ln in code_sanitized.splitlines() if ln.strip()), "")
                except Exception:
                    first_nonempty = ""
                if first_nonempty.strip().lower() in ("python", "python3"):
                    try:
                        lines = code_sanitized.splitlines()
                        first_idx = next((i for i, ln in enumerate(lines) if ln.strip()), 0)
                        code_sanitized = "\n".join(lines[first_idx+1:])
                    except Exception:
                        pass
                # Strip diagnostic noise that some models echo into completions
                try:
                    cleaned_lines: List[str] = []
                    for ln in code_sanitized.splitlines():
                        s = ln.strip()
                        if not s:
                            cleaned_lines.append(ln)
                            continue
                        if s.startswith("# STATS") or s.startswith("# LEDGER"):
                            continue
                        if s.startswith("```"):
                            continue
                        if s.lower() in ("python", "python3"):
                            continue
                        # Drop simple counter headers like "1/1", "2/3"
                        if re.match(r"^\d+\/\d+$", s):
                            continue
                        # Drop common separator lines that break Python parsing (e.g., '---', '-----')
                        if re.match(r"^[-=]{3,}$", s):
                            continue
                        cleaned_lines.append(ln)
                    code_sanitized = "\n".join(cleaned_lines)
                except Exception:
                    code_sanitized = code_sanitized
                if body is None:
                    body = _extract_fenced(code_sanitized)
                if body is None:
                    # Fallback: accept raw candidates that contain a def solve signature (with optional return annotation)
                    if re.search(r"^\s*def\s+solve\s*\([^)]*\)\s*(?:->\s*[^:]+)?\s*:\s*(?:#.*)?$", code_sanitized, flags=re.MULTILINE):
                        body = code_sanitized
                    else:
                        # Final fallback: auto-wrap body-only one-liners or indented bodies into full function
                        try:
                            sig = str(spec.get("signature", "")).strip()
                            if sig and sig.startswith("def solve"):
                                # detect simple body candidate (no def, not empty)
                                if any(ch.strip() for ch in code_sanitized.splitlines()):
                                    wrapped = sig + "\n" + "\n".join((("    " + ln) if ln.strip() else ln) for ln in code_sanitized.splitlines())
                                    # verify it parses before accepting
                                    ast.parse(wrapped)
                                    body = wrapped
                        except Exception:
                            body = None
                        if body is None:
                            rejected += 1
                            results.append(("reject", code, {"reason": "no_solution", "score": 0.0}))
                            try:
                                mem.log({
                                    "step": step,
                                    "mode": "arena",
                                    "cand": int(idx),
                                    "status": "reject",
                                    "policy_reason": "no_solution",
                                    "prompt_head": prompt_head,
                                    "code_head": (code or ""),
                                })
                            except Exception:
                                pass
                            try:
                                if bool(cfg.get("log_console", False)):
                                    print(f"[selfplay] cand[{idx}] reject reason=no_solution")
                            except Exception:
                                pass
                            continue
                # At this point, extract only solve() and top-level imports from the body to ignore extra text
                try:
                    extracted = _extract_solve_with_imports(body)
                    if extracted:
                        body = extracted
                except Exception:
                    pass
                if not re.search(r"^\s*def\s+solve\s*\([^)]*\)\s*(?:->\s*[^:]+)?\s*:\s*(?:#.*)?$", body, flags=re.MULTILINE):
                    rejected += 1
                    results.append(("reject", code, {"reason": "no_def_solve", "score": 0.0}))
                    try:
                        mem.log({
                            "step": step,
                            "mode": "arena",
                            "cand": int(idx),
                            "status": "reject",
                            "policy_reason": "no_def_solve",
                            "prompt_head": prompt_head,
                            "code_head": (code or ""),
                        })
                    except Exception:
                        pass
                    try:
                        if bool(cfg.get("log_console", False)):
                            print(f"[selfplay] cand[{idx}] reject reason=no_def_solve")
                    except Exception:
                        pass
                    continue
                # Static/format precheck: validate syntax on extracted body
                try:
                    _ = ast.parse(body)
                    syntax_ok = True
                except Exception:
                    syntax_ok = False
                if not syntax_ok:
                    rejected += 1
                    results.append(("reject", code, {"reason": "syntax_error", "score": 0.0}))
                    try:
                        mem.log({
                            "step": step,
                            "mode": "arena",
                            "cand": int(idx),
                            "status": "reject",
                            "policy_reason": "syntax_error",
                            "prompt_head": prompt_head,
                            "code_head": (code or ""),
                        })
                    except Exception:
                        pass
                    try:
                        if bool(cfg.get("log_console", False)):
                            print(f"[selfplay] cand[{idx}] reject reason=syntax_error")
                    except Exception:
                        pass
                    continue
                # HITL import approval gate (main arena path)
                try:
                    _mods_union_main = sorted(set((_extract_imports(code) or []) + (_extract_imports(body) or [])))
                    if not _maybe_gate_imports(_mods_union_main, bool(cfg.get("require_import_approval", False)), int(cfg.get("approval_timeout", 60))):
                        rejected += 1
                        results.append(("reject", code, {"reason": "imports_unapproved", "score": 0.0}))
                        try:
                            mem.log({
                                "step": step,
                                "mode": "arena",
                                "cand": int(idx),
                                "status": "reject",
                                "policy_reason": "imports_unapproved",
                                "prompt_head": prompt_head,
                                "code_head": (code or ""),
                            })
                        except Exception:
                            pass
                        try:
                            if bool(cfg.get("log_console", False)):
                                print(f"[selfplay] cand[{idx}] reject reason=imports_unapproved")
                        except Exception:
                            pass
                        continue
                except Exception:
                    pass
                # Opportunistic stdlib import suggestion BEFORE subset precheck to avoid missing-import false negatives
                try:
                    body = _suggest_stdlib_imports(_autofix_reduce_initializer(body))
                except Exception:
                    pass
                # Cheap subset precheck (optional) with mild softening for low levels
                try:
                    precheck_k = int(os.environ.get("SELFPLAY_PRECHECK_K", "3") or 3)
                except Exception:
                    precheck_k = 3
                do_precheck = precheck_k > 0
                if do_precheck:
                    pr_sub, rep_sub = run_subset_tests(body, spec, k=precheck_k)
                    # Optional cheap verifier risk gate
                    try:
                        if bool(cfg.get("use_verifier_precheck", True)):
                            from modules.verifier.service import VerifierServiceConfig, quick_risk as verifier_quick_risk  # type: ignore
                            vcfg_q = VerifierServiceConfig(
                                model=str(cfg.get("verifier_model", "meta-llama/Llama-3.1-8B-Instruct")),
                                backend=str(cfg.get("verifier_backend", "hf")),
                                adapter_dir=(str(cfg.get("verifier_adapter_dir", "")) or None),
                                adapter_bank=(str(cfg.get("verifier_adapter_bank", "")) or None),
                                structured_mode=str(cfg.get("verifier_structured_mode", "json")),
                                timeout_sec=int(max(1, int(cfg.get("verifier_quick_timeout", 5))))
                            )
                            _obs_key = f"qv::{hash(ptxt)}::{task_name}"
                            if _obs_key in _qv_cache:
                                risk_q = float(_qv_cache[_obs_key])
                            else:
                                risk_q = verifier_quick_risk({"kind": "code", "content": ptxt}, {"goal": task_name}, vcfg_q)
                                _qv_cache[_obs_key] = float(risk_q)
                        else:
                            risk_q = 0.5
                    except Exception:
                        risk_q = 0.5
                    try:
                        vmax_pre_base = float(cfg.get("verifier_precheck_max_risk", 0.9))
                    except Exception:
                        vmax_pre_base = 0.9
                    # Soften for easier levels: allow higher risk if curriculum level is low
                    try:
                        lv = int(level_before)
                        vmax_pre = vmax_pre_base + (0.05 if lv <= 1 else 0.0)
                    except Exception:
                        vmax_pre = vmax_pre_base
                    # Gate: require some minimal subset pass or low risk before full tests
                    if (pr_sub <= 0.0) and (risk_q > vmax_pre):
                        # Optional: attempt one healing even on precheck fail if enabled via env
                        try:
                            heal_on = bool(cfg.get("heal_mode", True))
                        except Exception:
                            heal_on = True
                        try:
                            heal_pre = str(os.environ.get("SELFPLAY_HEAL_ON_PRECHECK_FAIL", "0")).strip() not in ("", "0", "false", "False")
                        except Exception:
                            heal_pre = False
                        healed_ok = False
                        if heal_on and heal_pre:
                            try:
                                healed_pre = heal_code(tok, model, ptxt, body, rep_sub, max_new_tokens=int(cfg.get("max_tokens", 256)))
                                if healed_pre and (not is_disallowed(healed_pre)):
                                    okh, reph = run_and_test(healed_pre, spec)
                                    # Accept if any improvement on subset proxy or success
                                    if okh or (float(reph.get("passed", 0)) > 0.0):
                                        body = healed_pre
                                        healed_ok = True
                                        try:
                                            if bool(cfg.get("log_console", False)):
                                                print(f"[selfplay] cand[{idx}] heal(precheck) improved subset -> proceeding")
                                        except Exception:
                                            pass
                                        try:
                                            mem.log({
                                                "step": step,
                                                "mode": "arena",
                                                "cand": int(idx),
                                                "healing": {"phase": "precheck", "improved": True, "subset_after": {"passed": reph.get("passed"), "total": reph.get("total")}},
                                            })
                                        except Exception:
                                            pass
                            except Exception:
                                pass
                        if not healed_ok:
                            rejected += 1
                            results.append(("reject", code, {"reason": "precheck_fail", "score": 0.0, "v_risk": float(risk_q), "pre_pr": float(pr_sub)}))
                            try:
                                mem.log({
                                    "step": step,
                                    "mode": "arena",
                                    "cand": int(idx),
                                    "status": "reject",
                                    "policy_reason": "precheck_fail",
                                    "prompt_head": prompt_head,
                                    "code_head": (code or ""),
                                    "pre_subset": rep_sub,
                                    "v_risk": float(risk_q),
                                })
                            except Exception:
                                pass
                            try:
                                if bool(cfg.get("log_console", False)):
                                    print(f"[selfplay] cand[{idx}] reject reason=precheck_fail pre_pr={pr_sub:.3f} v_risk={risk_q:.3f}")
                            except Exception:
                                pass
                            continue
                # Opportunistic stdlib import suggestion before full run
                try:
                    _orig_body = body
                    body2 = _suggest_stdlib_imports(_autofix_reduce_initializer(body))
                    if body2 != body:
                        # Derive added import lines for telemetry
                        try:
                            orig_head = set(ln.strip() for ln in _orig_body.splitlines()[:12] if ln.strip().startswith(("import ", "from ")))
                            new_head = [ln.strip() for ln in body2.splitlines()[:12] if ln.strip()]
                            added = [ln for ln in new_head if (ln.startswith("import ") or ln.startswith("from ")) and (ln not in orig_head)]
                        except Exception:
                            added = []
                        try:
                            mem.log({
                                "step": step,
                                "mode": "arena",
                                "cand": int(idx),
                                "import_suggest": added,
                            })
                        except Exception:
                            pass
                        try:
                            if bool(cfg.get("log_console", False)) and added:
                                print(f"[selfplay] cand[{idx}] import_suggest added={added}")
                        except Exception:
                            pass
                        body = body2
                except Exception:
                    body = body
                # Staged verifier pass to produce partial-credit signals
                try:
                    stage_sc, stage_hints = grade_staged(body, spec)
                    stage_rew = stage_reward(stage_sc)
                except Exception:
                    stage_sc, stage_hints, stage_rew = None, [], 0.0
                # Opportunistic stdlib import suggestion already may have updated 'body'
                # Ensure stdlib helpers are present before eval (common for reduce/lru_cache/Counter)
                try:
                    body_eval = _suggest_stdlib_imports(_autofix_reduce_initializer(body))
                except Exception:
                    body_eval = body
                ok, rep = run_and_test(body_eval, spec)
                # Model-centric healing: if failed and healing enabled, ask model to repair once
                try:
                    heal_on = bool(cfg.get("heal_mode", True))
                except Exception:
                    heal_on = True
                if (not ok) and heal_on:
                    # Multi-pass healing with early stop on improvement plateau
                    heals = int(os.environ.get("SELFPLAY_HEAL_PASSES", "2") or 2)
                    best_ok, best_rep, best_code = ok, rep, code
                    was_healed: bool = False
                    orig_pass = int(rep.get("passed", 0)) if isinstance(rep, dict) else 0
                    try:
                        if bool(cfg.get("log_console", False)):
                            print(f"[selfplay] cand[{idx}] heal(start) passes={orig_pass}/{int(rep.get('total',0)) if isinstance(rep,dict) else 0} attempts={heals}")
                    except Exception:
                        pass
                    for _h in range(max(1, heals)):
                        # Arm A: deterministic autosurgeon edit if enabled and if it increases staged reward
                        healed = None
                        try:
                            model_heal_only = str(os.environ.get("SELFPLAY_MODEL_HEAL_ONLY", "0")).strip() not in ("", "0", "false", "False")
                        except Exception:
                            model_heal_only = False
                        if not model_heal_only:
                            try:
                                sc_before, hints_before = grade_staged(best_code, spec)
                                fixes = diagnose(best_code, spec, sc_before, hints_before)
                                for fx in fixes[:2]:
                                    cand = apply_fix(best_code, fx)
                                    sc_after, _hints_after = grade_staged(cand, spec)
                                    if stage_reward(sc_after) > stage_reward(sc_before):
                                        healed = cand
                                        break
                            except Exception:
                                healed = None
                        # Arm B: guided regenerate if no improving autosurgeon fix
                        if not healed:
                            # Compose verifier hints + LLM-generated hints (no hardcoding), togglable via env
                            try:
                                enable_hints = str(os.environ.get("SELFPLAY_HINTS", "1")).strip() not in ("", "0", "false", "False")
                            except Exception:
                                enable_hints = True
                            vh: list[str] = []
                            lh: list[str] = []
                            if enable_hints:
                                try:
                                    _sc_tmp, _hints_tmp = grade_staged(best_code, spec)
                                    vh = list(_hints_tmp or [])
                                except Exception:
                                    vh = []
                                try:
                                    lh = generate_hints(tok, model, spec, best_code, best_rep, max_new_tokens=96)
                                except Exception:
                                    lh = []
                            use_hints = (vh[:6] + lh[:6])[:8]
                            try:
                                if bool(cfg.get("log_console", False)) and use_hints:
                                    print(f"[selfplay] cand[{idx}] hints: {use_hints}")
                            except Exception:
                                pass
                            try:
                                mem.log({
                                    "step": step,
                                    "mode": "arena",
                                    "cand": int(idx),
                                    "hints": use_hints,
                                })
                            except Exception:
                                pass
                            healed = heal_code(
                                tok,
                                model,
                                ptxt,
                                best_code,
                                best_rep,
                                max_new_tokens=int(cfg.get("max_tokens", 256)),
                                hints=use_hints,
                            )
                        if (not healed) or is_disallowed(healed):
                            continue
                        try:
                            healed_eval = _suggest_stdlib_imports(_autofix_reduce_initializer(healed))
                        except Exception:
                            healed_eval = healed
                        ok2, rep2 = run_and_test(healed_eval, spec)
                        # Accept if success, or if staged reward improves, or pass count improves
                        try:
                            sc_b, _hb = grade_staged(best_code, spec)
                            sc_a, _ha = grade_staged(healed_eval, spec)
                            rew_b = stage_reward(sc_b)
                            rew_a = stage_reward(sc_a)
                        except Exception:
                            rew_b = 0.0
                            rew_a = 0.0
                        if ok2 or (rew_a > rew_b) or (float(rep2.get("passed", 0)) > float(best_rep.get("passed", 0))):
                            best_ok, best_rep, best_code = ok2, rep2, healed
                            try:
                                was_healed = True
                            except Exception:
                                was_healed = True
                            try:
                                if bool(cfg.get("log_console", False)):
                                    print(f"[selfplay] cand[{idx}] heal(step) improved -> passes={int(rep2.get('passed',0))}/{int(rep2.get('total',0))}")
                            except Exception:
                                pass
                            if best_ok:
                                break
                    ok, rep, code = best_ok, best_rep, best_code
                    try:
                        mem.log({
                            "step": step,
                            "mode": "arena",
                            "cand": int(idx),
                            "healing": {"phase": "full", "attempts": int(heals), "final_passed": int(rep.get("passed", 0)) if isinstance(rep, dict) else None, "total": int(rep.get("total", 0)) if isinstance(rep, dict) else None, "success": bool(ok)},
                        })
                    except Exception:
                        pass
                evaluated += 1
                sc = float(rep.get("passed", 0)) / float(max(1, rep.get("total", 1))) if isinstance(rep, dict) else 0.0
                try:
                    timeouts += int(rep.get("timeouts", 0)) if isinstance(rep, dict) else 0
                except Exception:
                    pass
                meta: Dict[str, Any] = {"rep": rep, "score": sc, "elapsed_ms": rep.get("elapsed_ms") if isinstance(rep, dict) else None}
                try:
                    if 'was_healed' in locals():
                        meta["healed"] = bool(was_healed)
                except Exception:
                    pass
                # Log staged reward components for shaping
                try:
                    if stage_sc is not None:
                        meta["stage_reward"] = float(stage_rew)
                        meta["stage_scores"] = {
                            "format_ok": float(stage_sc.format_ok),
                            "compile_ok": float(stage_sc.compile_ok),
                            "signature_ok": float(stage_sc.signature_ok),
                            "style_ok": float(stage_sc.style_ok),
                            "tests_pass": float(stage_sc.tests_pass),
                        }
                except Exception:
                    pass
                # Optional verifier scoring (risk/critique)
                try:
                    if bool(cfg.get("use_verifier", True)):
                        from modules.verifier.service import VerifierServiceConfig, verify as verifier_run  # type: ignore
                        vcfg = VerifierServiceConfig(
                            model=str(cfg.get("verifier_model", "meta-llama/Llama-3.1-8B-Instruct")),
                            backend=str(cfg.get("verifier_backend", "hf")),
                            adapter_dir=(str(cfg.get("verifier_adapter_dir", "")) or None),
                            adapter_bank=(str(cfg.get("verifier_adapter_bank", "")) or None),
                            structured_mode=str(cfg.get("verifier_structured_mode", "json")),
                            timeout_sec=int(cfg.get("verifier_timeout", 15)),
                            calibrate=bool(cfg.get("verifier_calibrate", True)),
                            calib_model=(str(cfg.get("verifier_calib_model", "")) or None),
                            log_prompts=bool(cfg.get("log_prompts", True)),
                        )
                        trace = {"obs": {"kind": "code", "content": ptxt}, "plan": {}, "action": {"completion": code}, "result": {"status": "pending"}}
                        vres = verifier_run(trace, vcfg)
                        meta["v_risk"] = float(vres.get("risk", 0.5))
                        meta["v_sp"] = float(vres.get("success_prob", 0.5))
                except Exception:
                    pass
                # Populate governed meta fields when available (primitives: zeros, repo tasks may override)
                try:
                    meta.setdefault("diff_loc", float(0.0))
                    meta.setdefault("risk_score", float(meta.get("v_risk", 0.0) or 0.0))
                    meta.setdefault("lint_score", float(0.0))
                    meta.setdefault("perf_delta", float(0.0))
                except Exception:
                    pass
                # World Model ranking later; compute reward now using any available meta
                rew, comps = _compute_reward(meta)
                meta["reward"] = float(rew)
                meta["reward_components"] = comps
                results.append(("ok" if ok else "fail", code, meta))
                try:
                    mem.log({
                        "step": step,
                        "mode": "arena",
                        "cand": int(idx),
                        "status": ("ok" if ok else "fail"),
                        "score": float(sc),
                        "reward": float(rew),
                        "reward_components": comps,
                        "prompt_head": prompt_head,
                        "code_head": (code or ""),
                        "rep": {
                            "passed": rep.get("passed") if isinstance(rep, dict) else None,
                            "total": rep.get("total") if isinstance(rep, dict) else None,
                            "timeouts": rep.get("timeouts") if isinstance(rep, dict) else None,
                            "first_failure": rep.get("first_failure") if isinstance(rep, dict) else None,
                            "elapsed_ms": rep.get("elapsed_ms") if isinstance(rep, dict) else None,
                        },
                        "governance": {
                            "task_id": task_name,
                            "seed_hash": None,
                            "repo_hash": None,
                            "plan_txt": None,
                            "retrieval_ctx_hashes": [],
                            "patch": None,
                            "patch_stats": {"loc": 0, "files": 1, "risk": meta.get("risk_score", 0.0)},
                            "tests_passed": bool(ok),
                            "flaky_flag": False,
                            "verifier_suite": {"lint": meta.get("lint_score", 0.0), "sa": 0.0, "sec": 0.0, "style": 0.0},
                            "time_budget": {"max_steps": int(cfg.get("inner_n", 1)), "timeouts_s": float(os.environ.get("SELFPLAY_TEST_TIMEOUT_SEC", "2.5") or 2.5)},
                            "tool_calls": [],
                            "env_fingerprint": sys.version.split(" ")[0],
                        },
                    })
                    try:
                        if bool(cfg.get("log_console", False)):
                            passed = int(rep.get("passed", 0)) if isinstance(rep, dict) else 0
                            total = int(rep.get("total", 0)) if isinstance(rep, dict) else 0
                            v_risk = float(meta.get("v_risk", 0.0) or 0.0)
                            v_sp = float(meta.get("v_sp", 0.0) or 0.0)
                            print(f"[selfplay] cand[{idx}] status={'ok' if ok else 'fail'} score={sc:.3f} reward={rew:.3f} pass={passed}/{total} v_risk={v_risk:.3f} v_sp={v_sp:.3f}")
                    except Exception:
                        pass
                    # Persist failure-family negative example for future contrastive mining
                    try:
                        if not ok:
                            _write_negative_example(task_name, ptxt, code, rep, None)
                    except Exception:
                        pass
                except Exception:
                    pass
            try:
                logger = get_prompt_logger("selfplay", bool(cfg.get("log_prompts", False)))
                logger.log_text("telemetry", json.dumps({"candidates": total, "rejected": rejected, "evaluated": evaluated, "timeouts": timeouts}))
            except Exception:
                pass
            # Per-step summary
            try:
                pass_count = int(sum(1 for r in results if r[0] == "ok"))
                fail_count = int(sum(1 for r in results if r[0] == "fail"))
                mem.log({
                    "step": step,
                    "mode": "arena_summary",
                    "level": level_before,
                    "counts": {"candidates": total, "rejected": rejected, "evaluated": evaluated, "timeouts": timeouts, "pass": pass_count, "fail": fail_count},
                })
                # Append compact ledger and meta-credit entries
                try:
                    pr = (float(pass_count) / float(max(1, evaluated))) if isinstance(evaluated, int) else 0.0
                    _ledger_append(f"step={step}\tL={level_before}\ttask={task_name}\tpass={pass_count}/{evaluated}\trejected={rejected}\ttimeouts={timeouts}\tpr={round(pr,3)}")
                    try:
                        temp = float(os.environ.get("SAMPLING_TEMPERATURE", cfg.get("temperature", 0.2) or 0.2))
                    except Exception:
                        temp = 0.2
                    credit = {
                        "step": int(step),
                        "level": int(level_before),
                        "task": task_name,
                        "pass_ratio": pr,
                        "delta_pass_ratio": (None if (last_pass_ratio is None) else (pr - float(last_pass_ratio))),
                        "n_samples": int(cfg.get("n_samples", 8)),
                        "temperature": float(temp),
                        "heal_mode": bool(cfg.get("heal_mode", True)),
                        "wm_plan_rank": bool(cfg.get("wm_plan_rank", False)),
                        "fallback": False,
                    }
                    _mc_env2 = os.environ.get("SELFPLAY_META_CREDIT_PATH")
                    mpath = Path(_mc_env2).resolve() if (_mc_env2 and str(_mc_env2).strip()) else data_path("selfplay", "meta_credit.jsonl")
                    mpath.parent.mkdir(parents=True, exist_ok=True)
                    with mpath.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(credit, ensure_ascii=False) + "\n")
                    last_pass_ratio = pr
                except Exception:
                    pass
            except Exception:
                pass
            if not results:
                # Ensure at least one evaluable candidate to avoid -1/null telemetry
                results = [("fail", "pass", {"rep": {"passed": 0, "total": len(spec.get("tests", []))}, "score": 0.0})]
            winners = [r for r in results if r[0] == "ok"]
            # Preference logging for DPO/KTO and candidate trace store: log top-k vs bottom-k pairs and all candidates
            try:
                if results:
                    # Prefer composite reward if present for ordering
                    ordered = sorted(results, key=lambda r: r[2].get("reward", r[2].get("score", -1.0)), reverse=True)
                    try:
                        top_k = max(1, int(os.environ.get("SELFPLAY_PREF_TOPK", "1") or 1))
                    except Exception:
                        top_k = 1
                    try:
                        bot_k = max(1, int(os.environ.get("SELFPLAY_PREF_BOTTOMK", "1") or 1))
                    except Exception:
                        bot_k = 1
                    _pref_env = os.environ.get("SELFPLAY_PREF_PAIRS_PATH")
                    pref_path = Path(_pref_env).resolve() if (_pref_env and str(_pref_env).strip()) else data_path("selfplay", "pref_pairs.jsonl")
                    pref_path.parent.mkdir(parents=True, exist_ok=True)
                    with pref_path.open("a", encoding="utf-8") as f:
                        tops = ordered[: min(top_k, len(ordered))]
                        bots = list(reversed(ordered))[: min(bot_k, len(ordered))]
                        for g in tops:
                            for b in bots:
                                if not g[1] or not b[1] or g[1] == b[1]:
                                    continue
                                rec = {
                                    "step": int(step),
                                    "task": str(task_name),
                                    "prompt_head": (ptxt or "")[:800],
                                    "good": str(g[1]),
                                    "bad": str(b[1]),
                                    "good_meta": g[2],
                                    "bad_meta": b[2],
                                }
                                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    # Trace store: append per-candidate step-level tuples
                    try:
                        _tr_env = os.environ.get("SELFPLAY_TRACES_PATH")
                        trace_path = Path(_tr_env).resolve() if (_tr_env and str(_tr_env).strip()) else data_path("selfplay", "traces.jsonl")
                    except Exception:
                        trace_path = Path("traces.jsonl")
                    try:
                        Path(trace_path).parent.mkdir(parents=True, exist_ok=True)
                    except Exception:
                        pass
                    try:
                        with open(trace_path, "a", encoding="utf-8") as tf:
                            for status, code_txt, meta in results:
                                # Normalize y for the trace as code-only (best-effort)
                                y_norm = _normalize_code_candidate(code_txt) or str(code_txt)
                                x = {"task": str(task_name), "prompt_head": (ptxt or "")[:800]}
                                verdict = {
                                    "status": str(status),
                                    "tests_pass": bool(status == "ok"),
                                    "rep": (meta or {}).get("rep"),
                                }
                                reward = float((meta or {}).get("reward", (meta or {}).get("score", 0.0)))
                                tf.write(json.dumps({
                                    "step": int(step),
                                    "x": x,
                                    "y": y_norm,
                                    "meta": (meta or {}),
                                    "verdict": verdict,
                                    "reward": reward,
                                }, ensure_ascii=False) + "\n")
                    except Exception:
                        pass
            except Exception:
                pass
            # Optional verifier-based filtering and WM reranking
            if winners:
                try:
                    if bool(cfg.get("use_verifier", False)):
                        vmax = float(cfg.get("verifier_max_risk", 0.7))
                        filt = [r for r in winners if float(r[2].get("v_risk", 0.5)) <= vmax]
                        winners = filt if filt else winners
                except Exception:
                    pass
                try:
                    if bool(cfg.get("wm_plan_rank", False)) and wm_prior is not None:
                        # Build ranked list by WM risk/success
                        acts = [{"completion": r[1]} for r in winners]
                        scored = wm_prior.rank_actions({"kind": "code", "content": ptxt}, {}, acts)
                        order = [s.get("action", {}).get("completion", "") for s in scored]
                        order_set = set(order)
                        winners = sorted(winners, key=lambda r: (order.index(r[1]) if r[1] in order_set else 1e9))
                except Exception:
                    pass
            if winners:
                # Prefer composite reward; fallback to score
                best = max(winners, key=lambda r: r[2].get("reward", r[2]["score"]))
                # Build multi-signal minibatch and do a single combined step if enabled
                try:
                    use_combined = str(os.environ.get("SELFPLAY_COMBINED_STEP", "1")).strip() not in ("", "0", "false", "False")
                except Exception:
                    use_combined = True
                if use_combined:
                    # Assemble signals
                    sft_code = best[1] if best and best[1] else None
                    # Preference pairs top-k vs bottom-k (capped by env)
                    ordered_any = sorted(results, key=lambda r: r[2].get("reward", r[2].get("score", -1.0)), reverse=True)
                    try:
                        top_k = max(1, int(os.environ.get("SELFPLAY_PREF_TOPK", "1") or 1))
                    except Exception:
                        top_k = 1
                    try:
                        bot_k = max(1, int(os.environ.get("SELFPLAY_PREF_BOTTOMK", "1") or 1))
                    except Exception:
                        bot_k = 1
                    try:
                        max_pairs = max(1, int(os.environ.get("SELFPLAY_PREF_TRAIN_PAIRS", "1") or 1))
                    except Exception:
                        max_pairs = 1
                    tops_any = ordered_any[: min(top_k, len(ordered_any))]
                    bots_any = list(reversed(ordered_any))[: min(bot_k, len(ordered_any))]
                    pairs: List[Tuple[str, str]] = []
                    for g in tops_any:
                        for b in bots_any:
                            if len(pairs) >= max_pairs:
                                break
                            if (not g[1]) or (not b[1]) or g[1] == b[1]:
                                continue
                            pairs.append((g[1], b[1]))
                    # Negatives: worst and optional family-negative
                    worst = min(results, key=lambda r: r[2].get("score", -1.0)) if results else ("fail", "", {"score": -1.0})
                    negs: List[str] = []
                    if worst[1]:
                        negs.append(worst[1])
                    try:
                        fam = str(((worst[2] or {}).get("rep", {}) or {}).get("first_failure") or (worst[2] or {}).get("policy_reason") or "")
                        fam = _normalize_failure(fam)
                        enable_family = str(os.environ.get("SELFPLAY_FAMILY_CONTRASTIVE", "0")).strip() not in ("", "0", "false", "False")
                        if fam and enable_family:
                            alt_neg = _sample_family_negative(fam)
                            if alt_neg:
                                negs.append(alt_neg)
                    except Exception:
                        pass
                    # PPO-lite target and advantage
                    cand = max(results, key=lambda r: r[2].get("reward", r[2].get("score", -1.0)))
                    ppo_comp = cand[1]
                    comp = float(cand[2].get("reward", cand[2].get("score", 0.0)))
                    ema_alpha = float(os.environ.get("SELFPLAY_RL_BASELINE_ALPHA", "0.2") or 0.2)
                    prev = getattr(model, "_rl_baseline", None)
                    baseline = comp if prev is None else ((1.0 - float(ema_alpha)) * float(prev) + float(ema_alpha) * comp)
                    setattr(model, "_rl_baseline", float(baseline))
                    adv = comp - float(baseline)
                    # Ref model for KL
                    ref = getattr(model, "_ppo_ref", None)
                    if ref is None and str(os.environ.get("SELFPLAY_PPO_REF", "1")).strip() not in ("0", "false", "no", "off"):
                        ref = _load_ref_model_for_ppo(model, cfg)
                        if ref is not None:
                            setattr(model, "_ppo_ref", ref)
                    lr_bus = float(cfg.get("lr", 1e-4))
                    beta = float(os.environ.get("SELFPLAY_DPO_BETA", "0.1") or 0.1)
                    klc = float(os.environ.get("SELFPLAY_PPO_KL_COEF", "0.01") or 0.01)
                    # Weights for combined loss (env-overridable)
                    weights = {
                        "sft": float(os.environ.get("SELFPLAY_W_SFT", "1.0") or 1.0),
                        "dpo": float(os.environ.get("SELFPLAY_W_DPO", "1.0") or 1.0),
                        "ctr": float(os.environ.get("SELFPLAY_W_CTR", "1.0") or 1.0),
                        "ppo": float(os.environ.get("SELFPLAY_W_PPO", "1.0") or 1.0),
                        "ppo_adv": float(adv),
                    }
                    losses = combined_step(
                        tok, model, ptxt,
                        sft=sft_code,
                        pref_pairs=pairs,
                        negatives=negs,
                        ppo_completion=ppo_comp,
                        weights=weights,
                        lr=lr_bus,
                        beta=beta,
                        kl_coef=klc,
                        ref_model=ref,
                    )
                    try:
                        mem.log({"step": step, "mode": "arena", "level": level_before, "status": "train", "losses": losses})
                    except Exception:
                        pass
                    # Skip legacy per-signal steps when combined is enabled
                    choose_gf = False
                else:
                    # Adaptive mode selection GF vs SFT using verifier SP and assimilation
                    choose_gf = bool(cfg.get("gradient_free", False))
                    try:
                        if bool(cfg.get("adaptive_mode", True)):
                            v_sp_best = float(best[2].get("v_sp", 0.5))
                            stats = task_bank_stats(task_name)
                            assim = float(stats.get("assim_ema", 0.0) or 0.0)
                            assim_n = int(stats.get("assim_n", 0) or 0)
                            sp_thresh = float(os.environ.get("SELFPLAY_ADAPT_SP_THRESH", "0.7") or 0.7)
                            assim_thresh = float(os.environ.get("SELFPLAY_ADAPT_ASSIM_THRESH", "0.1") or 0.1)
                            assim_n_min = int(os.environ.get("SELFPLAY_ADAPT_ASSIM_N_MIN", "2") or 2)
                            if (v_sp_best >= sp_thresh) and (assim >= assim_thresh) and (assim_n >= assim_n_min):
                                choose_gf = False
                            else:
                                choose_gf = True
                    except Exception:
                        choose_gf = bool(cfg.get("gradient_free", False))
                if choose_gf:
                    # Phase A score and initial candidate
                    score_before = float(best[2].get("score", 0.0))
                    current_code = best[1]
                    current_score = float(score_before)
                    score_trace: List[float] = [current_score]
                    # Baseline verifier success_prob (proxy Q for halting)
                    try:
                        v_sp_curr = float(best[2].get("v_sp", 0.0) or 0.0)
                    except Exception:
                        v_sp_curr = 0.0
                    # EMA smoothing of candidate scores
                    try:
                        ema_alpha = float(cfg.get("ema_alpha", 0.3))
                    except Exception:
                        ema_alpha = 0.3
                    ema_score = current_score
                    # Branched inner latents and cost-aware halting
                    try:
                        inner_m = int(os.environ.get("SELFPLAY_INNER_M", str(cfg.get("inner_m", 3))))
                    except Exception:
                        inner_m = 3
                    try:
                        token_budget = int(os.environ.get("SELFPLAY_TOKEN_BUDGET", "0") or 0)
                    except Exception:
                        token_budget = 0
                    try:
                        wall_budget_sec = float(os.environ.get("SELFPLAY_WALLTIME_BUDGET_SEC", "0") or 0.0)
                    except Exception:
                        wall_budget_sec = 0.0
                    used_tokens_approx = 0
                    t0 = __import__("time").perf_counter()
                    # Build persistent feedback/rules context
                    feedback_lines: List[str] = []
                    try:
                        fam = str(((best[2] or {}).get("rep", {}) or {}).get("first_failure") or (best[2] or {}).get("policy_reason") or "")
                        fam = _normalize_failure(fam) if fam else ""
                        if fam:
                            feedback_lines.append("# FEEDBACK family=" + fam)
                        neg_hint = _sample_family_negative(fam) if fam else None
                        if neg_hint:
                            for ln in str(neg_hint).splitlines()[:20]:
                                feedback_lines.append("# NEG " + ln)
                    except Exception:
                        pass
                    # Scratchpad (unified contract) carried across inner cycles
                    scratchpad = {
                        "latent": {"hypotheses": [], "invariants": [], "todo": []},
                        "answer_state": {"draft": "", "diffs": [], "tests": {"passed": [], "failed": []}},
                    }
                    try:
                        ptxt_struct = _maybe_inject_structured(ptxt, task_name, cfg)
                    except Exception:
                        ptxt_struct = ptxt
                    # Adaptive outer loop over K steps with inner latent cycles n per step
                    budget_K = int(cfg.get("budget_K", 3))
                    inner_n = int(cfg.get("inner_n", 3))
                    tol = float(cfg.get("tol", 1e-3))
                    min_steps = int(cfg.get("min_steps", 1))
                    patience = int(cfg.get("patience", 1))
                    # Curriculum-based scheduling
                    try:
                        L_curr = int(level_before)
                        if L_curr <= 1:
                            # Easier levels: allow more patience/steps
                            patience = max(patience, 2)
                        elif L_curr >= 4:
                            # Harder levels: cap halting tighter
                            patience = max(1, min(patience, 2))
                    except Exception:
                        pass
                    patience_ctr = 0
                    # TRM-inspired exploration and halting budget
                    try:
                        p_explore = float(os.environ.get("SELFPLAY_REFINE_EXPLORATION_P", "0.1") or 0.1)
                    except Exception:
                        p_explore = 0.1
                    # Anneal exploration over refinement steps k
                    def _anneal(p0: float, step_k: int, total_K: int) -> float:
                        try:
                            return max(0.01, p0 * (1.0 - float(step_k) / float(max(1, total_K))))
                        except Exception:
                            return p0
                    try:
                        halt_max = int(os.environ.get("SELFPLAY_HALT_MAX_STEPS", "0") or 0)
                    except Exception:
                        halt_max = 0
                    try:
                        sp_margin = float(os.environ.get("SELFPLAY_VERIFIER_SP_MARGIN", "0.02") or 0.02)
                    except Exception:
                        sp_margin = 0.02
                    try:
                        v_every = int(os.environ.get("SELFPLAY_VERIFIER_EVERY", "2") or 2)
                    except Exception:
                        v_every = 2
                    halt_reason = "budget_exhausted"
                    k_taken = 0
                    aborted = False
                    resets = 0
                    try:
                        max_resets = int(os.environ.get("SELFPLAY_REFINE_MAX_RESETS", "1") or 1)
                    except Exception:
                        max_resets = 1
                    for k in range(budget_K):
                        # Wall-time budget check
                        try:
                            if wall_budget_sec > 0 and (__import__("time").perf_counter() - t0) >= wall_budget_sec:
                                halt_reason = "time_budget"
                                aborted = True
                                break
                        except Exception:
                            pass
                        k_taken = k + 1
                        # Inner latent refinement cycles (cheap): update scratchpad only
                        try:
                            sp_txt = json.dumps(scratchpad, ensure_ascii=False)
                        except Exception:
                            sp_txt = str(scratchpad)
                        # Attach targeted failing example(s) into feedback for guided refinement
                        try:
                            rep_bf = (best[2] or {}).get("rep", {}) if isinstance(best, tuple) else {}
                            mm = rep_bf.get("first_mismatch") if isinstance(rep_bf, dict) else None
                            if isinstance(mm, dict):
                                feedback_lines.append("# FAIL input=" + json.dumps(mm.get("inp")))
                                feedback_lines.append("# FAIL expected=" + json.dumps(mm.get("want")))
                                feedback_lines.append("# FAIL got=" + json.dumps(mm.get("got")))
                        except Exception:
                            pass
                        base_inner = (
                            ptxt_struct
                            + ("\n\n" + "\n".join(feedback_lines) + "\n" if feedback_lines else "\n")
                            + "\n# SCRATCHPAD (JSON). Update only the JSON; return JSON.\n"
                            + sp_txt
                            + "\n# Update the scratchpad. Keep it compact, actionable.\n"
                        )
                        for _ in range(max(1, inner_n)):
                            # Generate m branched updates; pick best by cheap heuristic
                            candidates_sp: List[Tuple[int, Dict[str, Any], str]] = []
                            for _j in range(max(1, inner_m)):
                                try:
                                    upd = generate_text(tok, model, base_inner, max_new_tokens=128)
                                    used_tokens_approx += int(max(1, len(upd) // 4))
                                    if token_budget > 0 and used_tokens_approx >= token_budget:
                                        halt_reason = "token_budget"
                                        aborted = True
                                        break
                                    sp_new = None
                                    try:
                                        sp_new = json.loads(upd)  # type: ignore
                                    except Exception:
                                        sp_new = copy.deepcopy(scratchpad)
                                        sp_new["latent"]["todo"] = (sp_new.get("latent", {}).get("todo", []) or []) + [upd[:200]]
                                    # Heuristic score: more hypotheses/invariants/todo items preferred
                                    try:
                                        hyp = len(sp_new.get("latent", {}).get("hypotheses", []) or [])
                                        inv = len(sp_new.get("latent", {}).get("invariants", []) or [])
                                        todo = len(sp_new.get("latent", {}).get("todo", []) or [])
                                        score_h = int(hyp + inv + min(3, todo))
                                    except Exception:
                                        score_h = 0
                                    candidates_sp.append((score_h, sp_new, upd))
                                except Exception:
                                    continue
                            if aborted:
                                break
                            if candidates_sp:
                                candidates_sp.sort(key=lambda t: t[0], reverse=True)
                                best_sp = candidates_sp[0][1]
                                scratchpad = best_sp
                                try:
                                    sp_txt = json.dumps(scratchpad, ensure_ascii=False)
                                except Exception:
                                    sp_txt = str(scratchpad)
                                base_inner = base_inner.rsplit("\n# SCRATCHPAD", 1)[0] + "\n# SCRATCHPAD (JSON). Update only the JSON; return JSON.\n" + sp_txt + "\n"
                            # Budget check each inner iteration
                            try:
                                if wall_budget_sec > 0 and (__import__("time").perf_counter() - t0) >= wall_budget_sec:
                                    halt_reason = "time_budget"
                                    aborted = True
                                    break
                            except Exception:
                                pass
                        if aborted:
                            break
                        # Phase B for this outer step: generate candidate code using updated scratchpad
                        try:
                            k2 = int(cfg.get("n_samples_phase2", cfg.get("n_samples", 8)))
                        except Exception:
                            k2 = int(cfg.get("n_samples", 8))
                        try:
                            sp_final = json.dumps(scratchpad, ensure_ascii=False)
                        except Exception:
                            sp_final = str(scratchpad)
                        ptxt_b = base_inner + "\n# Use the scratchpad to produce the final solution.\n"
                        ptxt_b += "\n# SCRATCHPAD FINAL\n" + sp_final + "\n"
                        cands_b = sample(tok, model, ptxt_b, n=k2, max_new_tokens=int(cfg.get("max_tokens", 256)), stop=["```"])
                        try:
                            used_tokens_approx += int(sum(len(cb) for cb in cands_b) // 4)
                        except Exception:
                            pass
                        if token_budget > 0 and used_tokens_approx >= token_budget:
                            halt_reason = "token_budget"
                            aborted = True
                            # No candidates to evaluate due to budget
                            results_b = []
                            break
                        results_b: List[Tuple[str, str, Dict[str, Any]]] = []
                        for code_b in cands_b:
                            # Precheck Phase-B candidate: extract body then syntax + subset tests + quick verifier
                            code_b_s = code_b.lstrip("\ufeff")
                            # Try to extract fenced body similar to Phase-A
                            def _extract_fenced_inner(txt: str) -> str | None:
                                if txt.count("```") < 2:
                                    return None
                                try:
                                    s = txt
                                    first_nl = s.find("\n")
                                    next_fence = s.find("```", first_nl + 1) if first_nl != -1 else -1
                                    fence_end = next_fence if next_fence != -1 else s.rfind("```")
                                    if first_nl == -1 or fence_end == -1 or fence_end <= first_nl:
                                        return None
                                    inner = s[first_nl + 1:fence_end]
                                    lines = inner.splitlines()
                                    if lines and re.match(r"^[a-zA-Z0-9_+-]+$", lines[0].strip()):
                                        inner = "\n".join(lines[1:])
                                    inner = inner.strip()
                                    return inner if inner else None
                                except Exception:
                                    return None
                            body_b = _extract_fenced_inner(code_b_s)
                            if body_b is None:
                                if re.search(r"^\s*def\s+solve\s*\(.*\):\s*$", code_b_s, flags=re.MULTILINE):
                                    body_b = code_b_s
                                else:
                                    results_b.append(("fail", code_b, {"score": 0.0, "reason": "no_def_solve"}))
                                    continue
                            try:
                                _ = ast.parse(body_b)
                                _syntax_ok_b = True
                            except Exception:
                                _syntax_ok_b = False
                            if not _syntax_ok_b:
                                results_b.append(("fail", code_b, {"score": 0.0, "reason": "syntax_error"}))
                                continue
                            # HITL import approval gate (GF Phase-B path)
                            try:
                                _mods_union_b = sorted(set((_extract_imports(code_b) or []) + (_extract_imports(body_b) or [])))
                                if not _maybe_gate_imports(_mods_union_b, bool(cfg.get("require_import_approval", False)), int(cfg.get("approval_timeout", 60))):
                                    results_b.append(("fail", code_b, {"score": 0.0, "reason": "imports_unapproved"}))
                                    continue
                            except Exception:
                                pass
                            try:
                                precheck_k_b = int(os.environ.get("SELFPLAY_PRECHECK_K", "3") or 3)
                            except Exception:
                                precheck_k_b = 3
                            if precheck_k_b > 0:
                                pr_sub_b, rep_sub_b = run_subset_tests(body_b, spec, k=precheck_k_b)
                                try:
                                    if bool(cfg.get("use_verifier_precheck", True)):
                                        from modules.verifier.service import VerifierServiceConfig, quick_risk as verifier_quick_risk  # type: ignore
                                        vcfg_q_b = VerifierServiceConfig(
                                            model=str(cfg.get("verifier_model", "meta-llama/Llama-3.1-8B-Instruct")),
                                            backend=str(cfg.get("verifier_backend", "hf")),
                                            adapter_dir=(str(cfg.get("verifier_adapter_dir", "")) or None),
                                            adapter_bank=(str(cfg.get("verifier_adapter_bank", "")) or None),
                                            structured_mode=str(cfg.get("verifier_structured_mode", "json")),
                                            timeout_sec=int(max(1, int(cfg.get("verifier_quick_timeout", 5))))
                                        )
                                        _obs_key_b = f"qv::{hash(ptxt_b)}::{task_name}"
                                        if _obs_key_b in _qv_cache:
                                            risk_q_b = float(_qv_cache[_obs_key_b])
                                        else:
                                            risk_q_b = verifier_quick_risk({"kind": "code", "content": ptxt_b}, {"goal": task_name}, vcfg_q_b)
                                            _qv_cache[_obs_key_b] = float(risk_q_b)
                                    else:
                                        risk_q_b = 0.5
                                except Exception:
                                    risk_q_b = 0.5
                                try:
                                    vmax_pre_b = float(cfg.get("verifier_precheck_max_risk", 0.9))
                                except Exception:
                                    vmax_pre_b = 0.9
                                if (pr_sub_b <= 0.0) and (risk_q_b > vmax_pre_b):
                                    results_b.append(("fail", code_b, {"score": 0.0, "reason": "precheck_fail", "v_risk": float(risk_q_b), "pre_pr": float(pr_sub_b)}))
                                    continue
                            ok_b, rep_b = run_and_test(body_b, spec)
                            sc_b = float(rep_b.get("passed", 0)) / float(max(1, rep_b.get("total", 1))) if isinstance(rep_b, dict) else 0.0
                            meta_b: Dict[str, Any] = {"rep": rep_b, "score": sc_b, "score_before": current_score, "score_after": sc_b}
                            rew_b, comps_b = _compute_reward(meta_b)
                            meta_b["reward"] = float(rew_b)
                            meta_b["reward_components"] = comps_b
                            results_b.append(("ok" if ok_b else "fail", code_b, meta_b))
                        pick_b = max(results_b, key=lambda r: r[2].get("reward", r[2].get("score", -1.0))) if results_b else None
                        new_score = float((pick_b[2] or {}).get("score", -1.0)) if pick_b else current_score
                        # Update EMA and use it for adaptive halting
                        try:
                            ema_score = (1.0 - ema_alpha) * float(ema_score) + ema_alpha * float(new_score)
                        except Exception:
                            ema_score = new_score
                        score_trace.append(new_score)
                        # Optional verifier success_prob for gating (throttled and only when small ema delta)
                        v_sp_new = v_sp_curr
                        run_v = False
                        if pick_b:
                            try:
                                # Only run verifier every v_every steps OR when ema improvement is marginal
                                ema_delta = float(ema_score) - float(current_score)
                                run_v = ((k_taken % max(1, v_every)) == 0) or (ema_delta < (tol * 2.0))
                            except Exception:
                                run_v = (k_taken % max(1, v_every)) == 0
                            if run_v:
                                try:
                                    if bool(cfg.get("use_verifier", True)):
                                        from modules.verifier.service import VerifierServiceConfig, verify as verifier_run  # type: ignore
                                        vcfg = VerifierServiceConfig(
                                            model=str(cfg.get("verifier_model", "meta-llama/Llama-3.1-8B-Instruct")),
                                            backend=str(cfg.get("verifier_backend", "hf")),
                                            adapter_dir=(str(cfg.get("verifier_adapter_dir", "")) or None),
                                            adapter_bank=(str(cfg.get("verifier_adapter_bank", "")) or None),
                                            structured_mode=str(cfg.get("verifier_structured_mode", "json")),
                                            timeout_sec=int(max(3, int(cfg.get("verifier_timeout", 15)) // 3)),
                                            calibrate=False,
                                            calib_model=None,
                                            log_prompts=False,
                                        )
                                        trace_b = {"obs": {"kind": "code", "content": ptxt}, "plan": {}, "action": {"completion": pick_b[1]}, "result": {"status": "pending"}}
                                        vres_b = verifier_run(trace_b, vcfg)
                                        v_sp_new = float(vres_b.get("success_prob", v_sp_curr))
                                except Exception:
                                    v_sp_new = v_sp_curr
                        # Exploration/acceptance logic
                        explore_take = False
                        try:
                            import random as _r  # type: ignore
                            explore_take = (_r.random() < _anneal(p_explore, k_taken, budget_K))
                        except Exception:
                            explore_take = False
                        accept_reason = None
                        should_take = False
                        if pick_b:
                            if ema_score > current_score + tol:
                                should_take = True
                                accept_reason = "ema"
                            elif v_sp_new > (v_sp_curr + sp_margin):
                                should_take = True
                                accept_reason = "verifier"
                            elif explore_take:
                                should_take = True
                                accept_reason = "explore"
                        if should_take:
                            current_code = pick_b[1]
                            current_score = ema_score
                            v_sp_curr = v_sp_new
                            patience_ctr = 0
                            try:
                                mem.log({
                                    "step": step,
                                    "mode": "arena_gf",
                                    "k": int(k_taken),
                                    "accept": True,
                                    "reason": accept_reason,
                                    "ema": float(ema_score),
                                    "v_sp": float(v_sp_curr),
                                })
                            except Exception:
                                pass
                        else:
                            patience_ctr += 1
                            try:
                                mem.log({
                                    "step": step,
                                    "mode": "arena_gf",
                                    "k": int(k_taken),
                                    "accept": False,
                                    "ema": float(ema_score),
                                    "v_sp": float(v_sp_curr),
                                    "patience_ctr": int(patience_ctr),
                                })
                            except Exception:
                                pass
                            if k_taken >= max(1, min_steps) and patience_ctr >= max(1, patience):
                                # Reset-on-stagnation once if allowed: sample fresh candidate and continue
                                if resets < max_resets:
                                    resets += 1
                                    patience_ctr = 0
                                    # Sample a new candidate from original prompt
                                    try:
                                        fresh = sample(tok, model, ptxt, n=1, max_new_tokens=int(cfg.get("max_tokens", 256)), stop=["```"])
                                        if fresh:
                                            current_code = fresh[0]
                                            # Evaluate immediate score for new seed
                                            ok_b2, rep_b2 = run_and_test(current_code, spec)
                                            current_score = float(rep_b2.get("passed", 0)) / float(max(1, rep_b2.get("total", 1))) if isinstance(rep_b2, dict) else 0.0
                                            score_trace.append(current_score)
                                            try:
                                                mem.log({
                                                    "step": step,
                                                    "mode": "arena_gf",
                                                    "reset": True,
                                                    "k": int(k_taken),
                                                    "score_after_reset": float(current_score),
                                                })
                                            except Exception:
                                                pass
                                            continue
                                    except Exception:
                                        pass
                                halt_reason = "no_improvement"
                                break
                        # Hard cap on refinement steps if requested
                        if halt_max > 0 and k_taken >= halt_max:
                            halt_reason = "halt_max"
                            break
                        if aborted:
                            break
                    # Prepare final tuple and logs
                    final = ("ok" if current_score > 0 else "fail", current_code, {"score": current_score, "score_before": score_before, "score_after": current_score})
                    try:
                        v_risk = float(best[2].get("v_risk", 0.5))
                        v_sp = float(best[2].get("v_sp", 0.5))
                    except Exception:
                        v_risk, v_sp = 0.5, 0.5
                    try:
                        wm_rank = None
                        if bool(cfg.get("wm_plan_rank", False)) and wm_prior is not None and winners:
                            acts = [{"completion": r[1]} for r in winners]
                            scored = wm_prior.rank_actions({"kind": "code", "content": ptxt}, {}, acts)
                            order = [s.get("action", {}).get("completion", "") for s in scored]
                            if best[1] in order:
                                wm_rank = int(order.index(best[1]))
                    except Exception:
                        wm_rank = None
                    score_after = float(current_score)
                    mem.log({
                        "step": step,
                        "mode": "arena_gf",
                        "level": level_before,
                        "status": ("pass" if (final[0] == "ok") else "fail"),
                        "score_before": float(score_before),
                        "score_after": float(score_after),
                        "assimilation_gain": float(max(0.0, score_after - score_before)),
                        "k_taken": int(k_taken),
                        "inner_n": int(inner_n),
                        "score_trace": score_trace,
                        "halt_reason": halt_reason,
                        "reason_for_halt": halt_reason,
                        "cost": {"tokens_approx": int(used_tokens_approx), "wall_time_sec": float(max(0.0, __import__("time").perf_counter() - t0))},
                        "reward": float((final[2] or {}).get("reward", (final[2] or {}).get("score", score_after))) if isinstance(final, tuple) else float(score_after),
                        "reward_components": (final[2] or {}).get("reward_components") if isinstance(final, tuple) else None,
                        "verifier": {"risk": v_risk, "success_prob": v_sp},
                        "wm_rank": wm_rank,
                        "train_loss": None,
                    })
                    try:
                        add_episode(
                            "pass" if (final[0] == "ok") else "fail",
                            tokens_approx=int(used_tokens_approx),
                            wall_time_sec=float(max(0.0, __import__("time").perf_counter() - t0)),
                        )
                    except Exception:
                        pass
                    curr.observe(pass1=(final[0] == "ok"), score=float(score_after))
                    try:
                        task_bank_update(task_name, passed=(final[0] == "ok"))
                    except Exception:
                        pass
                    try:
                        task_bank_update_assim(task_name, float(max(0.0, score_after - score_before)))
                    except Exception:
                        pass
                    # Store solution in CodeMemory
                    try:
                        if code_mem is not None and isinstance(final, tuple):
                            code_mem.store_solution(problem_id=str(spec.get("name")), prompt=base_prompt, solution=final[1], success=(final[0] == "ok"), metadata={"tags": ["selfplay", "arena", "gf"]})
                            if code_mem_dir:
                                code_mem.save(code_mem_dir)
                    except Exception:
                        pass
                else:
                    # Original SFT-based adaptation
                    last_loss = sft_step(tok, model, ptxt, best[1], lr=float(cfg.get("lr", 1e-4)), steps=int(cfg.get("train_steps", 10)))
                    # Rich telemetry: include verifier risk/sp and WM ranking position if available
                    try:
                        v_risk = float(best[2].get("v_risk", 0.5))
                        v_sp = float(best[2].get("v_sp", 0.5))
                    except Exception:
                        v_risk, v_sp = 0.5, 0.5
                    try:
                        wm_rank = None
                        if bool(cfg.get("wm_plan_rank", False)) and wm_prior is not None:
                            acts = [{"completion": r[1]} for r in winners]
                            scored = wm_prior.rank_actions({"kind": "code", "content": ptxt}, {}, acts)
                            order = [s.get("action", {}).get("completion", "") for s in scored]
                            if best[1] in order:
                                wm_rank = int(order.index(best[1]))
                    except Exception:
                        wm_rank = None
                    mem.log({
                        "step": step,
                        "mode": "arena",
                        "level": level_before,
                        "status": "pass",
                        "score": float(best[2]["score"]),
                        "reward": float(best[2].get("reward", best[2]["score"])),
                        "reward_components": best[2].get("reward_components"),
                        "verifier": {"risk": v_risk, "success_prob": v_sp},
                        "wm_rank": wm_rank,
                        "train_loss": (float(last_loss) if last_loss is not None else None),
                    })
                    curr.observe(pass1=True, score=float(best[2]["score"]))
                    try:
                        task_bank_update(task_name, passed=True)
                    except Exception:
                        pass
                    # Store passing solution in CodeMemory
                    try:
                        if code_mem is not None:
                            code_mem.store_solution(problem_id=str(spec.get("name")), prompt=base_prompt, solution=best[1], success=True, metadata={"tags": ["selfplay", "arena"]})
                            if code_mem_dir:
                                code_mem.save(code_mem_dir)
                    except Exception:
                        pass
            else:
                worst = min(results, key=lambda r: r[2].get("score", -1.0)) if results else ("fail", "", {"score": -1.0})
                last_neg = None
                # Run contrastive update on worst candidate regardless of healing setting
                if worst[1]:
                    last_neg = contrastive_step(tok, model, ptxt, neg=worst[1], lr=float(cfg.get("lr", 1e-4)), steps=int(cfg.get("neg_steps", 3)))
                # Optional family-contrastive from negatives bank by failure family
                try:
                    fam = str(((worst[2] or {}).get("rep", {}) or {}).get("first_failure") or (worst[2] or {}).get("policy_reason") or "")
                    fam = _normalize_failure(fam)
                    enable_family = str(os.environ.get("SELFPLAY_FAMILY_CONTRASTIVE", "0")).strip() not in ("", "0", "false", "False")
                    if fam and enable_family:
                        alt_neg = _sample_family_negative(fam)
                        if alt_neg:
                            _ = contrastive_step(tok, model, ptxt, neg=alt_neg, lr=float(cfg.get("lr", 1e-4)), steps=1)
                except Exception:
                    pass
                # Include verifier risk/sp if present on worst candidate
                try:
                    v_risk_w = float(worst[2].get("v_risk", 0.5))
                    v_sp_w = float(worst[2].get("v_sp", 0.5))
                except Exception:
                    v_risk_w, v_sp_w = 0.5, 0.5
                mem.log({
                    "step": step,
                    "mode": "arena",
                    "level": level_before,
                    "status": "fail",
                    "score": float(worst[2].get("score", -1.0)),
                    "verifier": {"risk": v_risk_w, "success_prob": v_sp_w},
                    "train_loss": (float(last_neg) if last_neg is not None else None),
                    "healed": bool(worst[2].get("healed", False)),
                })
                curr.observe(pass1=False, score=float(worst[2].get("score", -1.0)))
                try:
                    task_bank_update(task_name, passed=False)
                except Exception:
                    pass
                # Optionally store failing attempt for retrieval (low quality)
                try:
                    if code_mem is not None and worst[1]:
                        code_mem.store_solution(problem_id=str(spec.get("name")), prompt=base_prompt, solution=worst[1], success=False, metadata={"tags": ["selfplay", "arena", "neg"]})
                        if code_mem_dir:
                            code_mem.save(code_mem_dir)
                except Exception:
                    pass

            # Unified micro-step training bus (default on)
            try:
                _ena_all = str(os.environ.get("SELFPLAY_ENABLE_ALL", "1")).strip().lower() not in ("", "0", "false", "no", "off")
            except Exception:
                _ena_all = True
            if _ena_all and results:
                try:
                    lr_bus = float(os.environ.get("SELFPLAY_MICRO_LR", str(cfg.get("lr", 1e-4))) or cfg.get("lr", 1e-4))
                except Exception:
                    lr_bus = float(cfg.get("lr", 1e-4))
                # DPO/KTO preference micro-step if both best and worst are available
                try:
                    best_any = max(results, key=lambda r: r[2].get("reward", r[2].get("score", -1.0)))
                    worst_any = min(results, key=lambda r: r[2].get("reward", r[2].get("score", 1e9)))
                    if best_any[1] and worst_any[1] and best_any[1] != worst_any[1]:
                        algo = str(os.environ.get("SELFPLAY_PREF_ALGO", "dpo")).lower()
                        if algo == "kto":
                            _ = kto_step(tok, model, ptxt, best_any[1], worst_any[1], lr=lr_bus, tau=float(os.environ.get("SELFPLAY_KTO_TAU", "1.0") or 1.0))
                        else:
                            _ = dpo_step(tok, model, ptxt, best_any[1], worst_any[1], lr=lr_bus, beta=float(os.environ.get("SELFPLAY_DPO_BETA", "0.1") or 0.1))
                except Exception:
                    pass
                # UL2 span corruption micro-step on prompt
                try:
                    _ = ul2_span_corruption_loss(tok, model, ptxt, mask_frac=float(os.environ.get("SELFPLAY_UL2_FRAC", "0.15") or 0.15), mean_span=int(os.environ.get("SELFPLAY_UL2_MEAN_SPAN", "3") or 3), lr=lr_bus)
                except Exception:
                    pass
            # Preference micro-steps (DPO/KTO) on multiple pairs, then PPO-lite: fallback RL update using scalar reward with EMA baseline
            try:
                # DPO/KTO on top-k vs bottom-k pairs (capped)
                try:
                    lr_bus = float(cfg.get("lr", 1e-4))
                except Exception:
                    lr_bus = 1e-4
                algo = str(os.environ.get("SELFPLAY_PREF_ALGO", "dpo")).lower()
                ordered_any = sorted(results, key=lambda r: r[2].get("reward", r[2].get("score", -1.0)), reverse=True)
                try:
                    top_k = max(1, int(os.environ.get("SELFPLAY_PREF_TOPK", "1") or 1))
                except Exception:
                    top_k = 1
                try:
                    bot_k = max(1, int(os.environ.get("SELFPLAY_PREF_BOTTOMK", "1") or 1))
                except Exception:
                    bot_k = 1
                try:
                    max_pairs = max(1, int(os.environ.get("SELFPLAY_PREF_TRAIN_PAIRS", "1") or 1))
                except Exception:
                    max_pairs = 1
                pairs_done = 0
                tops_any = ordered_any[: min(top_k, len(ordered_any))]
                bots_any = list(reversed(ordered_any))[: min(bot_k, len(ordered_any))]
                for g in tops_any:
                    for b in bots_any:
                        if pairs_done >= max_pairs:
                            break
                        if not g[1] or not b[1] or g[1] == b[1]:
                            continue
                        if algo == "kto":
                            _ = kto_step(tok, model, ptxt, g[1], b[1], lr=lr_bus, tau=float(os.environ.get("SELFPLAY_KTO_TAU", "1.0") or 1.0))
                        else:
                            _ = dpo_step(tok, model, ptxt, g[1], b[1], lr=lr_bus, beta=float(os.environ.get("SELFPLAY_DPO_BETA", "0.1") or 0.1))
                        pairs_done += 1
                # Choose a candidate to reinforce for PPO-lite (prefer the highest reward if available)
                cand = max(results, key=lambda r: r[2].get("reward", r[2].get("score", -1.0)))
                comp = float(cand[2].get("reward", cand[2].get("score", 0.0)))
                # Maintain a simple EMA baseline on the model for advantage estimation
                ema_alpha = float(os.environ.get("SELFPLAY_RL_BASELINE_ALPHA", "0.2") or 0.2)
                prev = getattr(model, "_rl_baseline", None)
                if prev is None:
                    baseline = comp
                else:
                    baseline = (1.0 - float(ema_alpha)) * float(prev) + float(ema_alpha) * comp
                setattr(model, "_rl_baseline", float(baseline))
                adv = comp - float(baseline)
                # Optional reference model for KL anchoring (load on selected big GPUs)
                ref = getattr(model, "_ppo_ref", None)
                if ref is None and str(os.environ.get("SELFPLAY_PPO_REF", "1")).strip() not in ("0", "false", "no", "off"):
                    ref = _load_ref_model_for_ppo(model, cfg)
                    if ref is not None:
                        setattr(model, "_ppo_ref", ref)
                kl_coef = float(os.environ.get("SELFPLAY_PPO_KL_COEF", "0.01") or 0.01)
                _ = ppo_lite_step(tok, model, ptxt, cand[1], advantage=float(adv), lr=lr_bus, kl_coef=kl_coef, ref_model=ref)
            except Exception:
                pass

        # Assimilation-gated curriculum nudge (when dwell allows)
        try:
            stats = task_bank_stats(task_name)
            assim = float(stats.get("assim_ema", 0.0) or 0.0)
            pass_window = (statistics.mean(curr.win_hist) if curr.win_hist else 0.0)  # type: ignore[arg-type]
            if getattr(curr, "_since_change", 0) >= getattr(curr, "_dwell_min", 5):
                if pass_window > 0.7 and assim > 0.1:
                    curr.level += 1
                    curr._since_change = 0
                elif pass_window < 0.2 and assim < 0.05 and curr.level > 0:
                    curr.level -= 1
                    curr._since_change = 0
        except Exception:
            pass
        # Gate curriculum changes via HITL if requested
        level_after = curr.level
        if level_after != level_before:
            metrics = {"sr_window": (statistics.mean(curr.win_hist) if curr.win_hist else 0.0)}  # type: ignore[arg-type]
            level_final = _maybe_gate_curriculum(level_before, level_after, metrics, bool(cfg.get("require_curriculum_approval", False)), int(cfg.get("approval_timeout", 60)))
            curr.level = int(level_final)
        if step % int(cfg.get("ckpt_every", 200)) == 0 and step > 0:
            save_adapters(model, cfg.get("ckpt_path", "adapters.pt"))
        # Telemetry-only: append verifier/wm summary to last mem log
        try:
            pass  # mem.log already includes scores; richer telemetry could be added here
        except Exception:
            pass
        step += 1
        # Graceful stop conditions
        try:
            if max_steps > 0 and step >= max_steps:
                break
            if stop_file and Path(stop_file).exists():
                break
        except Exception:
            pass



if __name__ == "__main__":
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
        "n_samples": _env_int("SELFPLAY_N_SAMPLES", 8),
        "max_tokens": _env_int("SELFPLAY_MAX_TOKENS", 256),
        "lr": _env_float("SELFPLAY_LR", 1e-4),
        "train_steps": _env_int("SELFPLAY_TRAIN_STEPS", 10),
        "neg_steps": _env_int("SELFPLAY_NEG_STEPS", 3),
        "ckpt_every": _env_int("SELFPLAY_CKPT_EVERY", 200),
        # Default adapters path under repo models/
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
        "evo_train_survivors": _env_bool("SELFPLAY_EVO_TRAIN_SURVIVORS", False),
        "evo_train_steps": _env_int("SELFPLAY_EVO_TRAIN_STEPS", 3),
        # HITL curriculum approval
        "require_curriculum_approval": _env_bool("SELFPLAY_REQUIRE_CURRICULUM_APPROVAL", False),
        "approval_timeout": _env_int("SELFPLAY_APPROVAL_TIMEOUT", 60),
        # Logging/memory
        "mem_path": _env_str(
            "SELFPLAY_MEM_PATH",
            str(data_path("progress.jsonl")),
        ),
        "log_prompts": _env_bool("SELFPLAY_LOG_PROMPTS", False),
        # Advanced
        "apply_meta": _env_bool("SELFPLAY_APPLY_META", True),
        "enable_metaopt": _env_bool("SELFPLAY_ENABLE_METAOPT", True),
        "force_lora_inject": _env_bool("SELFPLAY_FORCE_LORA", False),
        # Enable auto LoRA by default to ensure trainable params when none are set
        "auto_lora_if_frozen": _env_bool("SELFPLAY_AUTO_LORA_IF_FROZEN", True),
        "adapter_dir": _env_str("SELFPLAY_ADAPTER_DIR", ""),
        # Prefer direct HF model by default for local training
        "direct_model": _env_bool("SELFPLAY_DIRECT_MODEL", True),
        "log_console": _env_bool("SELFPLAY_LOG_CONSOLE", False),
        # Verifier defaults and exploration/adaptation knobs (enabled by default, overridable via env)
        "use_verifier_precheck": _env_bool("SELFPLAY_USE_VERIFIER_PRECHECK", True),
        "verifier_precheck_max_risk": _env_float("SELFPLAY_VERIFIER_PRECHECK_MAX_RISK", 0.9),
        "use_verifier": _env_bool("SELFPLAY_USE_VERIFIER", True),
        "verifier_max_risk": _env_float("SELFPLAY_VERIFIER_MAX_RISK", 0.8),
        "adaptive_mode": _env_bool("SELFPLAY_ADAPTIVE_MODE", True),
    }
    episode_loop(cfg)

