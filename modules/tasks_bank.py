from __future__ import annotations

from .common_imports import *
from .paths import data_path


def task_bank_path() -> Path:
    return data_path("selfplay", "task_bank.jsonl")


def parse_denylist() -> set[str]:
    try:
        dl = str(os.environ.get("SELFPLAY_TASK_DENYLIST", "")).strip()
        if not dl:
            return set()
        return set(x.strip() for x in dl.split(",") if x.strip())
    except Exception:
        return set()


def task_bank_load() -> Dict[str, Any]:
    bank: Dict[str, Any] = {}
    try:
        p = task_bank_path()
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                    name = str(obj.get("name", "")).strip()
                    if name:
                        bank[name] = obj
                except Exception:
                    continue
        # Purge denylisted
        try:
            deny = parse_denylist()
            if deny:
                changed = False
                for name in list(bank.keys()):
                    if name in deny:
                        bank.pop(name, None)
                        changed = True
                if changed:
                    task_bank_save(bank)
        except Exception:
            pass
    except Exception:
        bank = {}
    return bank


def task_bank_save(bank: Dict[str, Any]) -> None:
    try:
        p = task_bank_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            for name, obj in bank.items():
                try:
                    f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                except Exception:
                    continue
    except Exception:
        pass


def task_bank_add(spec: Dict[str, Any]) -> None:
    try:
        bank = task_bank_load()
        name = str(spec.get("name", "")).strip() or "gen_task"
        if name in parse_denylist():
            return
        if name not in bank:
            bank[name] = {"name": name, "spec": spec, "n": 0, "wins": 0, "last_ts": int(__import__("time").time())}
            task_bank_save(bank)
    except Exception:
        pass


def task_bank_update(name: str, passed: bool) -> None:
    try:
        bank = task_bank_load()
        if name in bank:
            bank[name]["n"] = int(bank[name].get("n", 0)) + 1
            if passed:
                bank[name]["wins"] = int(bank[name].get("wins", 0)) + 1
            bank[name]["last_ts"] = int(__import__("time").time())
            task_bank_save(bank)
    except Exception:
        pass


def task_bank_update_assim(name: str, gain: float) -> None:
    """Update assimilation statistics for a task: simple EMA of gain and count.

    gain is expected in [0, 1]. We keep an EMA with alpha from env (default 0.2).
    """
    try:
        bank = task_bank_load()
        if name not in bank:
            return
        try:
            alpha = float(os.environ.get("SELFPLAY_ASSIM_ALPHA", "0.2") or 0.2)
        except Exception:
            alpha = 0.2
        prev = float(bank[name].get("assim_ema", 0.0) or 0.0)
        new_ema = (1.0 - alpha) * prev + alpha * float(max(0.0, min(1.0, float(gain))))
        bank[name]["assim_ema"] = float(new_ema)
        bank[name]["assim_n"] = int(bank[name].get("assim_n", 0)) + 1
        task_bank_save(bank)
    except Exception:
        pass


def task_bank_pick(explore_p: float) -> Dict[str, Any] | None:
    try:
        import random as _r  # type: ignore
        bank = task_bank_load()
        if (not bank) or (_r.random() < max(0.0, min(1.0, float(explore_p)))):
            return None
        # UCB1 over tasks
        T = sum(int(v.get("n", 0)) for v in bank.values())
        T = max(1, int(T))
        def _ucb(obj: Dict[str, Any]) -> float:
            n = max(1, int(obj.get("n", 0)))
            w = float(obj.get("wins", 0)) / float(n)
            return w + math.sqrt(2.0 * math.log(T) / float(n))
        best = max(bank.values(), key=_ucb)
        spec = best.get("spec")
        return spec if isinstance(spec, dict) else None
    except Exception:
        return None


def task_bank_stats(name: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        bank = task_bank_load()
        if name in bank:
            entry = bank[name]
            n = int(entry.get("n", 0))
            wins = int(entry.get("wins", 0))
            T = sum(int(v.get("n", 0)) for v in bank.values())
            T = max(1, int(T))
            n_eff = max(1, n)
            ucb = (float(wins) / float(n_eff)) + math.sqrt(2.0 * math.log(T) / float(n_eff))
            out = {"n": n, "wins": wins, "ucb": float(ucb)}
            try:
                if "assim_ema" in entry:
                    out["assim_ema"] = float(entry.get("assim_ema", 0.0) or 0.0)
                    out["assim_n"] = int(entry.get("assim_n", 0) or 0)
            except Exception:
                pass
    except Exception:
        out = {}
    return out


def task_hash(spec: Dict[str, Any]) -> str:
    try:
        import hashlib as _hl  # type: ignore
        sig = str(spec.get("signature", ""))
        name = str(spec.get("name", ""))
        tests = spec.get("tests", [])
        key = {"name": name, "signature": sig, "tests": tests}
        blob = json.dumps(key, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return _hl.sha1(blob).hexdigest()
    except Exception:
        return ""


def summarize_tests(spec: Dict[str, Any]) -> Dict[str, Any]:
    try:
        tests = spec.get("tests", [])
        ints: List[int] = []
        list_lens: List[int] = []
        str_lens: List[int] = []
        for t in tests[:64]:
            for a in (t.get("inp", []) if isinstance(t, dict) else []):
                if isinstance(a, bool):
                    continue
                if isinstance(a, int):
                    ints.append(int(a))
                elif isinstance(a, str):
                    str_lens.append(len(a))
                elif isinstance(a, list):
                    list_lens.append(len(a))
        out: Dict[str, Any] = {"tests": int(len(tests))}
        if ints:
            out["int_min"] = int(min(ints)); out["int_max"] = int(max(ints))
        if list_lens:
            out["list_len_min"] = int(min(list_lens)); out["list_len_max"] = int(max(list_lens))
        if str_lens:
            out["str_len_min"] = int(min(str_lens)); out["str_len_max"] = int(max(str_lens))
        return out
    except Exception:
        return {"tests": None}


