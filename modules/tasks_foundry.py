from __future__ import annotations

from typing import Callable, Dict, Any, List, Tuple, Optional
import random


Rand = random.Random


class TaskSpec(Dict[str, Any]):
    """Keeps same shape: {name, signature, tests}."""
    pass


class TaskTemplate:
    def __init__(
        self,
        name: str,
        signature: str,
        sampler: Callable[[Rand], Tuple[List[List[Any]], Callable[..., Any]]],
        tags: List[str],
        difficulty: int = 0,
        metamorphics: Optional[List[Callable[[List[List[Any]], Callable[..., Any], Rand | None], List[Tuple[List[Any], Any]]]]] = None,
        *,
        task_id: Optional[str] = None,
        description: Optional[str] = None,
        generator_version: str = "v1",
        prohibitions: Optional[List[str]] = None,
        requirements: Optional[List[str]] = None,
        domain_path: Optional[List[str]] = None,
    ) -> None:
        self.name = name
        self.signature = signature
        self.sampler = sampler
        self.tags = tags
        self.difficulty = int(difficulty)
        # Metamorphics now accept (inputs, ref, rng). To preserve BC, wrappers below adapt 2-arg fns.
        self.metamorphics = metamorphics or []
        # Optional metadata for dataset generation/export
        self.task_id = task_id or name
        self.description = description or name
        self.generator_version = generator_version
        self.prohibitions = prohibitions or []
        self.requirements = requirements or []
        self.domain_path = domain_path or []


_REGISTRY: List[TaskTemplate] = []


def register(template: TaskTemplate) -> None:
    _REGISTRY.append(template)


def _mk_tests(inputs: List[List[Any]], ref: Callable[..., Any]) -> List[Dict[str, Any]]:
    tests: List[Dict[str, Any]] = []
    for args in inputs:
        out = ref(*args)
        tests.append({"inp": list(args), "out": out})
    return tests


def build_tests(
    template: TaskTemplate,
    *,
    seed: Optional[int] = None,
    max_tests: int = 32,
) -> Dict[str, Any]:
    """Deterministically build a task spec with tests from a template.

    Returns: {name, signature, tests, description}
    """
    rng = random.Random(seed) if seed is not None else random.Random()
    inputs, oracle = template.sampler(rng)
    tests = _mk_tests(inputs, oracle)
    # Metamorphic expansion
    for mr in getattr(template, "metamorphics", []) or []:
        add: List[Tuple[List[Any], Any]] = []
        # Back-compat: prefer 3-arg call, fall back to 2-arg
        try:
            add = mr(inputs, oracle, rng)  # type: ignore[misc]
        except TypeError:
            try:
                add = mr(inputs, oracle)  # type: ignore[misc]
            except Exception:
                add = []
        except Exception:
            try:
                add = mr(inputs, oracle)  # type: ignore[misc]
            except Exception:
                add = []
        for (inp, out) in add:
            tests.append({"inp": list(inp), "out": out})
    # Size cap and floor
    if len(tests) < 8:
        base = list(tests)
        while len(tests) < 8 and base:
            tests.append(base[len(tests) % len(base)])
    tests = tests[: max(8, min(int(max_tests), 128))]
    return {
        "name": template.name,
        "signature": template.signature,
        "tests": tests,
        "description": getattr(template, "description", template.name),
    }


def _edge_bump_int(n: int, lo: int, hi: int) -> List[int]:
    c = [n]
    for d in (-1, +1):
        m = n + d
        if lo <= m <= hi:
            c.append(m)
    # dedup preserve order
    seen = set()
    out: List[int] = []
    for v in c:
        if v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def _fuzz_ints(inputs: List[List[Any]], lo: int = -10**6, hi: int = 10**6) -> List[List[Any]]:
    out: List[List[Any]] = []
    for args in inputs:
        new_rows: List[List[Any]] = [args]
        for i, a in enumerate(args):
            if isinstance(a, int):
                for v in _edge_bump_int(int(a), lo, hi):
                    b = list(args)
                    b[i] = v
                    new_rows.append(b)
        out.extend(new_rows)
    # de-dup and cap size
    dedup: List[List[Any]] = []
    seen: set[Tuple[Any, ...]] = set()
    for row in out:
        key = tuple(row)
        if key in seen:
            continue
        seen.add(key)
        dedup.append(list(row))
    random.shuffle(dedup)
    return dedup[: max(12, min(40, len(dedup)))]


# ---------------- Templates ---------------- #


def _sum_to_n_sampler(rng: Rand) -> Tuple[List[List[Any]], Callable[..., Any]]:
    N = rng.randint(1, 10_000)
    xs = [[rng.randint(0, N)] for _ in range(12)]

    def ref(n: int) -> int:
        return int(n) * (int(n) + 1) // 2

    return xs, ref


def _sum_to_n_mr(inputs: List[List[Any]], ref: Callable[..., Any], rng: Rand | None = None) -> List[Tuple[List[Any], Any]]:
    extra: List[Tuple[List[Any], Any]] = []
    for row in inputs[:6]:
        n = int(row[0])
        k = n // 2
        extra.append(([k], ref(k)))
        extra.append(([n - k], ref(n - k)))
        # Note: Do not add incorrect additive metamorphic like f(n) == f(k) + f(n-k).
        # For triangular numbers, the correct relation is f(n) = f(k) + sum_{i=k+1..n} i, not f(n-k).
    return extra


register(
    TaskTemplate(
        name="sum_to_n",
        signature="def solve(n:int)->int:",
        sampler=_sum_to_n_sampler,
        tags=["math", "closed_form", "io-free", "primitive"],
        difficulty=0,
        metamorphics=[_sum_to_n_mr],
        task_id="pt/arithmetic/series/sum_to_n@v1",
        description="Return the sum of integers from 1 to n (inclusive).",
        generator_version="v1",
        domain_path=["primitive_tasks", "arithmetic", "series"],
    )
)


def _is_prime_sampler(rng: Rand) -> Tuple[List[List[Any]], Callable[..., Any]]:
    xs = [[rng.randint(0, 5000)] for _ in range(10)]
    xs = _fuzz_ints(xs, lo=0, hi=5000)

    def ref(n: int) -> bool:
        n = int(n)
        if n <= 1:
            return False
        if n % 2 == 0:
            return n == 2
        d = 3
        while d * d <= n:
            if n % d == 0:
                return False
            d += 2
        return True

    return xs, ref


def _is_prime_mr(inputs: List[List[Any]], ref: Callable[..., Any], rng: Rand | None = None) -> List[Tuple[List[Any], Any]]:
    extra: List[Tuple[List[Any], Any]] = []
    for row in inputs[:6]:
        n = int(row[0])
        # neighbors
        extra.append(([max(0, n - 1)], ref(max(0, n - 1))))
        extra.append(([n + 1], ref(n + 1)))
    return extra


register(
    TaskTemplate(
        name="is_prime_adv",
        signature="def solve(n:int)->bool:",
        sampler=_is_prime_sampler,
        tags=["math", "predicate", "io-free", "adversarial", "primitive"],
        difficulty=1,
        metamorphics=[_is_prime_mr],
    )
)


def _rev_str_sampler(rng: Rand) -> Tuple[List[List[Any]], Callable[..., Any]]:
    alphabet = "abcxyz"
    xs: List[List[Any]] = [["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 50)))]]
    for _ in range(9):
        xs.append(["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 50)))])
    xs.extend([[""], ["a"], ["aa"], ["ab"], ["aba"]])

    def ref(s: str) -> str:
        return str(s)[::-1]

    return xs, ref


def _rev_str_mr(inputs: List[List[Any]], ref: Callable[..., Any], rng: Rand | None = None) -> List[Tuple[List[Any], Any]]:
    extra: List[Tuple[List[Any], Any]] = []
    for row in inputs[:8]:
        s = str(row[0])
        extra.append(([ref(s)], s))  # involution: rev(rev(s)) == s
    return extra


register(
    TaskTemplate(
        name="rev_str_involution",
        signature="def solve(s:str)->str:",
        sampler=_rev_str_sampler,
        tags=["string", "involution", "io-free", "primitive"],
        difficulty=0,
        metamorphics=[_rev_str_mr],
    )
)


def _dedup_sort_sampler(rng: Rand) -> Tuple[List[List[Any]], Callable[..., Any]]:
    xs: List[List[Any]] = []
    for _ in range(10):
        n = rng.randint(0, 40)
        arr = [rng.randint(-5, 5) for _ in range(n)]
        xs.append([arr])

    def ref(arr: List[int]) -> List[int]:
        seen = {}
        for v in arr:
            seen[v] = True
        out = sorted(seen.keys())
        return list(out)

    return xs, ref


register(
    TaskTemplate(
        name="dedup_sorted",
        signature="def solve(arr:list[int])->list[int]:",
        sampler=_dedup_sort_sampler,
        tags=["array", "set", "sort", "composed"],
        difficulty=1,
    )
)


# --- Pipeline(map(+1), filter(even), sum) --- #

def _pipeline_sampler(rng: Rand) -> Tuple[List[List[Any]], Callable[..., Any]]:
    xs: List[List[Any]] = []
    for _ in range(10):
        n = rng.randint(0, 60)
        arr = [rng.randint(-50, 50) for __ in range(n)]
        xs.append([arr])
    def ref(arr: List[int]) -> int:
        return sum(x for x in (a + 1 for a in arr) if x % 2 == 0)
    return xs, ref


register(
    TaskTemplate(
        name="pipeline_map_filter_reduce",
        signature="def solve(arr:list[int])->int:",
        sampler=_pipeline_sampler,
        tags=["array", "map", "filter", "reduce", "composed"],
        difficulty=2,
    )
)


# --- GCD (Euclid) with metamorphics --- #

def _gcd_sampler(rng: Rand) -> Tuple[List[List[Any]], Callable[..., Any]]:
    xs: List[List[Any]] = [[rng.randint(0, 10_000), rng.randint(0, 10_000)] for _ in range(12)]
    def _g(a: int, b: int) -> int:
        a = int(a); b = int(b)
        while b:
            a, b = b, a % b
        return abs(a)
    return xs, _g


def _gcd_mr(inputs: List[List[Any]], ref: Callable[..., Any], rng: Rand | None = None) -> List[Tuple[List[Any], Any]]:
    extra: List[Tuple[List[Any], Any]] = []
    for a, b in inputs[:8]:
        a = int(a); b = int(b)
        extra.append(([b, a], ref(b, a)))  # symmetry
        extra.append(([a, 0], abs(a)))     # boundary
        if a and b:
            rr = rng if rng is not None else random
            k = int(rr.randint(2, 5))
            extra.append(([a * k, b * k], ref(a * k, b * k)))  # scaling
    return extra


register(
    TaskTemplate(
        name="gcd_euclid",
        signature="def solve(a:int,b:int)->int:",
        sampler=_gcd_sampler,
        tags=["math", "recursion", "number-theory", "primitive"],
        difficulty=2,
        metamorphics=[_gcd_mr],
    )
)


# ---- Additional metamorphics for existing templates ---- #

def _dedup_sort_mr(inputs: List[List[Any]], ref: Callable[..., Any], rng: Rand | None = None) -> List[Tuple[List[Any], Any]]:
    import random as _r
    extra: List[Tuple[List[Any], Any]] = []
    for row in inputs[:6]:
        arr = list(row[0]) if row and isinstance(row[0], list) else []
        # permutation invariance
        arr2 = list(arr)
        _r.shuffle(arr2)
        extra.append(([arr2], ref(arr)))
        # idempotence: ref(ref(arr)) == ref(arr)
        out = ref(arr)
        extra.append(([out], out))
        # duplicate injection shouldn't change output
        if arr:
            arr3 = arr + arr
            extra.append(([arr3], ref(arr)))
    return extra


def _pipeline_mr(inputs: List[List[Any]], ref: Callable[..., Any], rng: Rand | None = None) -> List[Tuple[List[Any], Any]]:
    extra: List[Tuple[List[Any], Any]] = []
    for row in inputs[:6]:
        arr = list(row[0]) if row and isinstance(row[0], list) else []
        # partition/concatenation: f(a+b) == f(a)+f(b)
        k = len(arr) // 2
        a, b = arr[:k], arr[k:]
        extra.append(([a + b], ref(a) + ref(b)))
        # neutral elements: adding numbers that map to odd after +1 should not change sum
        extra.append(([arr + [1, 3, 5]], ref(arr)))
    return extra


# Attach added MR to templates (if present)
for _t in list(_REGISTRY):
    if _t.name == "dedup_sorted":
        _t.metamorphics = (_t.metamorphics or []) + [_dedup_sort_mr]
    if _t.name == "pipeline_map_filter_reduce":
        _t.metamorphics = (_t.metamorphics or []) + [_pipeline_mr]


