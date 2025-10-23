from .common_imports import *


def props_rev_str(f) -> bool:
    try:
        import string as _s
        import random as _r
        for _ in range(64):
            s = "".join(_r.choice(_s.printable[:90]) for __ in range(_r.randint(0, 64)))
            r = f(s)
            if (r[::-1] != s) or (len(r) != len(s)):
                return False
            if f(r) != s:
                return False
        return True
    except Exception:
        return False


def tests_sum_to_n(f) -> bool:
    try:
        for n in [0, 1, 2, 5, 100, 10000]:
            if f(n) != n * (n + 1) // 2:
                return False
        return True
    except Exception:
        return False


def tests_rev_str_involution(f) -> bool:
    return props_rev_str(f)


def tests_is_prime_adv(f) -> bool:
    try:
        from math import isqrt as _isqrt
    except Exception:
        def _isqrt(x: int) -> int:
            return int((x) ** 0.5)
    try:
        small = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29}
        for n in range(0, 40):
            want = n in small or (n > 1 and all(n % d for d in range(2, _isqrt(n) + 1)))
            if f(n) != want:
                return False
        return True
    except Exception:
        return False


def tests_pipeline_map_filter_reduce(f) -> bool:
    try:
        import random as _r
        for _ in range(64):
            arr = [_r.randint(-8, 8) for __ in range(32)]
            want = sum(x * x for x in arr if x % 2 == 0)
            got = f(arr)
            if got != want:
                return False
        return True
    except Exception:
        return False


TASK_TESTS: Dict[str, Any] = {
    "sum_to_n": tests_sum_to_n,
    "rev_str_involution": tests_rev_str_involution,
    "is_prime_adv": tests_is_prime_adv,
    "pipeline_map_filter_reduce": tests_pipeline_map_filter_reduce,
}


