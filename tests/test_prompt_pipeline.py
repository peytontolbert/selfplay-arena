import os
import types
import torch

from modules import tasks, generation, sandbox, healing


class FakeTokenizer:
    def __init__(self, texts):
        self._texts = list(texts)
        self.eos_token_id = 0
        self.pad_token_id = 0

    def __call__(self, prompt: str, return_tensors: str = "pt"):
        # minimal encoding with fixed length 3
        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

    def decode(self, tokens, skip_special_tokens: bool = True):
        # return next prepared text regardless of tokens
        if self._texts:
            return self._texts.pop(0)
        return ""


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # a single parameter to provide device
        self._p = torch.nn.Parameter(torch.tensor(0.0))

    def generate(self, **kwargs):
        # produce a tensor with the right shape: (num_return_sequences, in_len + k)
        num = int(kwargs.get("num_return_sequences", 1))
        input_ids = kwargs["input_ids"]
        in_len = int(input_ids.shape[1])
        k = 3
        out = torch.zeros((num, in_len + k), dtype=torch.long)
        # prefix with dummy input ids
        out[:, :in_len] = input_ids[0]
        # suffix arbitrary ids
        out[:, in_len:] = 9
        return out


def make_spec_int_unary(name: str, ref):
    return {
        "name": name,
        "signature": "def solve(n:int)->int:",
        "tests": [
            {"inp": [0], "out": ref(0)},
            {"inp": [3], "out": ref(3)},
            {"inp": [-4], "out": ref(-4)},
        ],
    }


def test_render_prompt_contains_signature_and_fence():
    spec = make_spec_int_unary("double", lambda n: n * 2)
    prompt = tasks.render_prompt(spec)
    assert spec["signature"] in prompt
    assert "```" in prompt


def test_generation_sample_extracts_fenced_block():
    code_text = (
        "```python\n"
        "def solve(n:int)->int:\n"
        "    return n*2\n"
        "```"
    )
    tok = FakeTokenizer([code_text])
    model = FakeModel()
    outs = generation.sample(tok, model, prompt="ignored", n=1, max_new_tokens=16)
    assert len(outs) >= 1
    assert outs[0].strip().startswith("def solve(")
    assert "return n*2" in outs[0]


def test_generation_sample_accepts_raw_def_solve():
    raw = (
        "def solve(n:int)->int:\n"
        "    return n*2\n"
    )
    tok = FakeTokenizer([raw])
    model = FakeModel()
    outs = generation.sample(tok, model, prompt="ignored", n=1, max_new_tokens=16)
    assert len(outs) >= 1
    assert outs[0].strip().startswith("def solve(")


def test_sandbox_run_and_test_wraps_body_only():
    spec = make_spec_int_unary("double", lambda n: n * 2)
    ok, rep = sandbox.run_and_test("return n*2", spec)
    assert ok is True
    assert rep.get("passed") == rep.get("total")


def test_heal_code_improves_failure(monkeypatch):
    spec = make_spec_int_unary("add_one", lambda n: n + 1)
    failing = (
        "def solve(n:int)->int:\n"
        "    return n+2\n"
    )

    def fake_generate_text(tok, model, prompt: str, max_new_tokens: int):
        return (
            "def solve(n:int)->int:\n"
            "    return n+1\n"
        )

    # monkeypatch the generate_text used inside healing
    monkeypatch.setattr(healing, "generate_text", fake_generate_text)
    healed = healing.heal_code(None, None, "prompt", failing, {"first_failure": "wrong answer"}, max_new_tokens=64)
    ok, rep = sandbox.run_and_test(healed, spec)
    assert ok is True
    assert rep.get("passed") == rep.get("total")


