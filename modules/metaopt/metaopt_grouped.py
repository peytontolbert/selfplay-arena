from typing import Dict, List
import math
import torch
import torch.nn as nn

from .curvature import update_curvature_diag, sophia_update_with_curv
from .bandit import UCB1


class MixtureMetaOptGrouped:
    def __init__(self, model: nn.Module, param_groups: List[Dict], gate: nn.Module, base_lr: float = 3e-4, base_wd: float = 0.01, device: str = "cuda"):
        self.model = model
        self.groups = param_groups
        self.gate = gate.to(device)
        self.base_lr = base_lr
        self.base_wd = base_wd
        self.device = device

        # per-param states
        self.st_adam: Dict[int, Dict[str, torch.Tensor]] = {}
        self.st_lion: Dict[int, Dict[str, torch.Tensor]] = {}
        self.st_soph: Dict[int, Dict[str, torch.Tensor]] = {}
        self.curv: Dict[int, torch.Tensor] = {}

        # group stats
        self.grad_ema: List[float] = [0.0] * len(self.groups)
        self.last_loss: float | None = None
        self.step_idx: int = 0
        self.T_hint: int = 1_000_000

        # bandits per group and last chosen arm storage
        self.bandits: List[UCB1] = [UCB1(n_arms=3) for _ in self.groups]
        self._last_arm: Dict[int, int] = {}

    def _group_grad_norm(self, params: List[torch.Tensor]) -> float:
        s = 0.0
        for p in params:
            if p.grad is None:
                continue
            s += p.grad.detach().float().pow(2).sum().item()
        return float(math.sqrt(s + 1e-12))

    def _features(self, loss: float, gnorm: float, gi: int) -> torch.Tensor:
        self.grad_ema[gi] = 0.95 * self.grad_ema[gi] + 0.05 * gnorm
        dloss = 0.0 if self.last_loss is None else (loss - self.last_loss)
        cos_proxy = (gnorm / (self.grad_ema[gi] + 1e-8))
        t_feat = float(self.step_idx / max(1, self.T_hint))
        self.last_loss = loss
        return torch.tensor([
            [
                float(math.log(gnorm + 1e-8)),
                float(math.log(self.grad_ema[gi] + 1e-8)),
                float(loss),
                float(dloss),
                float(cos_proxy),
                t_feat,
            ]
        ], device=self.device)

    @torch.no_grad()
    def _apply_blended_updates(self, params: List[torch.Tensor], mix: torch.Tensor, lr: float, wd: float) -> None:
        w_adam, w_lion, w_soph = mix.tolist()
        for p in params:
            if p.grad is None:
                continue
            pid = id(p)
            g = p.grad
            p0 = p.detach().clone()

            # AdamW proposal
            stA = self.st_adam.setdefault(pid, {})
            m = stA.setdefault("m", torch.zeros_like(p))
            v = stA.setdefault("v", torch.zeros_like(p))
            t = stA.setdefault("t", 0) + 1
            stA["t"] = t
            m.mul_(0.9).add_(g, alpha=0.1)
            v.mul_(0.999).addcmul_(g, g, value=0.001)
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p_adam = p0.clone()
            if wd != 0.0:
                p_adam.add_(p_adam, alpha=-lr * wd)
            p_adam.addcdiv_(m_hat, v_hat.sqrt().add_(1e-8), value=-lr)

            # Lion proposal
            stL = self.st_lion.setdefault(pid, {})
            mL = stL.setdefault("m", torch.zeros_like(p))
            u = 0.9 * mL + 0.1 * g
            p_lion = p0.clone()
            if wd != 0.0:
                p_lion.add_(p_lion, alpha=-lr * wd)
            p_lion.add_(u.sign(), alpha=-lr)
            mL.mul_(0.99).add_(g, alpha=0.01)

            # Sophia proposal using diagonal curvature
            stS = self.st_soph.setdefault(pid, {})
            h = self.curv.get(pid, torch.ones_like(p))
            p_soph = p0.clone()
            sophia_update_with_curv(p_soph, g, stS, lr=lr, wd=wd, curv_diag=h)

            # Blend
            p.copy_(w_adam * p_adam + w_lion * p_lion + w_soph * p_soph)

    def step(self, loss: float) -> None:
        self.step_idx += 1
        # Update curvature diag (Fisher by default)
        update_curvature_diag(self.model, self.curv, beta=0.99, mode="fisher")

        for gi, grp in enumerate(self.groups):
            params = grp["params"]
            gnorm = self._group_grad_norm(params)
            feats = self._features(loss, gnorm, gi)
            group_idx = torch.tensor([gi], device=self.device)

            mix_logits, lrs, wds = self.gate(feats, group_idx)
            arm = self.bandits[gi].select()
            self._last_arm[gi] = arm
            boost = torch.zeros_like(mix_logits)
            boost[0, arm] += 0.75  # gentle prior toward bandit choice
            mix = (mix_logits + boost).softmax(-1).squeeze(0)

            lr = float(self.base_lr * lrs.item())
            wd = float(self.base_wd * wds.item())
            self._apply_blended_updates(params, mix, lr, wd)

    def record_bandit_reward(self, gi: int, reward: float) -> None:
        arm = self._last_arm.get(gi)
        if arm is not None:
            self.bandits[gi].update(arm, reward)


