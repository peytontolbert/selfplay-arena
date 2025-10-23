import torch
import torch.nn as nn


class GateNetGrouped(nn.Module):
    def __init__(self, n_groups: int, hidden: int = 128):
        super().__init__()
        self.group_embed = nn.Embedding(n_groups, 16)
        self.mlp = nn.Sequential(
            nn.Linear(6 + 16, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
        )
        self.mix_head = nn.Linear(hidden, 3)  # AdamW, Lion, Sophia
        self.lrs_head = nn.Linear(hidden, 1)
        self.wds_head = nn.Linear(hidden, 1)

    def forward(self, feats: torch.Tensor, group_idx: torch.Tensor):
        # feats: [B, 6], group_idx: [B]
        ge = self.group_embed(group_idx)  # [B, 16]
        z = torch.cat([feats, ge], dim=-1)
        h = self.mlp(z)
        mix_logits = self.mix_head(h)
        lr_scale = torch.sigmoid(self.lrs_head(h)) * 2.0
        wd_scale = torch.sigmoid(self.wds_head(h)) * 2.0
        return mix_logits, lr_scale.squeeze(-1), wd_scale.squeeze(-1)


