"""Attention-based MIL model (Ilse et al., 2018).

The default settings are exactly the model ported from WSI-Research-Platform
(``wsi_research/ml/attention_mil.py``): same layers, sizes and parameter names, so its checkpoints load here
with ``strict=True``. Every size can be changed from the config (``model:`` section).

Data flow for one patient (one "bag" of N patches), default sizes:

    x            [N, L]    patch features from the frozen extractor (L = 768 for Phikon)
    hidden       [N, 512]  Linear(L->512) + ReLU + Dropout(0.25)        -> "feature_extractor"
    scores       [1, N]    Linear(512->384) + Tanh + Linear(384->1),
                           softmax over the N patches                    -> "attention"
                           (gated: Tanh branch * Sigmoid branch, then Linear(384->1))
    pooled       [1, 512]  attention-weighted sum of the patch vectors
    logit        [1, 1]    Linear(512->1)                                -> "classifier"
    probability            sigmoid(logit)  (applied outside the model)
"""

from __future__ import annotations

import torch
from torch import nn


class AttentionMIL(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 512, attention_dim: int = 384,
                 dropout: float = 0.25, attention_dropout: float = 0.0, gated: bool = False) -> None:
        super().__init__()
        self.L = input_dim       # size of one patch feature vector
        self.D = attention_dim   # hidden size of the attention network
        self.K = 1               # number of attention heads
        self.gated = gated
        self.feature_extractor = nn.Sequential(
            nn.Linear(self.L, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        drop = [nn.Dropout(attention_dropout)] if attention_dropout > 0 else []
        if gated:
            # Gated attention (Ilse 2018, eq. 9): a Tanh branch and a Sigmoid "gate", multiplied.
            self.attention_V = nn.Sequential(nn.Linear(hidden_dim, self.D), nn.Tanh(), *drop)
            self.attention_U = nn.Sequential(nn.Linear(hidden_dim, self.D), nn.Sigmoid(), *drop)
            self.attention_w = nn.Linear(self.D, self.K)
        else:
            self.attention = nn.Sequential(
                nn.Linear(hidden_dim, self.D),
                nn.Tanh(),
                *drop,
                nn.Linear(self.D, self.K),
            )
        self.classifier = nn.Linear(hidden_dim * self.K, 1)

    def attention_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.gated:
            return self.attention_w(self.attention_V(hidden) * self.attention_U(hidden))
        return self.attention(hidden)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logits [1, 1], attention weights [1, N])`` for one bag ``[N, L]`` or ``[1, N, L]``."""
        if x.ndim == 3:
            if x.shape[0] != 1:
                raise ValueError("one bag per call: expected [1, patches, features]")
            x = x.squeeze(0)
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != self.L:
            raise ValueError(f"expected [patches, {self.L}], got {tuple(x.shape)}")
        hidden = self.feature_extractor(x)                                       # [N, hidden]
        scores = self.attention_logits(hidden).transpose(1, 0).softmax(dim=1)    # [1, N], sums to 1
        pooled = torch.mm(scores, hidden)                                        # [1, hidden]
        logits = self.classifier(pooled)                                         # [1, 1]
        return logits, scores


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
