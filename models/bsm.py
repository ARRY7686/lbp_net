"""
bsm.py — Belief State Memory
------------------------------
Core architectural module for LBP-Net.

The BSM maintains a matrix B in R^{N_e x H}, one belief vector per entity,
updated via a GRU-style gated rule. The perspective_mask zeroes out
unobservable positions before pooling — enforcing the core ToM constraint:
an agent's belief updates only from tokens they could have perceived.

Architecture
------------
  1. Perspective-masked evidence pooling
  2. GRU-style belief update:
       r = sigmoid(W_r . [prior, evidence])
       z = sigmoid(W_z . [prior, evidence])
       n = tanh(W_n . [r*prior, evidence])
       B_i = (1-z)*prior + z*n
  3. LayerNorm on output

belief_consistency_loss() is a supervision-free regulariser:
entities that observed disjoint events should have divergent belief vectors.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class BeliefStateMemory(nn.Module):
    """
    Belief State Memory (BSM).

    Parameters
    ----------
    hidden_size  : Transformer hidden dim (3072 for Phi-3-mini)
    max_entities : Maximum tracked entities per example
    dropout      : Dropout rate on evidence projection
    """

    def __init__(
        self,
        hidden_size:  int,
        max_entities: int = 16,
        dropout:      float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_size  = hidden_size
        self.max_entities = max_entities

        self.evidence_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # GRU gates — input is [prior || evidence] of dim 2H
        self.reset_gate  = nn.Linear(hidden_size * 2, hidden_size, bias=True)
        self.update_gate = nn.Linear(hidden_size * 2, hidden_size, bias=True)
        # candidate gate takes [r*prior || evidence]
        self.new_val     = nn.Linear(hidden_size * 2, hidden_size, bias=True)

        # Learned initial belief, shared across entities; broadcast at runtime
        self.belief_init = nn.Parameter(torch.zeros(hidden_size))

        self.dropout = nn.Dropout(p=dropout)
        self.norm    = nn.LayerNorm(hidden_size)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.belief_init, mean=0.0, std=0.02)

    def forward(
        self,
        hidden_states:    torch.Tensor,                    # [B, S, H]
        perspective_mask: torch.Tensor,                    # [B, N_e, S] float/bool
        entity_positions: Optional[torch.Tensor] = None,  # [B, N_e, M] long, -1=pad
    ) -> torch.Tensor:
        """
        Compute updated belief matrix.

        Parameters
        ----------
        hidden_states    : [B, S, H]  last-layer transformer hidden states
        perspective_mask : [B, N_e, S]  1 where entity could observe that token
        entity_positions : [B, N_e, M]  token indices of entity-name mentions; optional

        Returns
        -------
        belief : [B, N_e, H]  updated, LayerNorm'd belief vectors
        """
        B, S, H = hidden_states.shape
        N_e     = perspective_mask.shape[1]
        pm      = perspective_mask.float()

        if entity_positions is not None:
            evidence = self._pool_at_mentions(hidden_states, entity_positions, pm)
        else:
            evidence = self._pool_masked(hidden_states, pm)
        # evidence: [B, N_e, H]

        evidence   = self.dropout(self.evidence_proj(evidence))
        prior      = self.belief_init.view(1, 1, H).expand(B, N_e, H)

        gate_in    = torch.cat([prior, evidence], dim=-1)            # [B, N_e, 2H]
        r          = torch.sigmoid(self.reset_gate(gate_in))
        z          = torch.sigmoid(self.update_gate(gate_in))
        n          = torch.tanh(self.new_val(torch.cat([r * prior, evidence], dim=-1)))
        belief     = (1.0 - z) * prior + z * n                      # [B, N_e, H]

        return self.norm(belief)

    # ── pooling helpers ──────────────────────────────────────────────────────

    def _pool_masked(
        self,
        hidden_states: torch.Tensor,   # [B, S, H]
        pm:            torch.Tensor,   # [B, N_e, S]
    ) -> torch.Tensor:
        masked    = hidden_states.unsqueeze(1) * pm.unsqueeze(-1)   # [B, N_e, S, H]
        obs_count = pm.sum(dim=-1, keepdim=True).clamp(min=1.0)     # [B, N_e, 1]
        return masked.sum(dim=2) / obs_count                         # [B, N_e, H]

    def _pool_at_mentions(
        self,
        hidden_states:    torch.Tensor,   # [B, S, H]
        entity_positions: torch.Tensor,   # [B, N_e, M] long
        pm:               torch.Tensor,   # [B, N_e, S]
    ) -> torch.Tensor:
        B, S, H = hidden_states.shape
        N_e, M  = entity_positions.shape[1], entity_positions.shape[2]
        device  = hidden_states.device

        pos_clamped = entity_positions.clamp(min=0)
        valid_pos   = (entity_positions >= 0).float()

        b_idx      = torch.arange(B, device=device).view(B, 1, 1).expand(B, N_e, M)
        mention_hs = hidden_states[b_idx, pos_clamped]              # [B, N_e, M, H]

        obs_at_pos = pm.gather(dim=2, index=pos_clamped)            # [B, N_e, M]
        combined   = (valid_pos * obs_at_pos).unsqueeze(-1)         # [B, N_e, M, 1]

        mention_hs = mention_hs * combined
        n_valid    = combined.sum(dim=2).clamp(min=1.0)             # [B, N_e, 1]
        return mention_hs.sum(dim=2) / n_valid                      # [B, N_e, H]


# ─────────────────────────────────────────────────────────────────────────────
# Supervision-free belief consistency regulariser
# ─────────────────────────────────────────────────────────────────────────────

def belief_consistency_loss(
    belief:           torch.Tensor,   # [B, N_e, H]
    perspective_mask: torch.Tensor,   # [B, N_e, S]
    margin:           float = 0.3,
) -> torch.Tensor:
    """
    Supervision-free regulariser derived purely from perspective mask overlap.

    - Entity pairs with IoU > 0.8  (saw same things) → pull beliefs together
    - Entity pairs with IoU < 0.2  (saw different things) → push beliefs apart

    Returns a scalar loss tensor.
    """
    B, N_e, H = belief.shape
    b_norm  = F.normalize(belief, dim=-1)
    cos_sim = torch.bmm(b_norm, b_norm.transpose(1, 2))            # [B, N_e, N_e]

    pm           = perspective_mask.float()
    intersection = torch.bmm(pm, pm.transpose(1, 2))
    union        = (
        pm.sum(-1, keepdim=True) +
        pm.sum(-1, keepdim=True).transpose(-1, -2) - intersection
    ).clamp(min=1.0)
    iou = intersection / union

    convergent = (iou > 0.8).float() * F.relu(1.0 - cos_sim)
    divergent  = (iou < 0.2).float() * F.relu(cos_sim - (1.0 - margin))

    offdiag = 1.0 - torch.eye(N_e, device=belief.device).unsqueeze(0)
    total   = ((convergent + divergent) * offdiag).sum()
    return total / offdiag.sum().clamp(min=1.0)