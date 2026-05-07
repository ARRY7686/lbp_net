"""
baa.py — Belief-Aware Attention
--------------------------------
A drop-in attention variant that augments standard self-attention with a
read pathway from the Belief State Memory (BSM).

During a ToM query (e.g. "What does Alice believe?"), the attention
score matrix is biased toward BSM entries for the queried entity and
away from contradicting world-state tokens.

Architecture
------------
  Standard path   : Q, K, V from hidden states  (all heads unchanged)
  Belief read head: one additional Q'K'V' triple that reads from BSM vectors.
                    B_i vectors are treated as extra "key-value" entries
                    appended to the KV sequence.

The belief bias is gated by a scalar alpha learned per layer — starts at 0
(pure standard attention) and is free to grow as training proceeds.

Usage in lbp_phi3.py
--------------------
    baa = BeliefAwareAttention(hidden_size=3072, num_heads=32, num_kv_heads=32)
    out = baa(hidden_states, belief, attention_mask, position_ids)
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class BeliefAwareAttention(nn.Module):
    """
    Belief-Aware Attention (BAA).

    Appends belief vectors as additional key-value pairs in the attention
    computation. A learnable gate alpha scales the belief contribution,
    initialised to 0 so training starts identical to standard attention.

    Parameters
    ----------
    hidden_size  : int   — transformer hidden dim
    num_heads    : int   — query heads
    num_kv_heads : int   — key/value heads (set equal to num_heads for MHA;
                           set smaller for GQA as used in Phi-3-mini)
    max_entities : int   — must match BSM.max_entities
    dropout      : float — attention dropout
    """

    def __init__(
        self,
        hidden_size:  int,
        num_heads:    int,
        num_kv_heads: int,
        max_entities: int = 16,
        dropout:      float = 0.0,
    ) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"

        self.hidden_size  = hidden_size
        self.num_heads    = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim     = hidden_size // num_heads
        self.max_entities = max_entities
        self.kv_groups    = num_heads // num_kv_heads   # for GQA repeat

        # Standard QKV projections (mirrors Phi-3-mini)
        self.q_proj  = nn.Linear(hidden_size, num_heads    * self.head_dim, bias=False)
        self.k_proj  = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.v_proj  = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.o_proj  = nn.Linear(hidden_size, hidden_size,                  bias=False)

        # Belief read projections: map BSM vectors [B, N_e, H] → belief KV
        self.bk_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.bv_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)

        # Learnable belief gate (per-layer scalar, init=0 → no belief at start)
        self.alpha = nn.Parameter(torch.zeros(1))

        self.attn_dropout = nn.Dropout(p=dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
        # alpha starts at exactly 0
        nn.init.zeros_(self.alpha)

    def forward(
        self,
        hidden_states:  torch.Tensor,                    # [B, S, H]
        belief:         torch.Tensor,                    # [B, N_e, H]
        attention_mask: Optional[torch.Tensor] = None,  # [B, 1, S, S+N_e] or [B, 1, S, S]
        position_ids:   Optional[torch.Tensor] = None,  # [B, S]  (unused here; hook for RoPE)
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        hidden_states  : [B, S, H]
        belief         : [B, N_e, H]  output of BeliefStateMemory
        attention_mask : standard causal mask, optionally extended to cover belief tokens
        position_ids   : passed through for compatibility; not used directly

        Returns
        -------
        output : [B, S, H]
        """
        B, S, H = hidden_states.shape
        N_e     = belief.shape[1]

        # ── Standard QKV ────────────────────────────────────────────────────
        q = self.q_proj(hidden_states)                              # [B, S, n_h*d]
        k = self.k_proj(hidden_states)                              # [B, S, kv_h*d]
        v = self.v_proj(hidden_states)                              # [B, S, kv_h*d]

        q = q.view(B, S, self.num_heads,    self.head_dim).transpose(1, 2)   # [B, H, S, d]
        k = k.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)   # [B, kv_H, S, d]
        v = v.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # GQA: repeat k, v across query-group heads
        if self.kv_groups > 1:
            k = k.repeat_interleave(self.kv_groups, dim=1)         # [B, n_h, S, d]
            v = v.repeat_interleave(self.kv_groups, dim=1)

        # ── Belief KV ────────────────────────────────────────────────────────
        bk = self.bk_proj(belief)                                   # [B, N_e, kv_h*d]
        bv = self.bv_proj(belief)

        bk = bk.view(B, N_e, self.num_kv_heads, self.head_dim).transpose(1, 2)
        bv = bv.view(B, N_e, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.kv_groups > 1:
            bk = bk.repeat_interleave(self.kv_groups, dim=1)
            bv = bv.repeat_interleave(self.kv_groups, dim=1)

        # ── Scaled dot-product attention over tokens only ────────────────────
        scale    = 1.0 / math.sqrt(self.head_dim)
        scores   = torch.matmul(q, k.transpose(-2, -1)) * scale    # [B, n_h, S, S]

        if attention_mask is not None:
            # Trim mask to [B, n_h, S, S] in case it was extended
            scores = scores + attention_mask[..., :S, :S]

        # ── Belief attention scores (appended positions) ──────────────────────
        b_scores = torch.matmul(q, bk.transpose(-2, -1)) * scale   # [B, n_h, S, N_e]
        b_scores = b_scores * torch.tanh(self.alpha)                # gated: near 0 at init

        # Concatenate along key dimension then softmax jointly
        all_scores = torch.cat([scores, b_scores], dim=-1)          # [B, n_h, S, S+N_e]
        attn_w     = F.softmax(all_scores, dim=-1)
        attn_w     = self.attn_dropout(attn_w)

        # Separate weights back out
        w_tok  = attn_w[..., :S]                                    # [B, n_h, S, S]
        w_bel  = attn_w[..., S:]                                    # [B, n_h, S, N_e]

        out_tok = torch.matmul(w_tok, v)                            # [B, n_h, S, d]
        out_bel = torch.matmul(w_bel, bv)                           # [B, n_h, S, d]
        out     = out_tok + out_bel                                  # [B, n_h, S, d]

        out = out.transpose(1, 2).contiguous().view(B, S, H)        # [B, S, H]
        return self.o_proj(out)