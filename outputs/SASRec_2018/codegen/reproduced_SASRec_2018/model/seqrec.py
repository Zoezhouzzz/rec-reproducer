"""Self-attentive sequential recommendation model (paper §Method).

Generated from paper_info.json by Skill 3c. Architecture:
  item embedding + learned positional embedding
  -> N stacked Transformer blocks with a causal (left-to-right) attention mask
  -> next-item score = dot product between the final hidden state and every
     item embedding (paper §3.3, prediction = dot_product).

Confidence annotations (spec §3c):
  explicit/table  -> hard-coded default
  inferred_*      -> used + `# INFERRED`
  missing         -> domain default + `# TODO: MISSING`
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class PointWiseFFN(nn.Module):
    """Position-wise feed-forward block (paper §3.2, Eq. for FFN)."""

    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=1)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=1)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, H]
        y = x.transpose(-1, -2)                       # [B, H, L]
        y = self.drop(self.act(self.conv1(y)))        # [B, H, L]
        y = self.drop(self.conv2(y))                  # [B, H, L]
        return y.transpose(-1, -2) + x                # [B, L, H] (residual)


class SeqRecModel(nn.Module):
    """Self-attentive sequential recommender.

    Args:
        n_items: number of items (id 0 reserved as padding).
        embed_dim: embedding / hidden size.
        num_layers: number of stacked self-attention blocks.
        num_heads: attention heads.
        dropout: dropout rate.
        max_seq_len: maximum input sequence length.
    """

    def __init__(
        self,
        n_items: int,
        embed_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 1,            # INFERRED (single-head reported in text)
        dropout: float = 0.2,
        max_seq_len: int = 50,
    ) -> None:
        super().__init__()
        self.n_items = n_items
        self.max_seq_len = max_seq_len
        self.item_emb = nn.Embedding(n_items + 1, embed_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_seq_len, embed_dim)
        self.emb_drop = nn.Dropout(dropout)

        self.attn_layers = nn.ModuleList(
            nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout,
                                  batch_first=True)
            for _ in range(num_layers)
        )
        self.attn_norms = nn.ModuleList(nn.LayerNorm(embed_dim)
                                        for _ in range(num_layers))
        self.ffn_layers = nn.ModuleList(PointWiseFFN(embed_dim, dropout)
                                        for _ in range(num_layers))
        self.ffn_norms = nn.ModuleList(nn.LayerNorm(embed_dim)
                                       for _ in range(num_layers))
        self.last_norm = nn.LayerNorm(embed_dim)

    def encode(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: [B, L] item ids -> [B, L, H] contextualised states."""
        bsz, length = seq.shape
        assert length <= self.max_seq_len, f"seq len {length} > {self.max_seq_len}"
        positions = torch.arange(length, device=seq.device).unsqueeze(0)  # [1, L]
        x = self.item_emb(seq) + self.pos_emb(positions)                  # [B, L, H]
        x = self.emb_drop(x)

        pad_mask = seq == 0                                              # [B, L]
        causal = torch.triu(
            torch.ones(length, length, device=seq.device, dtype=torch.bool),
            diagonal=1,
        )                                                                # [L, L]

        for attn, an, ffn, fn in zip(
            self.attn_layers, self.attn_norms, self.ffn_layers, self.ffn_norms
        ):
            q = an(x)                                                    # [B, L, H]
            a, _ = attn(q, x, x, attn_mask=causal,
                        key_padding_mask=pad_mask, need_weights=False)    # [B, L, H]
            x = x + a
            x = fn(ffn(x))                                               # [B, L, H]
        return self.last_norm(x)                                         # [B, L, H]

    def forward(
        self, seq: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Training forward (next-item BCE).

        seq/pos/neg: [B, L]. Returns (pos_logits, neg_logits) each [B, L].
        """
        h = self.encode(seq)                                             # [B, L, H]
        pos_e = self.item_emb(pos)                                       # [B, L, H]
        neg_e = self.item_emb(neg)                                       # [B, L, H]
        pos_logits = (h * pos_e).sum(-1)                                 # [B, L]
        neg_logits = (h * neg_e).sum(-1)                                 # [B, L]
        return pos_logits, neg_logits

    @torch.no_grad()
    def predict(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: [B, L] -> [B, n_items+1] scores over the full item set."""
        h = self.encode(seq)[:, -1, :]                                   # [B, H]
        scores = h @ self.item_emb.weight.t()                            # [B, n_items+1]
        return scores


def build_model(cfg: dict[str, Any], n_items: int) -> SeqRecModel:
    """Stable factory consumed by run.py / trainer / sanity check."""
    return SeqRecModel(
        n_items=n_items,
        embed_dim=int(cfg.get("embed_dim", 64)),
        num_layers=int(cfg.get("num_layers", 2)),
        num_heads=int(cfg.get("num_heads", 1)),       # INFERRED
        dropout=float(cfg.get("dropout", 0.2)),
        max_seq_len=int(cfg.get("max_seq_len", 50)),
    )
