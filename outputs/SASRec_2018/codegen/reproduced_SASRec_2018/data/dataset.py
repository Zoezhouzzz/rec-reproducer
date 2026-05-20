"""Sliding-window next-item Dataset (paper §3.1 sequence construction)."""
from __future__ import annotations

import random

import torch
from torch.utils.data import Dataset


class SeqDataset(Dataset):
    """Each sample = (seq, pos, neg), all left-padded to `max_seq_len`.

    pos[t] is the item that should follow seq[t]; neg[t] a uniform negative.
    """

    def __init__(self, sequences: list[list[int]], n_items: int,
                 max_seq_len: int = 50, seed: int = 42) -> None:
        self.seqs = [s for s in sequences if len(s) >= 2]
        self.n_items = n_items
        self.L = max_seq_len
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.seqs)

    def _neg(self, blocked: set[int]) -> int:
        while True:
            c = self._rng.randint(1, self.n_items)
            if c not in blocked:
                return c

    def __getitem__(self, idx: int):
        items = self.seqs[idx][-(self.L + 1):]
        inp, tgt = items[:-1], items[1:]
        inp = inp[-self.L:]
        tgt = tgt[-self.L:]
        pad = self.L - len(inp)
        seen = set(items)
        seq = [0] * pad + inp                               # [L]
        pos = [0] * pad + tgt                               # [L]
        neg = [0] * pad + [self._neg(seen) for _ in tgt]    # [L]
        return (
            torch.tensor(seq, dtype=torch.long),
            torch.tensor(pos, dtype=torch.long),
            torch.tensor(neg, dtype=torch.long),
        )
