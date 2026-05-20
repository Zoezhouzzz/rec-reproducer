"""Ranking metrics: HR@K and NDCG@K (spec §Skill2)."""
from __future__ import annotations

import math


def hr_at_k(rank: int, k: int) -> float:
    """Hit Ratio: 1 if the ground-truth item is within the top-K."""
    return 1.0 if 0 <= rank < k else 0.0


def ndcg_at_k(rank: int, k: int) -> float:
    """NDCG with a single relevant item at position `rank` (0-indexed)."""
    return 1.0 / math.log2(rank + 2) if 0 <= rank < k else 0.0


def aggregate(ranks: list[int], k_values: list[int]) -> dict[str, float]:
    """ranks: 0-indexed rank of the ground-truth item per user."""
    out: dict[str, float] = {}
    n = max(len(ranks), 1)
    for k in k_values:
        out[f"HR@{k}"] = sum(hr_at_k(r, k) for r in ranks) / n
        out[f"NDCG@{k}"] = sum(ndcg_at_k(r, k) for r in ranks) / n
    return out
