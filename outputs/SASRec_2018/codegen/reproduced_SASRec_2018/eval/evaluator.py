"""Evaluation following the paper's protocol (spec §Skill2).

Supports both `full_ranking` and `sampled_ranking` (N negatives) — the choice
is read from config and is the single biggest source of reproduction drift, so
it is logged explicitly into the returned dict.
"""
from __future__ import annotations

import random
from typing import Any

import torch

from utils.metrics import aggregate


@torch.no_grad()
def evaluate(model, split: dict, cfg: dict[str, Any], device: str = "cpu") -> dict:
    model.eval()
    proto = cfg.get("eval_protocol", "sampled_ranking")
    n_neg = int(cfg.get("sampled_negatives") or 100)
    filter_train = bool(cfg.get("filter_train_items", True))
    k_values = list(cfg.get("k_values", [10]))
    L = int(cfg.get("max_seq_len", 50))
    rng = random.Random(int(cfg.get("seed") or 42))

    hist = split.get("_hist", {})
    targets = {u: it for u, it in split.items() if not str(u).startswith("_")}
    n_items = model.n_items

    ranks: list[int] = []
    for user, gt in targets.items():
        h = hist.get(user, [])
        if not h:
            continue
        seq = h[-L:]
        seq = [0] * (L - len(seq)) + seq
        seq_t = torch.tensor([seq], dtype=torch.long, device=device)
        scores = model.predict(seq_t)[0]                       # [n_items+1]

        if filter_train:
            for it in h:
                scores[it] = -1e9

        if proto == "full_ranking":
            cand = list(range(1, n_items + 1))
        else:  # sampled_ranking
            blocked = set(h) | {gt}
            negs: list[int] = []
            while len(negs) < n_neg:
                c = rng.randint(1, n_items)
                if c not in blocked:
                    negs.append(c)
                    blocked.add(c)
            cand = [gt] + negs

        cand_scores = scores[torch.tensor(cand, device=device)]
        gt_idx = cand.index(gt)
        rank = int((cand_scores > cand_scores[gt_idx]).sum().item())
        ranks.append(rank)

    metrics = aggregate(ranks, k_values)
    metrics["_protocol"] = proto
    metrics["_sampled_negatives"] = n_neg if proto != "full_ranking" else None
    metrics["_n_eval_users"] = len(ranks)
    return metrics
