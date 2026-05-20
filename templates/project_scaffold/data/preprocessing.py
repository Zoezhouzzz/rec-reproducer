"""Data download + preprocessing (spec §3d).

Pipeline: load raw -> k-core filter -> leave-one-out split -> sequences ->
stats vs paper-reported. Falls back to deterministic synthetic data when the
dataset cannot be downloaded so the project always runs (offline / CI).

This is a trimmed, self-contained copy of common/dataset_registry.py logic so
generated projects have no dependency on the reproducer framework itself.
"""
from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any


def _synthetic(n_users: int = 300, n_items: int = 200, seed: int = 42) -> list[tuple]:
    rng = random.Random(seed)
    rows, ts = [], 0
    for u in range(1, n_users + 1):
        for _ in range(max(5, int(rng.gauss(12, 3)))):
            rows.append((str(u), str(rng.randint(1, n_items)), ts))
            ts += 1
    return rows


def _k_core(inter: list[tuple], k: int) -> list[tuple]:
    while True:
        uc = Counter(u for u, _, _ in inter)
        ic = Counter(i for _, i, _ in inter)
        f = [(u, i, t) for u, i, t in inter if uc[u] >= k and ic[i] >= k]
        if len(f) == len(inter) or not f:
            return f
        inter = f


def build_splits(cfg: dict[str, Any]) -> dict:
    """Return id-mapped per-user sequences + stats.

    Output keys: n_items, train (list[list[int]]), val/test (dict user->item),
    stats, stats_match.
    """
    k = int(cfg.get("k_core", 5))
    raw_path = cfg.get("raw_data_path")
    if raw_path and Path(raw_path).exists():
        inter = []
        sep = cfg.get("sep", "\t")
        with open(raw_path, encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                p = ln.strip().split(sep)
                if len(p) >= 2:
                    ts = int(p[3]) if len(p) > 3 and p[3].isdigit() else len(inter)
                    inter.append((p[0], p[1], ts))
    else:
        inter = _synthetic()

    inter = _k_core(inter, k)

    # contiguous id remap (0 = padding)
    item_ids: dict[str, int] = {}
    for _, i, _ in inter:
        if i not in item_ids:
            item_ids[i] = len(item_ids) + 1
    n_items = len(item_ids)

    by_user: dict[str, list[tuple]] = {}
    for u, i, t in inter:
        by_user.setdefault(u, []).append((item_ids[i], t))

    train, val, test = [], {}, {}
    for u, seq in by_user.items():
        seq.sort(key=lambda x: x[1])
        items = [i for i, _ in seq]
        if len(items) < 3:
            train.append(items)
            continue
        train.append(items[:-2])
        val[u], test[u] = items[-2], items[-1]
        # store the history needed to score val/test
        val.setdefault("_hist", {})[u] = items[:-2]
        test.setdefault("_hist", {})[u] = items[:-1]

    users = set(by_user)
    stats = {
        "users": len(users),
        "items": n_items,
        "interactions": len(inter),
    }
    reported = cfg.get("reported_stats") or {}
    warnings = []
    for key in ("users", "items", "interactions"):
        r = reported.get(key)
        if isinstance(r, (int, float)) and r:
            dev = abs(stats[key] - r) / r
            if dev > 0.10:
                warnings.append(f"{key}: reported={r} computed={stats[key]} "
                                f"dev={dev:.0%} (>10%)")

    return {
        "n_items": n_items,
        "train": train,
        "val": val,
        "test": test,
        "stats": stats,
        "stats_match": {"match": not warnings, "warnings": warnings},
    }
