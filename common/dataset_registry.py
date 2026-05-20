"""Standard recommendation dataset registry + preprocessing (spec §3d).

Built-in dataset metadata for MovieLens / Amazon / Yelp / Gowalla / Last.fm /
Steam / Book-Crossing. Provides:
  * download(name)            -> raw file path (best-effort; no blacklisted repos)
  * load_interactions(...)    -> list[(user, item, ts)]
  * k_core_filter(...)        -> recursively drop users/items with < k interactions
  * leave_one_out_split(...)  -> per-user train/val/test (last / second-last item)
  * synthetic(...)            -> deterministic synthetic data for sanity checks/offline

This module is also copied (trimmed) into generated projects so they are
self-contained, but the canonical implementation lives here.
"""
from __future__ import annotations

import random
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Iterable

REGISTRY: dict[str, dict] = {
    "ML-100K": {"url": "https://files.grouplens.org/datasets/movielens/ml-100k.zip",
                "inner": "ml-100k/u.data", "sep": "\t",
                "cols": ("user", "item", "rating", "ts")},
    "ML-1M": {"url": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
              "inner": "ml-1m/ratings.dat", "sep": "::",
              "cols": ("user", "item", "rating", "ts")},
    "ML-10M": {"url": "https://files.grouplens.org/datasets/movielens/ml-10m.zip",
               "inner": "ml-10M100K/ratings.dat", "sep": "::",
               "cols": ("user", "item", "rating", "ts")},
    "ML-20M": {"url": "https://files.grouplens.org/datasets/movielens/ml-20m.zip",
               "inner": "ml-20m/ratings.csv", "sep": ",",
               "cols": ("user", "item", "rating", "ts")},
    "ML-25M": {"url": "https://files.grouplens.org/datasets/movielens/ml-25m.zip",
               "inner": "ml-25m/ratings.csv", "sep": ",",
               "cols": ("user", "item", "rating", "ts")},
    "Amazon-Beauty": {"family": "amazon-2014", "category": "Beauty"},
    "Amazon-Beauty-2018": {"family": "amazon-2018", "category": "All_Beauty"},
    "Yelp": {"family": "yelp", "note": "academic dataset, manual download"},
    "Gowalla": {"url": "https://snap.stanford.edu/data/loc-gowalla_totalCheckins.txt.gz"},
    "Foursquare": {"family": "foursquare"},
    "LastFM": {"family": "lastfm"},
    "Steam": {"family": "steam"},
    "Book-Crossing": {"url": "http://www2.informatik.uni-freiburg.de/~cziegler/BX/"
                             "BX-CSV-Dump.zip"},
}


def is_supported(name: str) -> bool:
    return name in REGISTRY


def cache_root() -> Path:
    p = Path(__file__).resolve().parent.parent / "dataset" / "_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def download(name: str, timeout: int = 60) -> Path | None:
    """Best-effort download of a registered dataset. Returns None on failure
    (callers should fall back to `synthetic`)."""
    meta = REGISTRY.get(name)
    if not meta or "url" not in meta:
        return None
    dest = cache_root() / Path(meta["url"]).name
    if dest.exists():
        return dest
    try:
        urllib.request.urlretrieve(meta["url"], dest)  # noqa: S310
        return dest
    except Exception:
        return None


def load_interactions(path: str | Path, sep: str = "\t") -> list[tuple]:
    """Parse a `user<sep>item<sep>rating<sep>ts` interaction file."""
    rows: list[tuple] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.strip().split(sep)
            if len(parts) < 2:
                continue
            u, i = parts[0], parts[1]
            ts = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else len(rows)
            rows.append((u, i, ts))
    return rows


def k_core_filter(interactions: Iterable[tuple], k: int = 5) -> list[tuple]:
    """Recursively drop users/items with fewer than k interactions (spec §3d.2)."""
    inter = list(interactions)
    while True:
        u_cnt = Counter(u for u, _, _ in inter)
        i_cnt = Counter(i for _, i, _ in inter)
        filtered = [
            (u, i, t) for (u, i, t) in inter if u_cnt[u] >= k and i_cnt[i] >= k
        ]
        if len(filtered) == len(inter):
            return filtered
        inter = filtered
        if not inter:
            return inter


def leave_one_out_split(interactions: Iterable[tuple]) -> dict:
    """Per-user temporal leave-one-out: last item -> test, 2nd-last -> val."""
    by_user: dict[str, list[tuple]] = {}
    for u, i, t in interactions:
        by_user.setdefault(u, []).append((i, t))
    train, val, test = {}, {}, {}
    for u, seq in by_user.items():
        seq.sort(key=lambda x: x[1])
        items = [i for i, _ in seq]
        if len(items) < 3:
            train[u] = items
            continue
        train[u], val[u], test[u] = items[:-2], items[-2], items[-1]
    return {"train": train, "val": val, "test": test}


def dataset_stats(interactions: list[tuple]) -> dict:
    users = {u for u, _, _ in interactions}
    items = {i for _, i, _ in interactions}
    n = len(interactions)
    density = n / (len(users) * len(items)) if users and items else 0.0
    return {
        "users": len(users),
        "items": len(items),
        "interactions": n,
        "density": f"{density * 100:.2f}%",
    }


def compare_stats(reported: dict, computed: dict, tol: float = 0.10) -> dict:
    """spec §3d.6 — warn if computed stats deviate > tol from paper-reported."""
    warnings = []
    for key in ("users", "items", "interactions"):
        r = reported.get(key)
        c = computed.get(key)
        if isinstance(r, (int, float)) and r and isinstance(c, (int, float)):
            dev = abs(c - r) / r
            if dev > tol:
                warnings.append(
                    f"{key}: reported={r} computed={c} dev={dev:.1%} (>{tol:.0%})"
                )
    return {"match": not warnings, "warnings": warnings}


def synthetic(
    n_users: int = 300,
    n_items: int = 200,
    avg_len: int = 12,
    seed: int = 42,
) -> list[tuple]:
    """Deterministic synthetic interactions for offline runs / sanity checks."""
    rng = random.Random(seed)
    out: list[tuple] = []
    ts = 0
    for u in range(1, n_users + 1):
        length = max(5, int(rng.gauss(avg_len, 3)))
        for _ in range(length):
            out.append((str(u), str(rng.randint(1, n_items)), ts))
            ts += 1
    return out
