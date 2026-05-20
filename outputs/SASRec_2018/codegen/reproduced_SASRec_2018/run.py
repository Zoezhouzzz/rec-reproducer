"""Entrypoint for a reproduced project (spec §3b).

    python run.py --config config/default.yaml --log_dir logs/ [--smoke]

--smoke runs a tiny 1-epoch pass on a subset (used by Skill 3e sanity check).
Writes run_result.json (final test metrics) into log_dir for Skill 4/5.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import yaml  # type: ignore
except Exception:
    yaml = None

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import SeqDataset, build_splits          # noqa: E402
from eval.evaluator import evaluate                 # noqa: E402
from model import build_model                       # noqa: E402
from trainer import Trainer                         # noqa: E402


def _load_cfg(path: str) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    if yaml is not None:
        return yaml.safe_load(text)
    # minimal fallback parser (flat keys + simple list)
    cfg, cur_list = {}, None
    for ln in text.splitlines():
        s = ln.split("#")[0].rstrip()
        if not s.strip():
            continue
        if s.lstrip().startswith("- ") and cur_list is not None:
            cfg[cur_list].append(_coerce(s.strip()[2:]))
            continue
        if ":" in s:
            k, _, v = s.partition(":")
            k, v = k.strip(), v.strip()
            if v == "":
                cfg[k], cur_list = [], k
            else:
                cfg[k], cur_list = _coerce(v), None
    return cfg


def _coerce(v: str):
    v = v.strip().strip('"').strip("'")
    if v in ("null", "None", "~"):
        return None
    if v in ("true", "false"):
        return v == "true"
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--log_dir", default="logs")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = _load_cfg(args.config)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(cfg.get("seed") or 42))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    splits = build_splits(cfg)
    n_items = splits["n_items"]
    train_seqs = splits["train"]
    if args.smoke:
        train_seqs = train_seqs[:100]
        cfg["epochs"] = 1
        cfg["batch_size"] = min(int(cfg.get("batch_size", 128)), 16)

    train_ds = SeqDataset(train_seqs, n_items,
                          int(cfg.get("max_seq_len", 50)),
                          int(cfg.get("seed") or 42))
    model = build_model(cfg, n_items)
    trainer = Trainer(model, train_ds, splits["val"], cfg, str(log_dir), device)
    fit_info = trainer.fit()

    # final test metrics with the best checkpoint
    best = log_dir / "best_model.pt"
    if best.exists():
        model.load_state_dict(torch.load(best, map_location=device))
    test_metrics = evaluate(model, splits["test"], cfg, device)
    final = {k: round(v, 6) for k, v in test_metrics.items()
             if not k.startswith("_")}

    result = {
        "status": "completed",
        "dataset": cfg.get("dataset"),
        "n_items": n_items,
        "stats_match": splits["stats_match"],
        "final_metrics": {cfg.get("dataset", "dataset"): final},
        **fit_info,
    }
    (log_dir / "run_result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
