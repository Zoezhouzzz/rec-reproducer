"""Training loop with early stopping + checkpointing + JSON logging (spec §Skill4).

Writes, into log_dir/, the files the orchestrator polls:
  training_curve.json, status.json, gpu_usage.json, plus checkpoints/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from eval.evaluator import evaluate


class Trainer:
    def __init__(self, model, train_ds, val_split, cfg: dict[str, Any],
                 log_dir: str, device: str = "cpu") -> None:
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.val_split = val_split
        self.log_dir = Path(log_dir)
        (self.log_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        self.loader = DataLoader(
            train_ds, batch_size=int(cfg.get("batch_size", 128)),
            shuffle=True, drop_last=False,
        )
        self.opt = torch.optim.Adam(
            model.parameters(),
            lr=float(cfg.get("lr", 1e-3)),
            weight_decay=float(cfg.get("weight_decay", 0.0)),  # TODO: MISSING
        )
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.max_grad_norm = cfg.get("max_grad_norm")

    def _status(self, **kw) -> None:
        (self.log_dir / "status.json").write_text(json.dumps(kw), encoding="utf-8")

    def _gpu_usage(self) -> None:
        peak = (torch.cuda.max_memory_allocated() / 1e6
                if torch.cuda.is_available() else 0.0)
        (self.log_dir / "gpu_usage.json").write_text(
            json.dumps({"gpu_peak_memory_mb": round(peak, 1),
                        "device": self.device}), encoding="utf-8")

    def _step(self, batch) -> float:
        seq, pos, neg = (b.to(self.device) for b in batch)
        pos_logit, neg_logit = self.model(seq, pos, neg)         # [B, L]
        mask = (pos != 0).float()                                # [B, L]
        loss_pos = self.bce(pos_logit, torch.ones_like(pos_logit))
        loss_neg = self.bce(neg_logit, torch.zeros_like(neg_logit))
        loss = ((loss_pos + loss_neg) * mask).sum() / mask.sum().clamp(min=1)
        self.opt.zero_grad()
        loss.backward()
        if self.max_grad_norm:
            nn.utils.clip_grad_norm_(self.model.parameters(),
                                     float(self.max_grad_norm))
        self.opt.step()
        return float(loss.item())

    def fit(self) -> dict:
        epochs = int(self.cfg.get("epochs", 200))
        patience = int(self.cfg.get("early_stopping_patience", 20))
        ckpt_every = int(self.cfg.get("checkpoint_every_n_epochs", 10))
        metric_key = f"NDCG@{list(self.cfg.get('k_values', [10]))[0]}"

        curve, best, best_epoch, bad = [], -1.0, 0, 0
        t0 = time.time()
        for ep in range(1, epochs + 1):
            self.model.train()
            losses = [self._step(b) for b in self.loader]
            train_loss = sum(losses) / max(len(losses), 1)
            val = evaluate(self.model, self.val_split, self.cfg, self.device)
            score = val.get(metric_key, 0.0)
            curve.append({"epoch": ep, "train_loss": round(train_loss, 5),
                          "val": {k: v for k, v in val.items()
                                  if not k.startswith("_")}})
            (self.log_dir / "training_curve.json").write_text(
                json.dumps(curve, indent=2), encoding="utf-8")
            self._status(state="running", epoch=ep, total_epochs=epochs,
                         best_epoch=best_epoch, best_score=round(best, 5))

            if ep % ckpt_every == 0:
                torch.save(self.model.state_dict(),
                           self.log_dir / "checkpoints" / f"epoch_{ep}.pt")
            if score > best:
                best, best_epoch, bad = score, ep, 0
                torch.save(self.model.state_dict(),
                           self.log_dir / "best_model.pt")
            else:
                bad += 1
                if bad >= patience:
                    break

        self._gpu_usage()
        self._status(state="completed", epoch=len(curve), total_epochs=epochs,
                     best_epoch=best_epoch, best_score=round(best, 5))
        return {
            "total_epochs": len(curve),
            "best_epoch": best_epoch,
            "best_val_score": round(best, 5),
            "training_time_hours": round((time.time() - t0) / 3600, 4),
        }
