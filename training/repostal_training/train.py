"""Train a token classifier on the weighted mixture with the Lightning Trainer.

  python -m repostal_training.train CONFIG.yaml [--init-from HF_DIR] [--resume last|CKPT]
         [--set key=value ...]

Outputs under OUT/NAME: ckpt/ (last.ckpt + best on val token accuracy), logs/ (CSV),
hf/ (final model + tokenizer, save_pretrained) and hf_best/ (the best checkpoint's model).
"""
import argparse
import json
import os
import subprocess

import lightning as L
import torch
import yaml
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint, ThroughputMonitor
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .eval import load_set

from . import REPO
from .data.loader import Collator, Mixture, eval_examples
from .model import Tagger


def load_config(path, overrides):
    cfg = yaml.safe_load(open(path))
    for kv in overrides:
        k, v = kv.split("=", 1)
        node, *path_ = k.split(".")
        d = cfg
        for p in [node, *path_][:-1]:
            d = d.setdefault(p, {})
        d[[node, *path_][-1]] = yaml.safe_load(v)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--init-from", help="saved HF directory to start from (new data)")
    ap.add_argument("--resume", help="'last' or a checkpoint path")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    out = os.path.join(REPO, cfg.get("out", "runs_std"), cfg["name"])
    os.makedirs(out, exist_ok=True)
    yaml.safe_dump(cfg, open(os.path.join(out, "config.yaml"), "w"))
    commit = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    info = {"commit": commit or None, "config": cfg, "init_from": a.init_from, "resume": a.resume}
    json.dump(info, open(os.path.join(out, "run_info.json"), "w"), indent=1)
    torch.set_float32_matmul_precision(cfg.get("matmul_precision", "high"))
    if cfg.get("gpu_mem_gb") and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, cfg["gpu_mem_gb"] / total))
    L.seed_everything(cfg.get("seed", 0), workers=True)

    model_path = a.init_from or cfg["model"]
    tok = AutoTokenizer.from_pretrained(model_path)
    dist = cfg.get("distill") or {}
    t_tok = AutoTokenizer.from_pretrained(dist["teacher"]) if dist.get("teacher") else None

    ckpt_path = None
    start_step = 0
    if a.resume:
        ckpt_path = os.path.join(out, "ckpt", "last.ckpt") if a.resume == "last" else a.resume
        start_step = torch.load(ckpt_path, map_location="cpu", weights_only=False)["global_step"]

    train_ds = Mixture(cfg["sources"], tok, seed=cfg.get("seed", 0), max_length=cfg.get("max_length", 128),
                       noise_weights=cfg.get("noise_weights", (0.5, 0.3, 0.2)), start_step=start_step,
                       lines_per_step=cfg["batch_size"] * cfg.get("accumulate", 1), teacher_tok=t_tok)
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], collate_fn=Collator(tok, t_tok),
                          num_workers=cfg.get("num_workers", 8), pin_memory=True, persistent_workers=True,
                          prefetch_factor=4)
    rows = load_set(os.path.join(REPO, cfg.get("val_set", "data/sets/clean.jsonl")), cfg.get("val_rows", 2000))
    val = [{k: v for k, v in e.items() if k != "n_words"} for e in eval_examples(rows, tok)]
    val_dl = DataLoader(val, batch_size=cfg.get("val_batch", 64), collate_fn=Collator(tok))

    module = Tagger(model_path, lr=float(cfg["lr"]), weight_decay=cfg.get("weight_decay", 0.01),
                    warmup_steps=cfg.get("warmup_steps", 500), total_steps=cfg["max_steps"],
                    teacher=dist.get("teacher"), alpha=dist.get("alpha", 0.5),
                    temperature=dist.get("temperature", 2.0), layers=cfg.get("layers"))
    keep = cfg.get("checkpoint", True)  # false for smoke runs: no .ckpt files, hf/ only
    best = ModelCheckpoint(dirpath=os.path.join(out, "ckpt"), monitor="val_tok_acc", mode="max",
                           save_top_k=1, save_last=True, filename="best-{step}-{val_tok_acc:.4f}")
    trainer = L.Trainer(
        enable_checkpointing=keep,
        accelerator="auto", devices=1, precision=cfg.get("precision", "bf16-mixed"),
        max_steps=cfg["max_steps"], val_check_interval=cfg.get("val_check_interval", 1000),
        check_val_every_n_epoch=None, log_every_n_steps=cfg.get("log_every", 50),
        gradient_clip_val=cfg.get("grad_clip", 1.0), enable_progress_bar=False,
        accumulate_grad_batches=cfg.get("accumulate", 1),
        logger=CSVLogger(out, name="logs"),
        callbacks=[best] * keep + [LearningRateMonitor("step"),
                   ThroughputMonitor(batch_size_fn=lambda b: b["input_ids"].size(0))])
    trainer.fit(module, train_dl, val_dl, ckpt_path=ckpt_path)

    module.model.save_pretrained(os.path.join(out, "hf"))
    tok.save_pretrained(os.path.join(out, "hf"))
    json.dump(info, open(os.path.join(out, "hf", "run_info.json"), "w"), indent=1)
    if keep and best.best_model_path:
        sd = torch.load(best.best_model_path, map_location="cpu", weights_only=False)["state_dict"]
        module.load_state_dict(sd, strict=False)
        module.model.save_pretrained(os.path.join(out, "hf_best"))
        tok.save_pretrained(os.path.join(out, "hf_best"))
        json.dump(info, open(os.path.join(out, "hf_best", "run_info.json"), "w"), indent=1)
    print(f"done: {out} best={best.best_model_path} score={best.best_model_score}", flush=True)


if __name__ == "__main__":
    main()
