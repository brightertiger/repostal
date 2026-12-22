"""Train a token classifier on the weighted mixture with the Lightning Trainer.

  python -m repostal_training.train CONFIG.yaml [--init-from HF_DIR] [--resume last|CKPT]
         [--set key=value ...] [--set ...]

Outputs under OUT/NAME: ckpt/ (last.ckpt + best on val token accuracy), logs/ (CSV),
hf/ (final model + tokenizer, save_pretrained) and hf_best/ (the best checkpoint's model, or
the final one when it scores higher). hf_best/run_info.json records that model's val_tok_acc; a
later run of the same NAME replaces hf_best only with a score at least as high.
CONFIG may name a `base` config (a path relative to its own directory): its top-level keys
replace the base's. `init_from` (or --init-from, which wins) is the saved HF directory whose
weights and tokenizer the run starts from; without it the run starts from `model`.
--set takes the keys of the config and of OPTIONS; repeated flags add up.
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
from .constants import NOISE_WEIGHTS, TRAIN_MAX_LENGTH
from .data.loader import Collator, Mixture, eval_examples
from .model import Tagger


# keys main() reads that a config may leave out, with their types (--set accepts them too)
OPTIONS = {
    "init_from": str, "out": str, "matmul_precision": str, "gpu_mem_gb": float, "seed": int, "max_length": int,
    "noise_weights": list, "accumulate": int, "num_workers": int, "val_set": str, "val_rows": int,
    "val_batch": int, "weight_decay": float, "warmup_steps": int, "layers": int, "checkpoint": bool,
    "precision": str, "val_check_interval": int, "log_every": int, "grad_clip": float,
    "distill": dict, "distill.teacher": str, "distill.alpha": float, "distill.temperature": float,
}


def coerce(key, text, kind):
    """The value of `--set key=text` as `kind` (YAML reads 1e-3 as a string); null stays None."""
    v = yaml.safe_load(text)
    if v is None or kind is None or type(v) is kind:
        return v
    if kind is str:
        return text
    if kind in (int, float) and not isinstance(v, bool):
        try:
            f = float(v)
            if kind is float or f.is_integer():
                return kind(f)
        except (TypeError, ValueError):
            pass
    raise SystemExit(f"--set {key}={text}: expected {kind.__name__}")


def read_config(path):
    """The config in `path` over the one its `base` key names (top-level keys replace)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("base", None)
    return {**read_config(os.path.join(os.path.dirname(path), base)), **cfg} if base else cfg


def load_config(path, overrides):
    cfg = read_config(path)
    for kv in overrides:
        k, eq, v = kv.partition("=")
        *parents, last = k.split(".")
        d = cfg
        for p in parents:
            d = d.get(p) if isinstance(d, dict) else None
        known = isinstance(d, dict) and last in d
        if not eq or not (known or k in OPTIONS):
            raise SystemExit(f"--set {kv}: " + (f"unknown config key {k!r}" if eq else "expected key=value"))
        old = d[last] if known else None
        v = coerce(k, v, OPTIONS.get(k) or (None if old is None else type(old)))
        d = cfg
        for p in parents:
            if d.get(p) is None:
                d[p] = {}
            d = d[p]
        d[last] = v
    return cfg


def recorded_score(hf_best):
    """The val_tok_acc of the model in `hf_best`; None without one (no model, or an older run's)."""
    path = os.path.join(hf_best, "run_info.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f).get("val_tok_acc")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--init-from", help="saved HF directory to start from (overrides the config's init_from)")
    ap.add_argument("--resume", help="'last' or a checkpoint path")
    ap.add_argument("--set", nargs="*", action="extend", default=[], help="config overrides key=value")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if a.init_from:
        cfg["init_from"] = a.init_from
    init_from = cfg.get("init_from")
    if init_from and not os.path.isdir(init_from):
        raise SystemExit(f"init_from {init_from}: no such directory (train or copy that run first, give another with "
                         f"--init-from, or start from {cfg['model']} with --set init_from=null)")
    out = os.path.join(REPO, cfg.get("out", "runs_std"), cfg["name"])
    os.makedirs(out, exist_ok=True)
    yaml.safe_dump(cfg, open(os.path.join(out, "config.yaml"), "w"))
    commit = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    info = {"commit": commit or None, "config": cfg, "init_from": init_from, "resume": a.resume}
    json.dump(info, open(os.path.join(out, "run_info.json"), "w"), indent=1)
    torch.set_float32_matmul_precision(cfg.get("matmul_precision", "high"))
    if cfg.get("gpu_mem_gb") and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, cfg["gpu_mem_gb"] / total))
    L.seed_everything(cfg.get("seed", 0), workers=True)

    model_path = init_from or cfg["model"]
    tok = AutoTokenizer.from_pretrained(model_path)
    dist = cfg.get("distill") or {}
    t_tok = AutoTokenizer.from_pretrained(dist["teacher"]) if dist.get("teacher") else None

    ckpt_path = None
    start_step = 0
    if a.resume:
        ckpt_path = os.path.join(out, "ckpt", "last.ckpt") if a.resume == "last" else a.resume
        start_step = torch.load(ckpt_path, map_location="cpu", weights_only=False)["global_step"]

    train_ds = Mixture(cfg["sources"], tok, seed=cfg.get("seed", 0),
                       max_length=cfg.get("max_length", TRAIN_MAX_LENGTH),
                       noise_weights=cfg.get("noise_weights", NOISE_WEIGHTS), start_step=start_step,
                       lines_per_step=cfg["batch_size"] * cfg.get("accumulate", 1), teacher_tok=t_tok)
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], collate_fn=Collator(tok, t_tok),
                          num_workers=cfg.get("num_workers", 8), pin_memory=True, persistent_workers=True,
                          prefetch_factor=4)
    rows = load_set(os.path.join(REPO, cfg.get("val_set", "data/sets/clean.jsonl")), cfg.get("val_rows", 2000))
    val = eval_examples(rows, tok)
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
    # the steps after the last val_check_interval get their validation here; trainer.validate
    # does not reach ModelCheckpoint, so compare by hand (a tie keeps the checkpoint)
    final = trainer.validate(module, val_dl)[0]["val_tok_acc"] if keep else None
    score = None if best.best_model_score is None else float(best.best_model_score)
    best_path = best.best_model_path
    if keep and (not best_path or final > score):
        best_path, score = os.path.join(out, "hf"), final
    elif keep:
        sd = torch.load(best.best_model_path, map_location="cpu", weights_only=False)["state_dict"]
        module.load_state_dict(sd, strict=False)
    # a final step that won an earlier run is in no checkpoint: only its recorded score protects it
    hf_best = os.path.join(out, "hf_best")
    old = recorded_score(hf_best) if keep else None
    if old is not None and score < old:
        print(f"kept {hf_best}: its val_tok_acc {old} is above this run's {score}", flush=True)
        best_path, score = hf_best, old
    elif keep:
        module.model.save_pretrained(hf_best)
        tok.save_pretrained(hf_best)
        json.dump({**info, "val_tok_acc": score}, open(os.path.join(hf_best, "run_info.json"), "w"), indent=1)
    print(f"done: {out} best={best_path} score={score}", flush=True)


if __name__ == "__main__":
    main()
