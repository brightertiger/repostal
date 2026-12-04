"""LightningModule around AutoModelForTokenClassification (plain softmax head), AdamW with
the transformers linear warm-up schedule, and optional distillation from a frozen teacher
(KL on per-word soft labels, mixed with cross-entropy). `layers` keeps only the encoder's
first N layers (a truncated student initialised from the model's own weights)."""
import lightning as L
import torch
import torch.nn.functional as F
from torchmetrics import MeanMetric
from torchmetrics.classification import MulticlassAccuracy
from transformers import AutoConfig, AutoModelForTokenClassification, get_linear_schedule_with_warmup

from repostal_eval import LABELS

KEYS = ("input_ids", "attention_mask", "token_type_ids")


def tagger_config(model, layers=None):
    """The model's config with our label set; with `layers`, only the first N encoder layers
    (their weights load, the rest are dropped)."""
    cfg = AutoConfig.from_pretrained(model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
                                     label2id={l: i for i, l in enumerate(LABELS)})
    if layers:
        cfg.num_hidden_layers = layers
        if getattr(cfg, "layer_types", None):  # ModernBERT: one attention type per layer
            cfg.layer_types = cfg.layer_types[:layers]
    return cfg


class Tagger(L.LightningModule):
    def __init__(self, model, lr=5e-5, weight_decay=0.01, warmup_steps=500, total_steps=10_000,
                 teacher=None, alpha=0.5, temperature=2.0, layers=None):
        super().__init__()
        self.save_hyperparameters()
        # dtype=float32: transformers 5 otherwise keeps the checkpoint's dtype (mDeBERTa's
        # Hub weights are float16, and AdamW on float16 weights gives NaN at once)
        self.model = AutoModelForTokenClassification.from_pretrained(
            model, config=tagger_config(model, layers), ignore_mismatched_sizes=True, dtype=torch.float32)
        self.teacher = None
        if teacher:
            self.teacher = AutoModelForTokenClassification.from_pretrained(teacher, dtype=torch.float32).eval()
            self.teacher.requires_grad_(False)
        self.strict_loading = False  # checkpoints leave the frozen teacher out
        self.train_tok = MulticlassAccuracy(len(LABELS), average="micro", ignore_index=-100)
        self.val_tok = MulticlassAccuracy(len(LABELS), average="micro", ignore_index=-100)
        self.val_full = MeanMetric()

    def forward(self, batch, prefix=""):
        return self.model(**{k: batch[prefix + k] for k in KEYS if prefix + k in batch}).logits

    def training_step(self, batch, _):
        logits, y = self(batch), batch["labels"]
        ce = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), ignore_index=-100)
        loss = ce
        if self.teacher is not None:
            with torch.no_grad():
                t = self.teacher(**{k: batch["t_" + k] for k in KEYS if "t_" + k in batch}).logits
            s_w, t_w = logits[y != -100].float(), t[batch["t_labels"] != -100].float()
            if s_w.shape == t_w.shape:  # same words on both sides (truncation can differ)
                T = self.hparams.temperature
                kl = F.kl_div(F.log_softmax(s_w / T, -1), F.log_softmax(t_w / T, -1),
                              log_target=True, reduction="batchmean") * T * T
                loss = self.hparams.alpha * kl + (1 - self.hparams.alpha) * ce
                self.log("train_kl", kl)
        self.train_tok(logits.argmax(-1), y)
        self.log_dict({"train_loss": loss, "train_ce": ce, "train_tok_acc": self.train_tok})
        if torch.cuda.is_available() and self.global_step % self.trainer.log_every_n_steps == 0:
            self.log("gpu_mem_gb", torch.cuda.max_memory_allocated() / 2**30)
        return loss

    def validation_step(self, batch, _):
        y = batch["labels"]
        pred = self(batch).argmax(-1)
        self.val_tok(pred, y)
        # a row is right when every word label is; rows with no labelled word are wrong
        wrong = ((pred != y) & (y != -100)).any(-1) | (y == -100).all(-1)
        self.val_full(1.0 - wrong.float())
        self.log_dict({"val_tok_acc": self.val_tok, "val_full_parse": self.val_full})

    def train(self, mode=True):  # the teacher stays in eval mode (no dropout)
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()
        return self

    def on_save_checkpoint(self, ckpt):
        ckpt["state_dict"] = {k: v for k, v in ckpt["state_dict"].items() if not k.startswith("teacher.")}

    def configure_optimizers(self):
        params = list(self.model.named_parameters())
        opt = torch.optim.AdamW(
            [{"params": [p for _, p in params if p.ndim > 1], "weight_decay": self.hparams.weight_decay},
             {"params": [p for _, p in params if p.ndim <= 1], "weight_decay": 0.0}], lr=self.hparams.lr)
        sch = get_linear_schedule_with_warmup(opt, self.hparams.warmup_steps, self.hparams.total_steps)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}
