"""The run configs resolve over their base, and train.py's --set flags add up and a missing
init_from stops the run. Heavy imports are stubbed: nothing is trained."""
import glob
import os
import sys
from unittest import mock

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
HEAVY = ("lightning", "lightning.pytorch", "lightning.pytorch.callbacks", "lightning.pytorch.loggers", "torch",
         "torch.utils", "torch.utils.data", "transformers", "repostal_training.data.loader", "repostal_training.model")
with mock.patch.dict(sys.modules, {m: mock.MagicMock() for m in HEAVY}):
    from repostal_training import train


def test_configs_resolve():
    paths = glob.glob(f"{ROOT}/configs/std_*.yaml")
    assert len(paths) == 6
    for p in paths:
        cfg = train.load_config(p, [])
        assert cfg["name"] == os.path.basename(p)[:-5] and len(cfg["sources"]) == 3 and "base" not in cfg
        assert ("init_from" in cfg) == ("distill" in cfg)


def test_repeated_set_and_missing_init_from(tmp_path, monkeypatch):
    args = ["train", f"{ROOT}/configs/std_minilm.yaml", "--set", f"out={tmp_path}", "init_from=no/such/run", "--set", "lr=1e-3"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit, match="no/such/run"):
        train.main()
    assert os.listdir(tmp_path) == []
