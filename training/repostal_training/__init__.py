"""Standard-stack trainer for repostal: HF transformers + Lightning + ONNX Runtime.
Only glue lives here; label-preserving noise comes from `repostal_py`, labels, test sets
and the scorer from `repostal_training.eval`. Run the steps from the training directory
(`python -m repostal_training.<step>`); paths in configs are relative to it (`REPO`), and
so are data/ and runs_std/."""
import importlib
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def runtime(module="repostal"):
    """A module of this checkout's `repostal` package (../src), not of an installed one."""
    src = os.path.join(os.path.dirname(REPO), "src")
    if sys.path[0] != src:
        sys.path.insert(0, src)
    return importlib.import_module(module)
