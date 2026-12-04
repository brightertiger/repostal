"""Standard-stack trainer for repostal: HF transformers + Lightning + ONNX Runtime.
Only glue lives here; label-preserving noise comes from `repostal_py`, labels, test sets
and the scorer from `repostal_training.eval`. Run the steps from the training directory
(`python -m repostal_training.<step>`); paths in configs are relative to it (`REPO`), and
so are data/ and runs_std/."""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
