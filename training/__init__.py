"""Standard-stack trainer for repostal: HF transformers + Lightning + ONNX Runtime.
Only glue lives here; label-preserving noise comes from `repostal_py`, labels, test sets
and the scorer from `repostal_eval`. Run the steps from the repository root
(`python -m training.<step>`); paths in configs and arguments are relative to it."""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
