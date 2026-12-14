"""Competition constants and local paths."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "input" / "raw"
OUTPUT_DIR = ROOT / "outputs"
SUBMISSION_DIR = OUTPUT_DIR / "submissions"
OOF_DIR = OUTPUT_DIR / "oof"
MODEL_DIR = OUTPUT_DIR / "models"

# Exact label vocabulary from the competition overview.
MODEL_LABELS = [
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "qwen3.8-max",
    "glm-5.3",
    "glm-5.3-flash",
    "kimi-k3",
]

N_CLASSES = len(MODEL_LABELS)
RANDOM_SEED = 42
N_FOLDS = 5
