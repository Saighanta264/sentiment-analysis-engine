"""Configuration for the sentiment analysis engine."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "artifacts" / "model"
REPORTS_DIR = ROOT / "reports"

for _d in (DATA_DIR, MODEL_DIR.parent, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# distilbert is small enough to fine-tune on CPU for a demo; swap for
# "bert-base-uncased" when a GPU is available.
BASE_MODEL = "distilbert-base-uncased"

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

MAX_LENGTH = 64
RANDOM_STATE = 42

# Training hyperparameters (kept light so the demo finishes quickly on CPU).
EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 5e-5

# Optional: set to a Hugging Face dataset to fine-tune on real-world data
# (e.g. "tweet_eval"/"sentiment"). When None, the bundled templated dataset
# is used so the project runs fully offline.
HF_DATASET = None
