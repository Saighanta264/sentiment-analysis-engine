"""Dataset loading for sentiment classification.

By default builds a balanced, reproducible 3-class dataset from sentence
templates so the project trains fully offline. Set ``config.HF_DATASET`` to use
a real Hugging Face dataset instead.
"""
from __future__ import annotations

import random

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

# Sentiment-bearing building blocks used to compose labeled examples.
_SUBJECTS = [
    "the movie", "this product", "the service", "the food", "the hotel",
    "the app", "their support team", "the new update", "the delivery",
    "the experience", "this book", "the restaurant", "the customer service",
    "the user interface", "the battery life",
]
_POSITIVE = [
    "was absolutely fantastic", "exceeded all my expectations",
    "was wonderful and I loved it", "is the best I have ever used",
    "made me really happy", "was excellent in every way",
    "worked flawlessly", "was a delightful surprise", "is incredibly good",
    "totally blew me away",
]
_NEUTRAL = [
    "was okay, nothing special", "was about what I expected",
    "is fine for everyday use", "was neither good nor bad",
    "did the job", "was average overall", "is acceptable",
    "was reasonable for the price", "worked as described",
    "was a standard experience",
]
_NEGATIVE = [
    "was terrible and disappointing", "completely failed to work",
    "was a total waste of money", "made me really frustrated",
    "was the worst I have ever seen", "broke after one day",
    "was awful and unusable", "let me down badly", "was painfully slow",
    "is not worth it at all",
]

_BANK = {"positive": _POSITIVE, "neutral": _NEUTRAL, "negative": _NEGATIVE}


def _build_templated(n_per_class: int = 250) -> pd.DataFrame:
    rng = random.Random(config.RANDOM_STATE)
    rows = []
    for label, phrases in _BANK.items():
        for _ in range(n_per_class):
            subj = rng.choice(_SUBJECTS)
            phrase = rng.choice(phrases)
            text = f"{subj.capitalize()} {phrase}."
            rows.append({"text": text, "label": config.LABEL2ID[label]})
    rng.shuffle(rows)
    return pd.DataFrame(rows)


def load_dataframe() -> pd.DataFrame:
    if config.HF_DATASET:
        from datasets import load_dataset

        ds = load_dataset(config.HF_DATASET, "sentiment", split="train")
        return pd.DataFrame({"text": ds["text"], "label": ds["label"]})

    csv = config.DATA_DIR / "sample_reviews.csv"
    if csv.exists():
        return pd.read_csv(csv)
    df = _build_templated()
    df.to_csv(csv, index=False)
    return df


def splits():
    df = load_dataframe()
    train, temp = train_test_split(
        df, test_size=0.3, random_state=config.RANDOM_STATE, stratify=df["label"]
    )
    val, test = train_test_split(
        temp, test_size=0.5, random_state=config.RANDOM_STATE, stratify=temp["label"]
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


if __name__ == "__main__":
    tr, va, te = splits()
    print(f"train={len(tr)} val={len(va)} test={len(te)}")
    print(tr.head())
