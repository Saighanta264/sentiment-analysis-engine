"""Inference helper for the fine-tuned sentiment model.

Loads the saved model once and exposes ``predict()`` returning the label plus
per-class probabilities. Falls back to the base model with a warning if no
fine-tuned checkpoint exists yet.
"""
from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from . import config


@functools.lru_cache(maxsize=1)
def _load():
    path = config.MODEL_DIR if (config.MODEL_DIR / "config.json").exists() else config.BASE_MODEL
    if path == config.BASE_MODEL:
        print("[predict] No fine-tuned model found; using base weights. Run src.train first.")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.eval()
    return tokenizer, model


def predict(text: str) -> dict:
    tokenizer, model = _load()
    enc = tokenizer(
        text, truncation=True, max_length=config.MAX_LENGTH, return_tensors="pt"
    )
    with torch.no_grad():
        logits = model(**enc).logits
    probs = F.softmax(logits, dim=-1).squeeze(0).tolist()
    idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    return {
        "text": text,
        "label": config.ID2LABEL[idx],
        "confidence": round(probs[idx], 4),
        "probabilities": {config.ID2LABEL[i]: round(p, 4) for i, p in enumerate(probs)},
    }


if __name__ == "__main__":
    for s in [
        "This product completely exceeded my expectations!",
        "It was okay, nothing special.",
        "Worst purchase I have ever made.",
    ]:
        print(predict(s))
