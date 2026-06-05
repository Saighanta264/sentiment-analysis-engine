"""Fine-tune a BERT-family model for multi-class sentiment classification.

Run:  python -m src.train

Handles tokenization (with attention masks), batched training via the
Hugging Face Trainer, and evaluation with precision / recall / F1.
"""
from __future__ import annotations

import json

import numpy as np
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score, precision_score, recall_score,
)
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
    Trainer, TrainingArguments,
)

from . import config
from .data import splits


def _tokenize(tokenizer):
    def fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=config.MAX_LENGTH,
        )
    return fn


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, average="macro", zero_division=0),
        "recall": recall_score(labels, preds, average="macro", zero_division=0),
        "f1": f1_score(labels, preds, average="macro", zero_division=0),
    }


def main() -> None:
    train_df, val_df, test_df = splits()
    print(f"[train] sizes: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    tok = _tokenize(tokenizer)

    ds_train = Dataset.from_pandas(train_df).map(tok, batched=True)
    ds_val = Dataset.from_pandas(val_df).map(tok, batched=True)
    ds_test = Dataset.from_pandas(test_df).map(tok, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        config.BASE_MODEL,
        num_labels=len(config.LABELS),
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID,
    )

    args = TrainingArguments(
        output_dir=str(config.ROOT / "artifacts" / "checkpoints"),
        num_train_epochs=config.EPOCHS,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=20,
        report_to=[],
        seed=config.RANDOM_STATE,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        compute_metrics=compute_metrics,
        data_collator=DataCollatorWithPadding(tokenizer),
    )

    trainer.train()

    print("\n[train] Test-set evaluation:")
    metrics = trainer.evaluate(ds_test)
    metrics = {k.replace("eval_", ""): float(v) for k, v in metrics.items()
               if k.startswith("eval_") and k != "eval_runtime"}
    for k, v in metrics.items():
        print(f"       {k}: {v:.4f}")

    preds = np.argmax(trainer.predict(ds_test).predictions, axis=-1)
    report = classification_report(
        test_df["label"], preds, target_names=config.LABELS, zero_division=0
    )
    print("\n" + report)

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(config.MODEL_DIR)
    tokenizer.save_pretrained(config.MODEL_DIR)
    with open(config.REPORTS_DIR / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    with open(config.REPORTS_DIR / "classification_report.txt", "w") as fh:
        fh.write(report)

    print(f"\n[train] Saved fine-tuned model -> {config.MODEL_DIR}")


if __name__ == "__main__":
    main()
