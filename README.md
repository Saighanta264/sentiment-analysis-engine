# Sentiment Analysis & Text Classification Engine

Fine-tunes a BERT-family transformer for **multi-class sentiment classification**
(negative / neutral / positive) and serves it as a production-style REST API
with logging and latency monitoring hooks for real-time inference.

**Stack:** Python · PyTorch · Hugging Face Transformers · Datasets · Flask ·
scikit-learn

## Highlights
- **BERT fine-tuning** — fine-tunes `distilbert-base-uncased` (swap to
  `bert-base-uncased` for GPU) using the Hugging Face `Trainer`.
- **Proper NLP pipeline** — tokenization with attention masks, dynamic padding
  via `DataCollatorWithPadding`, and batched GPU/CPU training.
- **Rigorous evaluation** — macro precision, recall, and F1 plus a full
  `classification_report` on a held-out test split.
- **Production REST API** — Flask service with `/predict`, `/predict/batch`, and
  `/health` endpoints, request logging, and per-request latency tracking to
  support post-deployment performance monitoring and drift detection.
- **Runs offline** — ships a reproducible templated dataset; point
  `config.HF_DATASET` at a real Hugging Face dataset for a harder benchmark.

## Project layout
```
sentiment-analysis-engine/
├── src/
│   ├── config.py    # model name, labels, hyperparameters
│   ├── data.py      # dataset build + train/val/test split
│   ├── train.py     # tokenize, fine-tune, evaluate, save model
│   ├── predict.py   # cached-model inference helper
│   └── app.py       # Flask REST API with logging/monitoring hooks
├── requirements.txt
└── README.md
```

## Quickstart
```bash
cd sentiment-analysis-engine
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train     # fine-tune BERT and save to artifacts/model
python -m src.predict   # sanity-check predictions
python -m src.app       # serve the API on http://localhost:5000
```

### Call the API
```bash
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "The delivery was incredibly fast and the staff were wonderful!"}'
# -> {"label":"positive","confidence":0.99,"probabilities":{...},"latency_ms":...}
```

## Outputs
- `artifacts/model/` — fine-tuned model + tokenizer (load with `predict.py`)
- `reports/metrics.json` — macro accuracy/precision/recall/F1 on the test set
- `reports/classification_report.txt` — per-class report
- `reports/api.log` — API request + latency log
