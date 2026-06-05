"""Flask REST API serving the fine-tuned sentiment model.

Run:  python -m src.app
Then: curl -X POST http://localhost:5000/predict \
           -H "Content-Type: application/json" \
           -d '{"text": "I absolutely love this!"}'

Includes request/latency logging hooks to support post-deployment monitoring.
"""
from __future__ import annotations

import logging
import time

from flask import Flask, jsonify, request

from . import config
from .predict import predict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(config.REPORTS_DIR / "api.log"),
    ],
)
logger = logging.getLogger("sentiment-api")

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": config.BASE_MODEL, "labels": config.LABELS})


@app.post("/predict")
def predict_endpoint():
    start = time.perf_counter()
    payload = request.get_json(silent=True) or {}
    text = payload.get("text")
    if not text or not isinstance(text, str):
        logger.warning("Bad request: missing 'text'")
        return jsonify({"error": "JSON body must include a non-empty 'text' string"}), 400

    result = predict(text)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    result["latency_ms"] = latency_ms
    # Monitoring hook: log prediction + latency for drift / performance tracking.
    logger.info("predict label=%s conf=%.3f latency_ms=%.2f",
                result["label"], result["confidence"], latency_ms)
    return jsonify(result)


@app.post("/predict/batch")
def predict_batch():
    payload = request.get_json(silent=True) or {}
    texts = payload.get("texts")
    if not isinstance(texts, list) or not texts:
        return jsonify({"error": "JSON body must include a non-empty 'texts' array"}), 400
    return jsonify({"results": [predict(t) for t in texts]})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
