#!/usr/bin/env python3
import os
from typing import List, Dict, Any, Tuple

import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib


app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TFIDF_PATH = os.path.join(BASE_DIR, "new_tfidf_vectorizer.pt")
MODEL_PATH = os.path.join(BASE_DIR, "new_TFIDF_XGBoost_none.pt")

POSITIVE_LABEL = 1
FRAUD_THRESHOLD = float(os.environ.get("FRAUD_THRESHOLD", "0.7"))
MIN_REVIEW_CHARS = 30
MAX_REVIEWS_PER_REQUEST = 2000

VECTORIZER = None
MODEL = None
MODEL_NAME = None
POS_INDEX = 0


def load_vectorizer(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"TF-IDF vectorizer not found: {path}")
    vec = joblib.load(path)
    return vec


def load_model():
    global MODEL, MODEL_NAME, POS_INDEX

    path = MODEL_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model pipeline not found: {path}")

    MODEL_NAME = os.path.basename(path)
    print(f"Loading model pipeline from {path}", flush=True)
    MODEL = joblib.load(path)

    if hasattr(MODEL, "named_steps") and "clf" in MODEL.named_steps:
        clf = MODEL.named_steps["clf"]
    else:
        clf = MODEL

    if not hasattr(clf, "classes_"):
        raise RuntimeError("Loaded classifier does not expose .classes_ attribute.")

    classes = clf.classes_
    matches = np.where(classes == POSITIVE_LABEL)[0]
    if len(matches) == 0:
        raise RuntimeError(
            f"Positive label {POSITIVE_LABEL} not found in classifier classes_: {classes}"
        )
    POS_INDEX = int(matches[0])
    print(
        f"Loaded model '{MODEL_NAME}' "
        f"with POSITIVE_LABEL={POSITIVE_LABEL}, index={POS_INDEX}",
        flush=True,
    )
    print(
        f"FRAUD_THRESHOLD={FRAUD_THRESHOLD:.2f} "
        f"(probability >= threshold => fraud)",
        flush=True,
    )


def init_app():
    global VECTORIZER
    print(f"Loading TF-IDF from {TFIDF_PATH}", flush=True)
    VECTORIZER = load_vectorizer(TFIDF_PATH)
    print("TF-IDF loaded.", flush=True)

    print("Loading model pipeline...", flush=True)
    load_model()
    print("Backend ready.", flush=True)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


def prepare_texts_from_request(
    reviews: List[Dict[str, Any]]
) -> Tuple[List[str], int]:
    print(f"Received {len(reviews)} reviews", flush=True)

    texts: List[str] = []
    ignored = 0

    if len(reviews) > MAX_REVIEWS_PER_REQUEST:
        reviews = reviews[:MAX_REVIEWS_PER_REQUEST]

    for i, r in enumerate(reviews[:15]):
        t = r.get("text", "")
        rating = r.get("rating", None)
        date = r.get("date", "")
        s = str(t or "").strip()
        print(
            f"RAW[{i}] rating={rating} date={date} len={len(s)} "
            f'text[:200]={s[:200]!r}',
            flush=True,
        )

    for r in reviews:
        t = r.get("text", "")
        if not isinstance(t, str):
            ignored += 1
            continue
        t = t.strip()
        if len(t) < MIN_REVIEW_CHARS:
            ignored += 1
            continue
        texts.append(t)

    for i, t in enumerate(texts[:15]):
        print(
            f"USED[{i}] len={len(t)} text[:200]={t[:200]!r}",
            flush=True,
        )

    print(
        f"prepare_texts_from_request -> kept={len(texts)}, ignored={ignored}",
        flush=True,
    )

    return texts, ignored


def predict_fraud_scores(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.array([], dtype=float)

    X = VECTORIZER.transform(texts)

    if hasattr(MODEL, "predict_proba"):
        proba = MODEL.predict_proba(X)
        scores = proba[:, POS_INDEX]
        return scores

    preds = MODEL.predict(X)
    return np.asarray(preds, dtype=float)


@app.route("/score_reviews", methods=["POST"])
def score_reviews():
    try:
        payload = request.get_json(force=True)
    except Exception as e:
        return jsonify({"error": f"Invalid JSON: {e}"}), 400

    if not isinstance(payload, dict):
        return jsonify({"error": "Body must be a JSON object"}), 400

    asin = payload.get("asin") or ""
    source_url = payload.get("source_url") or ""
    reviews = payload.get("reviews")

    if not isinstance(reviews, list):
        return jsonify({"error": "Field 'reviews' must be a list"}), 400

    texts, ignored = prepare_texts_from_request(reviews)
    n_total = len(reviews)
    n_used = len(texts)

    if n_used == 0:
        return jsonify({
            "asin": asin,
            "source_url": source_url,
            "n_reviews": n_total,
            "n_used": 0,
            "fraud_count": 0,
            "fraud_fraction": 0.0,
            "weighted_review_score": 0.0,
            "model_name": MODEL_NAME,
            "details": {
                "ignored_empty_or_short": ignored,
                "message": "No usable review texts."
            }
        }), 200

    scores = predict_fraud_scores(texts)
    fraud_flags = scores >= FRAUD_THRESHOLD
    fraud_count = int(fraud_flags.sum())
    fraud_fraction = float(fraud_count) / float(n_used)

    for i in range(min(10, len(scores))):
        print(
            f"p(spam)[{i}]={scores[i]:.3f} "
            f"flag={bool(fraud_flags[i])} "
            f"text[:80]={texts[i][:80]!r}",
            flush=True,
        )

    weighted_review_score = fraud_fraction * 50.0

    resp = {
        "asin": asin,
        "source_url": source_url,
        "n_reviews": n_total,
        "n_used": n_used,
        "fraud_count": fraud_count,
        "fraud_fraction": fraud_fraction,
        "weighted_review_score": weighted_review_score,
        "model_name": MODEL_NAME,
        "details": {
            "ignored_empty_or_short": ignored,
            "fraud_threshold": FRAUD_THRESHOLD,
        }
    }

    return jsonify(resp), 200

def demo_sample_prediction():
    sample_reviews = [
        {
            "text": (
                "This product is amazing. It arrived on time and works exactly "
                "as advertised. I'm very happy with the quality."
            )
        },
        {
            "text": (
                "Total scam. The item is nothing like the pictures, feels super cheap, "
                "and the seller refused to refund. I think this is a fake product."
            )
        },
    ]

    texts = [r["text"] for r in sample_reviews]
    scores = predict_fraud_scores(texts)
    flags = scores >= FRAUD_THRESHOLD

    print("\nSample review predictions:", flush=True)
    for i, r in enumerate(sample_reviews):
        print(f"Review {i+1}:", flush=True)
        print("  Text:", r["text"], flush=True)
        print(f"  p(spam)={scores[i]:.3f}, flag={bool(flags[i])}", flush=True)


if __name__ == "__main__":
    init_app()

    demo_sample_prediction()

    app.run(host="0.0.0.0", port=8000, debug=False)
