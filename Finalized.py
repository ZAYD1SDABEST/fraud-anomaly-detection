#!/usr/bin/env python3
import os
import json
import argparse
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, roc_curve, auc, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import matplotlib.pyplot as plt

import xgboost as xgb
import joblib


def load_all_json(data_root: str, max_rows_per_file: int = 200_000):
    all_objs = []
    total_files = 0
    total_rows = 0

    for root, dirs, files in os.walk(data_root):
        for fname in files:
            if not fname.endswith(".json"):
                continue

            fpath = os.path.join(root, fname)

            # extra guard in case of weird dir/file structure
            if not os.path.isfile(fpath):
                continue

            file_rows = 0
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            # skip malformed lines
                            continue

                        all_objs.append(obj)
                        file_rows += 1
                        total_rows += 1

                        if file_rows >= max_rows_per_file:
                            break
            except OSError as e:
                print(f"Error reading {fpath}: {e}")
                continue

            print(f"Loaded {file_rows:8d} rows from {fpath}")
            total_files += 1

    print(f"Finished loading. Files read: {total_files}, total rows: {total_rows}")
    return all_objs


def get_models():
    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            n_jobs=-1,
            class_weight=None,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            eval_metric="logloss",
            tree_method="hist",
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            n_jobs=-1,
            class_weight=None,
            solver="liblinear",
        ),
    }
    return models


def get_samplers():
    return {
        "none": None,
        "RandomOverSampler": RandomOverSampler(random_state=42),
        "SMOTE": SMOTE(random_state=42),
    }

def run_experiments(X_train, X_test, y_train, y_test, feature_name: str):
    results = []

    print(f"\n{feature_name}: class distribution ", flush=True)
    print("Train:", np.bincount(y_train.astype(int)), flush=True)
    print("Test :", np.bincount(y_test.astype(int)), flush=True)

    models = get_models()
    samplers = get_samplers()

    ordered_combos = [
        ("XGBoost", "none"),
        ("RandomForest", "none"),
        ("LogisticRegression", "none"),
        ("XGBoost", "SMOTE"),
        ("RandomForest", "SMOTE"),
        ("LogisticRegression", "SMOTE"),
        ("XGBoost", "RandomOverSampler"),
        ("RandomForest", "RandomOverSampler"),
        ("LogisticRegression", "RandomOverSampler"),
    ]

    best_overall = {
        "f1": -1.0,
        "pipeline": None,
        "features": feature_name,
        "model": None,
        "sampler": None,
    }

    for model_name, sampler_name in ordered_combos:
        model = models[model_name]
        sampler = samplers[sampler_name]

        label = f"{feature_name} + {model_name} + {sampler_name}"

        steps = []
        if sampler is not None:
            steps.append(("sampler", sampler))
        steps.append(("scaler", StandardScaler(with_mean=False)))
        steps.append(("clf", model))

        pipe = ImbPipeline(steps=steps)

        print(f"\nTraining: {label}", flush=True)
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")

        print(f"{label} Acc: {acc:.4f}, Macro F1: {f1_macro:.4f}", flush=True)
        print(classification_report(y_test, y_pred, digits=4), flush=True)

        if model_name == "XGBoost" and sampler_name == "none":
            print("Generating confusion matrix and ROC curve for "
                  "TFIDF + XGBoost + none...", flush=True)

            cm = confusion_matrix(y_test, y_pred)
            fig_cm, ax_cm = plt.subplots(figsize=(6, 6))
            im = ax_cm.imshow(cm, interpolation="nearest")
            ax_cm.set_title("Confusion Matrix - TFIDF + XGBoost + none")
            plt.colorbar(im, ax=ax_cm)
            tick_marks = np.arange(2)
            ax_cm.set_xticks(tick_marks)
            ax_cm.set_yticks(tick_marks)
            ax_cm.set_xticklabels(["real (0)", "fake (1)"])
            ax_cm.set_yticklabels(["real (0)", "fake (1)"])
            ax_cm.set_xlabel("Predicted label")
            ax_cm.set_ylabel("True label")

            thresh = cm.max() / 2.0
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax_cm.text(
                        j,
                        i,
                        format(cm[i, j], "d"),
                        ha="center",
                        va="center",
                        color="white" if cm[i, j] > thresh else "black",
                    )

            plt.tight_layout()
            plt.savefig("cm_TFIDF_XGBoost_none.png", dpi=300, bbox_inches="tight")
            plt.close(fig_cm)
            print("Saved confusion matrix to cm_TFIDF_XGBoost_none.png", flush=True)

            if len(np.unique(y_test)) == 2:
                # probability for the "1" class
                y_proba = pipe.predict_proba(X_test)[:, 1]

                fpr, tpr, _ = roc_curve(y_test, y_proba)
                roc_auc = auc(fpr, tpr)

                fig_roc, ax_roc = plt.subplots(figsize=(6, 6))
                ax_roc.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.4f})")
                ax_roc.plot([0, 1], [0, 1], linestyle="--")
                ax_roc.set_xlim([0.0, 1.0])
                ax_roc.set_ylim([0.0, 1.05])
                ax_roc.set_xlabel("False Positive Rate")
                ax_roc.set_ylabel("True Positive Rate")
                ax_roc.set_title("ROC Curve - TFIDF + XGBoost + none")
                ax_roc.legend(loc="lower right")
                plt.tight_layout()
                plt.savefig("roc_TFIDF_XGBoost_none.png", dpi=300, bbox_inches="tight")
                plt.close(fig_roc)
                print("Saved ROC curve to roc_TFIDF_XGBoost_none.png", flush=True)
            else:
                print("Skipping ROC curve: y_test is not binary.", flush=True)
        filename = f"new_{feature_name}_{model_name}_{sampler_name}.pt".replace(" ", "")
        joblib.dump(pipe, filename)
        print(f"Saved model to {filename}", flush=True)

        results.append(
            {
                "features": feature_name,
                "model": model_name,
                "sampler": sampler_name,
                "accuracy": acc,
                "f1_macro": f1_macro,
                "filename": filename,
            }
        )

        # Update global best if needed
        if f1_macro > best_overall["f1"]:
            best_overall = {
                "f1": f1_macro,
                "pipeline": pipe,
                "features": feature_name,
                "model": model_name,
                "sampler": sampler_name,
            }

    return results, best_overall

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=str,
        default="archive",
        help="Root directory containing the 8 subfolders with JSON files.",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=50000,
        help="Max number of TF-IDF features.",
    )
    args = parser.parse_args()

    objs = load_all_json(args.data_root, max_rows_per_file=200_000)

    texts = []
    labels = []

    for obj in objs:
        if "class" not in obj or "reviewText" not in obj:
            continue

        review = obj.get("reviewText", "") or ""
        summary = obj.get("summary", "") or ""
        text = (str(review) + " " + str(summary)).strip()

        try:
            label = int(float(obj["class"]))
        except Exception:
            continue  # skip weird labels

        texts.append(text)
        labels.append(label)

    texts = np.array(texts, dtype=object)
    y = np.array(labels, dtype=int)

    print(f"\nKept {len(texts)} usable rows after filtering.", flush=True)

    TARGET_PER_CLASS = 100_000
    rng = np.random.RandomState(42)

    idx_real = np.where(y == 0)[0]
    idx_fake = np.where(y == 1)[0]

    n_real = len(idx_real)
    n_fake = len(idx_fake)
    print(f"Before balance: real={n_real}, fake={n_fake}", flush=True)

    n_per_class = min(TARGET_PER_CLASS, n_real, n_fake)

    if n_per_class == 0:
        raise RuntimeError("One of the classes has zero samples; cannot balance.")

    sel_real = rng.choice(idx_real, size=n_per_class, replace=False)
    sel_fake = rng.choice(idx_fake, size=n_per_class, replace=False)

    sel_idx = np.concatenate([sel_real, sel_fake])
    rng.shuffle(sel_idx)

    texts = texts[sel_idx]
    y = y[sel_idx]

    print(f"After balance: real={np.sum(y == 0)}, fake={np.sum(y == 1)}", flush=True)
    print(f"Total used for modeling: {len(y)}", flush=True)

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        texts,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print("\nFitting TF-IDF vectorizer...", flush=True)
    tfidf = TfidfVectorizer(
        max_features=args.max_features,
        ngram_range=(1, 2),   # unigrams + bigrams
        lowercase=True,
        token_pattern=r"\b\w+\b",
    )
    X_train = tfidf.fit_transform(X_train_text)
    X_test = tfidf.transform(X_test_text)

    joblib.dump(tfidf, "new_tfidf_vectorizer.pt")
    print("Saved TF-IDF vectorizer to new_tfidf_vectorizer.pt", flush=True)

    all_results, best_overall = run_experiments(
        X_train, X_test, y_train, y_test, "TFIDF"
    )

    # 5. Save best overall model as 7th .pt
    if best_overall["pipeline"] is not None:
        best_filename = (
            f"new_BEST_{best_overall['features']}_{best_overall['model']}_"
            f"new_{best_overall['sampler']}.pt"
        ).replace(" ", "")
        joblib.dump(best_overall["pipeline"], best_filename)
        print(
            f"\nSaved BEST overall model to {best_filename} "
            f"(model={best_overall['model']}, "
            f"sampler={best_overall['sampler']}, "
            f"Macro F1={best_overall['f1']:.4f})"
        )

    # 6. Text summary, sorted by macro F1
    print("\nSummary (sorted by macro F1)", flush=True)
    all_results_sorted = sorted(all_results, key=lambda r: r["f1_macro"], reverse=True)
    for r in all_results_sorted:
        print(
            f"{r['features']:5s} | {r['model']:12s} | {r['sampler']:16s} "
            f"| Acc: {r['accuracy']:.4f} | Macro F1: {r['f1_macro']:.4f} "
            f"| file: {r['filename']}",
            flush=True,
        )


if __name__ == "__main__":
    main()

