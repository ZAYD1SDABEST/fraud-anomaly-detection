import pandas as pd
import numpy as np
import re
from textblob import TextBlob
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack
import xgboost as xgb
import os

print("Loaded all libraries", flush=True)

# Load and clean data
data = pd.read_json("Cell_Phones_and_Accessories.json", lines=True)
data = data[['reviewText', 'summary', 'class']].dropna()

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

data['cleaned_text'] = data['reviewText'].apply(clean_text) + ' ' + data['summary'].apply(clean_text)
data['tokenized'] = data['cleaned_text'].apply(lambda x: x.split())
data['num_words'] = data['reviewText'].apply(lambda x: len(x.split()))
data['num_sentences'] = data['reviewText'].apply(lambda x: len(x.split('.')))
data['sentiment'] = data['reviewText'].apply(lambda x: TextBlob(x).sentiment.polarity)

print("Data cleaned and tokenized", flush=True)

# Load GloVe vectors
glove_path = "glove.6B.100d.txt"  # Make sure this is in the current directory
glove_dim = 100
glove_vectors = {}

if not os.path.exists(glove_path):
    raise FileNotFoundError("🔴 GloVe file not found. Please place 'glove.6B.100d.txt' in your working directory.")

print("📥 Loading GloVe vectors...", flush=True)
with open(glove_path, encoding='utf-8') as f:
    for line in f:
        values = line.split()
        word = values[0]
        vector = np.asarray(values[1:], dtype='float32')
        glove_vectors[word] = vector
print("GloVe vectors loaded", flush=True)

# Function to average GloVe vectors
def get_glove_vector(tokens, embeddings, size):
    vec = np.zeros(size)
    count = 0
    for word in tokens:
        if word in embeddings:
            vec += embeddings[word]
            count += 1
    return vec / count if count > 0 else vec

X_glove = np.array([get_glove_vector(tokens, glove_vectors, glove_dim) for tokens in data['tokenized']])

# Combine with handcrafted features
extra_feats = data[['num_words', 'num_sentences', 'sentiment']].values
scaler = StandardScaler()
extra_feats_scaled = scaler.fit_transform(extra_feats)
X = np.hstack((X_glove, extra_feats_scaled))
y = data['class']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)

# Model
xgb_model = xgb.XGBClassifier(scale_pos_weight=len(y_train)/sum(y_train == 0), random_state=42, n_jobs=-1)
xgb_model.fit(X_train, y_train)

# ROC
y_proba = xgb_model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC AUC = {roc_auc:.2f}')
plt.plot([0, 1], [0, 1], 'k--')
plt.title("ROC Curve - GloVe")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve_glove.png")
print("Saved roc_curve_glove.png", flush=True)

# Threshold sweep
thresholds = [i / 100 for i in range(10, 90)]
best_thresh = 0
best_f1 = 0
f1_scores = []

for t in thresholds:
    preds = (y_proba >= t).astype(int)
    f1 = f1_score(y_test, preds, pos_label=0)
    f1_scores.append(f1)
    if f1 > best_f1:
        best_f1 = f1
        best_thresh = t
    cm = confusion_matrix(y_test, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fraud (0)", "Real (1)"])
    plt.figure(figsize=(6, 6))
    disp.plot(cmap="Oranges", values_format='d')
    plt.title(f"Confusion Matrix - GloVe Threshold {t:.2f}")
    plt.tight_layout()
    plt.savefig(f"confusion_matrix_glove_{t:.2f}.png")

# F1 vs Threshold
plt.figure()
plt.plot(thresholds, f1_scores, marker='o')
plt.xlabel("Threshold")
plt.ylabel("F1 Score (Class 0)")
plt.title("F1 Score vs Threshold - GloVe")
plt.grid(True)
plt.tight_layout()
plt.savefig("f1_vs_threshold_glove.png")

print(f"\nBest Threshold: {best_thresh:.2f} with F1 Score: {best_f1:.4f}", flush=True)
print("GloVe-based pipeline completed.", flush=True)
