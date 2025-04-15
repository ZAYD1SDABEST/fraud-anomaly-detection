import pandas as pd
print("Imported pandas", flush=True)
import re
print("Imported re", flush=True)
import numpy as np
print("Imported numpy", flush=True)
from textblob import TextBlob
print("Imported textblob", flush=True)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, classification_report, confusion_matrix, ConfusionMatrixDisplay
print("Imported sklearn", flush=True)
from scipy.sparse import hstack
print("Import scipy", flush=True)
import xgboost as xgb
print("Imported xgboost", flush=True)
import matplotlib.pyplot as plt
print("Imported matplotlib", flush=True)

print("Imported everything.", flush=True)

# Load and clean data
data = pd.read_json("Cell_Phones_and_Accessories.json", lines=True)
print("data json read.", flush=True)
data = data[['reviewText', 'summary', 'class']].dropna()
print("Data head\n", data.head(), flush=True)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

data['cleaned_text'] = data['reviewText'].apply(clean_text) + ' ' + data['summary'].apply(clean_text)
print("data cleaned", flush=True)

data['num_words'] = data['reviewText'].apply(lambda x: len(x.split()))
data['num_sentences'] = data['reviewText'].apply(lambda x: len(x.split('.')))
data['sentiment'] = data['reviewText'].apply(lambda x: TextBlob(x).sentiment.polarity)

# TF-IDF vectorization
tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words='english',
    ngram_range=(1, 2),
    min_df=5,
    sublinear_tf=True
)

X_text = tfidf_vectorizer.fit_transform(data['cleaned_text'])
print("tfidf vectorized", flush=True)

# Combine features
X_features = hstack([
    X_text,
    np.array(data['num_words']).reshape(-1, 1).astype(np.float32),
    np.array(data['num_sentences']).reshape(-1, 1).astype(np.float32),
    np.array(data['sentiment']).reshape(-1, 1).astype(np.float32)
])
print("Vectorizing done. Now combining features", flush=True)

y = data['class']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_features, y, test_size=0.2, random_state=42, shuffle=True)
print("Train test split", flush=True)

# XGBoost model
print("xgb model being created...", flush=True)
print("scale_pos_weight", flush=True)
xgb_model = xgb.XGBClassifier(
    scale_pos_weight=len(y_train) / sum(y_train == 0),
    random_state=42,
    n_jobs=-1
)
print(len(y_train)/sum(y_train==1), flush=True)
xgb_model.fit(X_train, y_train)
print("xgb model created and fitted", flush=True)

# ROC Curve
y_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_proba_xgb)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.title('ROC Curve - XGBoost Model')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig("roc_curve.png")
print("ROC curve saved as roc_curve.png", flush=True)

# Evaluate and generate confusion matrix for each threshold
thresholds = [i / 100 for i in range(10, 90)]
best_thresh = 0
best_f1 = 0

for t in thresholds:
    preds = (y_proba_xgb >= t).astype(int)
    f1 = f1_score(y_test, preds, pos_label=0)
    cm = confusion_matrix(y_test, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fraud (0)", "Real (1)"])
    plt.figure(figsize=(6, 6))
    disp.plot(cmap="Purples", values_format='d')
    plt.title(f"Confusion Matrix - Threshold {t:.2f}")
    plt.tight_layout()
    filename = f"confusion_matrix_thresh_{t:.2f}.png"
    plt.savefig(filename)
    print(f"Saved {filename}", flush=True)
    if f1 > best_f1:
        best_f1 = f1
        best_thresh = t

print(f"\nBest Threshold: {best_thresh:.2f} with F1 Score: {best_f1:.4f}", flush=True)

# Save the F1-vs-threshold plot
f1_scores = []
for t in thresholds:
    preds = (y_proba_xgb >= t).astype(int)
    f1_scores.append(f1_score(y_test, preds, pos_label=0))

plt.figure()
plt.plot(thresholds, f1_scores, marker='o')
plt.xlabel("Threshold")
plt.ylabel("F1 Score (Class 0)")
plt.title("F1 Score vs Threshold")
plt.grid(True)
plt.tight_layout()
plt.savefig("f1_vs_threshold.png")
print("F1 vs Threshold plot saved as f1_vs_threshold.png", flush=True)
