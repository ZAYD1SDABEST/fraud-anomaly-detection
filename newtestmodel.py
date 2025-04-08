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
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, classification_report
print("Imported sklearn", flush=True)
from scipy.sparse import hstack
print("Import scipy", flush=True)
import xgboost as xgb
print("Imported xgboost", flush=True)
import matplotlib.pyplot as plt
print("Imported matplotlib", flush=True)

print("Imported everything.", flush=True)
data = pd.read_json("Cell_Phones_and_Accessories.json", lines=True)
print("data json read. ", flush=True)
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

tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words='english',
    ngram_range=(1, 2),
    min_df=5,
    sublinear_tf=True
)

X_text = tfidf_vectorizer.fit_transform(data['cleaned_text'])
print("tfidf being run", flush=True)
X_features = hstack([
    X_text,
    np.array(data['num_words']).reshape(-1, 1).astype(np.float32),
    np.array(data['num_sentences']).reshape(-1, 1).astype(np.float32),
    np.array(data['sentiment']).reshape(-1, 1).astype(np.float32)
])
print("Vectorizing done. Now combining features", flush=True)
y = data['class']

X_train, X_test, y_train, y_test = train_test_split(X_features, y, test_size=0.2, random_state=42, shuffle=True)
print("Train test split", flush=True)
rf_model = RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1)
print("rf model created", flush=True)
rf_model.fit(X_train, y_train, n_jobs=-1)
print("rf model fitted", flush=True)

xgb_model = xgb.XGBClassifier(scale_pos_weight=len(y_train) / sum(y_train == 0), random_state=42, n_jobs=-1)
xgb_model.fit(X_train, y_train)
print("xgb model created and fitted", flush=True)
ensemble_model = VotingClassifier(
    estimators=[
        ('rf', rf_model),
        ('xgb', xgb_model)
    ],
    voting='soft',
    n_jobs=-1
)

ensemble_model.fit(X_train, y_train,n_jobs=-1)
print("ensemble model created and fitted", flush=True)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rf_cv_scores = cross_val_score(rf_model, X_train, y_train, cv=skf, scoring='f1', n_jobs=-1)
xgb_cv_scores = cross_val_score(xgb_model, X_train, y_train, cv=skf, scoring='f1', n_jobs=-1)
ensemble_cv_scores = cross_val_score(ensemble_model, X_train, y_train, cv=skf, scoring='f1', n_jobs=-1)
print("Cross val scores done", flush=True)
print(f"Random Forest Average F1 Score: {np.mean(rf_cv_scores):.4f}", flush=True)
print(f"XGBoost Average F1 Score: {np.mean(xgb_cv_scores):.4f}", flush=True)
print(f"Ensemble Model Average F1 Score: {np.mean(ensemble_cv_scores):.4f}", flush=True)

# ROC Curve for Ensemble Model
y_proba_ensemble = ensemble_model.predict_proba(X_test)[:, 1]

fpr, tpr, _ = roc_curve(y_test, y_proba_ensemble)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.title('ROC Curve - Ensemble Model')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.show()

y_pred = ensemble_model.predict(X_test)
print("Classification Report:\n", classification_report(y_test, y_pred))

data_test = data.iloc[y_test.index].copy()
data_test['Predicted'] = y_pred
data_test['Confidence'] = y_proba_ensemble

print("Sample Correct Predictions:")
correct_preds = data_test[data_test['class'] == data_test['Predicted']].sample(5, random_state=42)
print(correct_preds[['reviewText', 'class', 'Predicted', 'Confidence']])

print("\nSample Misclassified Reviews (Errors):**")
misclassified = data_test[data_test['class'] != data_test['Predicted']].sample(5, random_state=42)
print(misclassified[['reviewText', 'class', 'Predicted', 'Confidence']])
