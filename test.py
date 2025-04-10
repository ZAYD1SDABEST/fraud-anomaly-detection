import pandas as pd
#print("Imported pandas", flush=True)
import re
#print("Imported re", flush=True)
import numpy as np
#print("Imported numpy", flush=True)
from textblob import TextBlob
#print("Imported textblob", flush=True)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, classification_report
#print("Imported sklearn", flush=True)
from scipy.sparse import hstack
#print("Import scipy", flush=True)
import xgboost as xgb
#print("Imported xgboost", flush=True)
import matplotlib.pyplot as plt
#print("Imported matplotlib", flush=True)

print("Imported everything.\n", flush=True)

df = pd.read_json("Datasets/Cell_Phones_and_Accessories.json", lines=True)
print("data json read. \n", flush=True)

print("Dataset Shape:", df.shape, flush=True)

print("\n", df.dtypes, flush=True)

print("\nMissing values:\n\n", df.isnull().sum(), flush=True)

missing_values = (df.isnull().mean() * 100).round(2)
print("\nMissing values (%):\n", missing_values[missing_values > 0], flush=True)

df['reviewTextLength'] = df['reviewText'].apply(len)

temp = df[['reviewText', 'reviewTextLength']]
# df = df[['reviewText', 'summary', 'class']].dropna()
print("\nData head\n", temp.head(), flush=True)

