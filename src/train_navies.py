# src/train_cnb.py
import os, joblib, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

TRAIN = "data/processed/train.csv"
TEST  = "data/processed/test.csv"
train_df = pd.read_csv(TRAIN)
test_df  = pd.read_csv(TEST)

Xtr, ytr = train_df["Comment"].astype(str), train_df["Rating"].astype(str)
Xte, yte = train_df["Comment"].astype(str), train_df["Rating"].astype(str)

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1,2),
        max_features=20000,
        min_df=2
    )),
    ("clf", ComplementNB())  # tốt hơn MultinomialNB khi mất cân bằng
])

pipe.fit(Xtr, ytr)
pred = pipe.predict(Xte)

print("\n=== Classification report (test) ===")
print(classification_report(yte, pred, digits=4))
print("\n=== Confusion matrix (test) ===")
print(confusion_matrix(yte, pred))

os.makedirs("models", exist_ok=True)
joblib.dump(pipe, "models/sentiment_cnb.joblib")
print("\n✅ Saved: models/sentiment_cnb.joblib")