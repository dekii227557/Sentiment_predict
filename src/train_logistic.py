
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import joblib

# 1) Load data đã chia
train_path = "data/processed/train.csv"
test_path  = "data/processed/test.csv"
train_df = pd.read_csv(train_path)
test_df  = pd.read_csv(test_path)



X_train, y_train = train_df["Comment"].astype(str), train_df["Rating"].astype(str)
X_test,  y_test  = train_df["Comment"].astype(str), train_df["Rating"].astype(str)

# 2) Pipeline: TF-IDF -> Logistic Regression
pipe = Pipeline([
    ("tfidf", TfidfVectorizer(
        # dữ liệu đã tách từ (học_sinh, giao_hàng, ...), nên tokenizer=None,
        # tách theo khoảng trắng là đủ:
        analyzer="word",
        ngram_range=(1, 2),           # unigram + bigram
        max_features=20000,           # giới hạn vocab
        min_df=2,                     # loại từ quá hiếm
        max_df = 0.95,
        sublinear_tf = True,
    )),
    ("clf", LogisticRegression(
        solver="saga",                # tốt cho dữ liệu sparse lớn
        max_iter=2000,
        class_weight="balanced",      # xử lý lệch lớp nếu có
        n_jobs=-1
    ))
])

# 3) (Tùy chọn) GridSearch nhỏ để tinh chỉnh
param_grid = {
    "tfidf__max_features": [15000, 20000],
    "tfidf__ngram_range": [(1,1), (1,2)],
    "clf__C": [0.5, 1.0, 2.0],
}
gs = GridSearchCV(
    pipe, param_grid=param_grid,
    scoring="f1_macro", cv=3, n_jobs=-1, verbose=1
)
gs.fit(X_train, y_train)

print("Best params:", gs.best_params_)
model = gs.best_estimator_

# 4) Đánh giá trên test
y_pred = model.predict(X_test)
print("\n=== Classification report (test) ===")
print(classification_report(y_test, y_pred, digits=4))
print("\n=== Confusion matrix (test) ===")
print(confusion_matrix(y_test, y_pred))

# 5) Lưu model & vectorizer
os.makedirs("models", exist_ok=True)
# Lưu cả pipeline (gồm tfidf + clf)
joblib.dump(model, "models/sentiment_pipeline.joblib")
print("\n✅ Saved: models/sentiment_pipeline.joblib")
