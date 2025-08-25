# src/evaluate.py
import os
import json
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)
import joblib

TEST_CSV = "data/processed/test.csv"

# Nếu sau này bạn đổi tên cột, chỉnh fallback ở đây
TEXT_COL_FALLBACKS = ["Comment", "clean_text", "text"]
LABEL_COL_FALLBACKS = ["Rating", "label"]


def _load_test() -> Tuple[List[str], List[str], pd.DataFrame, str, str]:
    """Đọc test CSV và tự tìm cột text/label phù hợp."""
    df = pd.read_csv(TEST_CSV)

    text_col = None
    for c in TEXT_COL_FALLBACKS:
        if c in df.columns:
            text_col = c
            break
    if text_col is None:
        raise ValueError(f"Không tìm thấy cột văn bản trong {TEXT_COL_FALLBACKS} ở {TEST_CSV}")

    label_col = None
    for c in LABEL_COL_FALLBACKS:
        if c in df.columns:
            label_col = c
            break
    if label_col is None:
        raise ValueError(f"Không tìm thấy cột nhãn trong {LABEL_COL_FALLBACKS} ở {TEST_CSV}")

    # Ép sang str cho chắc
    X = df[text_col].astype(str).tolist()
    y = df[label_col].astype(str).tolist()
    return X, y, df, text_col, label_col


def eval_sklearn(model_path: str, name: str) -> Dict:
    """Đánh giá model sklearn (.joblib) trên test set."""
    model = joblib.load(model_path)
    X, y, _, _, _ = _load_test()
    yhat = model.predict(X)

    # Tính metrics
    acc = float(accuracy_score(y, yhat))
    p = float(precision_score(y, yhat, average="macro", zero_division=0))
    r = float(recall_score(y, yhat, average="macro", zero_division=0))
    f1 = float(f1_score(y, yhat, average="macro"))

    # Đảm bảo thứ tự nhãn nhất quán
    classes = sorted(list(set(y)))
    cm = confusion_matrix(y, yhat, labels=classes).tolist()
    report = classification_report(y, yhat, zero_division=0, labels=classes, target_names=classes)

    return {
        "model_name": name,
        "type": "sklearn",
        "path": model_path,
        "accuracy": acc,
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f1,
        "confusion_matrix": cm,
        "classes": classes,
        "classification_report": report,
    }


def evaluate_all(save_json_path: str = None) -> Dict[str, Dict]:
    """Chạy đánh giá cho các mô hình có sẵn trong thư mục models/."""
    results: Dict[str, Dict] = {}

    candidates = [
        ("models/sentiment_pipeline.joblib", "Logistic+TFIDF"),
        ("models/sentiment_cnb.joblib", "ComplementNB+TFIDF"),
        # Nếu sau này có thêm transformer thì thêm ở đây
    ]

    for path, name in candidates:
        if not os.path.exists(path):
            continue
        try:
            results[name] = eval_sklearn(path, name)
        except Exception as e:
            results[name] = {"error": str(e), "path": path}

    if save_json_path:
        with open(save_json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    return results


if __name__ == "__main__":
    out = evaluate_all(save_json_path="models/eval_results.json")
    print(json.dumps(out, ensure_ascii=False, indent=2))
