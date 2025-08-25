# Vietnamese Sentiment Analysis (TF-IDF + Linear Models)

Dự án phân loại cảm xúc tiếng Việt (nhị phân) cho review/nhận xét, sử dụng pipeline TF‑IDF và các mô hình tuyến tính (Logistic Regression, Complement Naive Bayes). Có sẵn demo giao diện Streamlit để dự đoán một câu hoặc hàng loạt từ CSV, và script đánh giá mô hình.

## Cấu trúc thư mục

```
Sentiment_predict/
├── app/
│   └── app_streamlit.py        # Ứng dụng Streamlit demo
├── data/
│   ├── raw/                    # Dữ liệu gốc (train/test ban đầu, stopwords)
│   └── processed/              # train.csv, test.csv đã chia cột Comment/Rating
├── models/
│   ├── sentiment_pipeline.joblib  # Pipeline TF-IDF + LogisticRegression (nếu đã train)
│   ├── sentiment_cnb.joblib       # Pipeline TF-IDF + ComplementNB (nếu đã train)
│   └── eval_results.json          # Kết quả đánh giá (tự sinh bởi evaluate.py)
├── notebooks/
│   └── 01_data_prep.ipynb       # Khảo sát/tiền xử lý dữ liệu (tuỳ chọn)
├── src/
│   ├── preprocess.py            # Hàm tiền xử lý (placeholder hiện trả về nguyên văn)
│   ├── train_logistic.py        # Train TF-IDF + LogisticRegression (kèm GridSearch nhỏ)
│   ├── train_navies.py          # Train TF-IDF + ComplementNB
│   ├── evaluate.py              # Đánh giá các mô hình trong models/
│   └── infer.py                 # (placeholder)
├── requirements.txt
└── README.md
```

## Yêu cầu môi trường

- Python 3.9+ (khuyến nghị)
- Cài đặt thư viện:

```bash
pip install -r requirements.txt
```

Ghi chú: `requirements.txt` hiện bao gồm cả các thư viện cho transformer (torch, transformers, datasets, evaluate) để tiện mở rộng, dù code hiện tại chủ yếu dùng scikit‑learn.

## Dữ liệu

- Dữ liệu đã được chuẩn hoá tại `data/processed/train.csv` và `data/processed/test.csv`.
- Cột văn bản: `Comment`
- Cột nhãn: `Rating` (dạng chuỗi "0.0"/"1.0" hoặc tương tự)

Bạn có thể thay đổi tên cột, nhưng nhớ cập nhật trong mã nếu cần. File `src/evaluate.py` có fallback để tự tìm cột văn bản và nhãn phổ biến: `Comment`/`clean_text`/`text` và `Rating`/`label`.

## Train mô hình

1) Logistic Regression (có GridSearch nhỏ):

```bash
python -m src.train_logistic
```

- Đọc `data/processed/train.csv` và `test.csv`
- Pipeline: `TfidfVectorizer` (1-2 gram) -> `LogisticRegression` (solver="saga", class_weight="balanced")
- Tinh chỉnh nhanh các tham số TF-IDF và C bằng `GridSearchCV`
- Lưu pipeline tốt nhất vào `models/sentiment_pipeline.joblib`

2) Complement Naive Bayes:

```bash
python -m src.train_navies
```

- Pipeline: `TfidfVectorizer` (1-2 gram) -> `ComplementNB`
- Lưu vào `models/sentiment_cnb.joblib`

Lưu ý: Trong hai script train hiện tại, phần đánh giá đang dùng nhầm tập train cho cả train/test. Bạn nên sửa `X_test, y_test`/`Xte, yte` để đọc từ `test_df` nếu muốn đánh giá đúng trên test.

## Đánh giá mô hình

Chạy đánh giá toàn bộ mô hình có trong thư mục `models/`:

```bash
python -m src.evaluate
```

- Mặc định đọc test từ `data/processed/test.csv`
- Tự tìm và đánh giá các file:
  - `models/sentiment_pipeline.joblib` (Logistic+TFIDF)
  - `models/sentiment_cnb.joblib` (ComplementNB+TFIDF)
- Ghi kết quả (nếu chạy như script) ra `models/eval_results.json`

Kết quả tham khảo (từ `models/eval_results.json` hiện có):

- Logistic+TFIDF: accuracy 0.8766, f1_macro 0.8426
- ComplementNB+TFIDF: accuracy 0.8739, f1_macro 0.8168

Chi tiết gồm: accuracy, precision_macro, recall_macro, f1_macro, confusion matrix, classification report.

## Chạy ứng dụng Streamlit

```bash
streamlit run app/app_streamlit.py
```

- Ứng dụng sẽ tải mô hình từ biến môi trường `MODEL_PATH` hoặc mặc định `models/sentiment_pipeline.joblib`.
- Tab "Dự đoán":
  - Nhập một câu tiếng Việt hoặc dùng ví dụ có sẵn, hiển thị nhãn và độ tin cậy (ước lượng từ predict_proba/decision_function).
  - Upload CSV: cần cột `Comment`. Ứng dụng sẽ thêm `pred_label` và (nếu có) `pred_confidence`, cho phép tải về.
- Tab "Đánh giá mô hình":
  - Nhấn nút để chạy đánh giá tất cả mô hình hiện có trong `models/` trên `data/processed/test.csv`.
  - Xem bảng tổng quan, chọn mô hình để hiển thị confusion matrix và classification report.

## Gợi ý mở rộng

- Cải thiện `src/preprocess.py` (tokenize, chuẩn hoá, stopwords…); cập nhật `TfidfVectorizer` để dùng tokenizer phù hợp.
- Sửa việc dùng nhầm tập test trong hai script train nhằm đánh giá đúng trên test.
- Thử nghiệm thêm mô hình tuyến tính khác (Linear SVM), hoặc mô hình transformer (PhoBERT, vi-bert) với pipeline HuggingFace.
- Bổ sung unit tests và CI cho quy trình train/eval.

## Bản quyền

Phát hành theo giấy phép trong `LICENSE`.
