import os
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import json
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplayl

# app/app_streamlit.py
import os, sys
# Thêm thư mục gốc project vào sys.path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.evaluate import evaluate_all

# ===============================
# Config UI
# ===============================
st.set_page_config(page_title="Vietnamese Sentiment Demo",
                   page_icon="💬", layout="centered")

st.title("💬 Vietnamese Sentiment Demo")
st.caption("TF-IDF + Linear/Logistic model | Streamlit demo")

MODEL_PATH = os.getenv("MODEL_PATH", "models/sentiment_pipeline.joblib")


# ===============================
# Helpers
# ===============================
@st.cache_resource(show_spinner=True)
def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Không tìm thấy model tại: {model_path}. "
            f"Hãy chắc chắn bạn đã train và lưu pipeline vào đường dẫn này."
        )
    model = joblib.load(model_path)
    return model


def predict_with_prob(model, texts):
    """
    Trả về (labels, probs) cho list[str] texts.
    - Nếu model có predict_proba: dùng xác suất lớp positive (hoặc lớp 1).
    - Nếu không: cố gắng dùng decision_function, chuẩn hóa về [0,1].
    """
    labels = model.predict(texts)

    # Thử lấy xác suất
    prob = None
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(texts)
            # Nếu là bài toán nhị phân -> lấy cột xác suất lớp "positive"/"1"
            if proba.shape[1] == 2:
                prob = np.max(proba, axis=1)
            else:
                # đa lớp -> lấy max
                prob = np.max(proba, axis=1)
        except Exception:
            prob = None

    # Fallback: decision_function -> scale về [0,1]
    if prob is None and hasattr(model, "decision_function"):
        try:
            scores = model.decision_function(texts)
            # binary: scores shape (n,)
            if scores.ndim == 1:
                # sigmoid-like scaling
                prob = 1 / (1 + np.exp(-scores))
                prob = np.maximum(prob, 1 - prob)  # lấy độ tin cậy lớn hơn giữa 2 lớp
            else:
                # multi-class: softmax
                e = np.exp(scores - scores.max(axis=1, keepdims=True))
                sm = e / e.sum(axis=1, keepdims=True)
                prob = np.max(sm, axis=1)
        except Exception:
            prob = None

    return labels, prob


# ===============================
# Load model
# ===============================
with st.spinner("Đang tải mô hình..."):
    model = load_model(MODEL_PATH)
st.success("Đã tải mô hình ✅")


# ===============================
# Single input
# ===============================
st.subheader("Dự đoán cho một câu")
default_examples = [
    "Sản phẩm rất tốt, giao hàng nhanh, sẽ ủng hộ tiếp.",
    "Hàng kém chất lượng, thất vọng vô cùng.",
    "Ổn trong tầm giá nhưng đóng gói hơi ẩu.",
]
example = st.selectbox("Ví dụ nhanh", ["(tự nhập)…"] + default_examples, index=0)
text = st.text_area("Nhập câu tiếng Việt cần phân loại:", 
                    "" if example == "(tự nhập)…" else example, height=120)

if st.button("Phân tích", type="primary", use_container_width=True):
    if not text.strip():
        st.warning("Vui lòng nhập câu!")
    else:
        label, prob = predict_with_prob(model, [text])
        label = label[0]
        conf  = None if prob is None else float(prob[0])

        # Mapping hiển thị (tuỳ vào nhãn bạn đã train: 'positive'/'negative' hoặc 0/1)
        show_label = str(label)
        if show_label.lower() in {"1", "1.0", "pos", "positive"}:
            emoji = "👍"
        elif show_label.lower() in {"0", "0.0", "neg", "negative"}:
            emoji = "👎"
        else:
            emoji = "🏷️"

        st.markdown(f"**Kết quả:** {emoji} `{show_label}`")
        if conf is not None:
            st.progress(conf)
            st.caption(f"Độ tin cậy (ước lượng): **{conf:.2%}**")


# ===============================
# Batch (CSV)
# ===============================
st.subheader("Dự đoán hàng loạt (CSV)")
st.caption("Upload file CSV có cột **text**")
up = st.file_uploader("Chọn file CSV", type=["csv"])

if up is not None:
    try:
        df = pd.read_csv(up)
        if "Comment" not in df.columns:
            st.error("Không tìm thấy cột 'text' trong file CSV.")
        else:
            labels, probs = predict_with_prob(model, df["Comment"].astype(str).tolist())
            df_out = df.copy()
            df_out["pred_label"] = labels
            if probs is not None:
                df_out["pred_confidence"] = np.array(probs)

            st.dataframe(df_out.head(20), use_container_width=True)

            # Cho phép tải về
            csv_bytes = df_out.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Tải kết quả CSV",
                data=csv_bytes,
                file_name="predictions.csv",
                mime="text/csv",
                use_container_width=True
            )
    except Exception as e:
        st.error(f"Lỗi đọc file: {e}")

# ... (phần đầu load Streamlit, joblib, và hàm load/ dự đoán như trước)


# Tabs
tab_pred, tab_eval = st.tabs(["🔎 Dự đoán", "📈 Đánh giá mô hình"])

with tab_pred:
    st.subheader("Dự đoán cho một câu")
    # (giữ nguyên phần single input & batch CSV bạn đã có ở phiên bản trước)
    # ...

with tab_eval:
    st.subheader("Chạy đánh giá trên test set")
    st.caption("Sử dụng file: `data/processed/test.csv`. Sẽ tự tìm các mô hình có sẵn trong thư mục `models/`.")

    run_eval = st.button("Chạy đánh giá tất cả mô hình", type="primary", use_container_width=True)
    if run_eval:
        with st.spinner("Đang đánh giá..."):
            results = evaluate_all(save_json_path=None)
        if not results:
            st.warning("Không tìm thấy mô hình nào trong thư mục `models/`.")
        else:
            # Hiển thị bảng tổng quan
            rows = []
            for name, res in results.items():
                if "error" in res:
                    rows.append({"model": name, "status": f"❌ {res['error']}"})
                    continue
                rows.append({
                    "model": name,
                    "accuracy": round(res["accuracy"], 4),
                    "precision_macro": round(res["precision_macro"], 4),
                    "recall_macro": round(res["recall_macro"], 4),
                    "f1_macro": round(res["f1_macro"], 4),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

            # Chọn model để xem chi tiết
            ok_models = [k for k,v in results.items() if "error" not in v]
            picked = st.selectbox("Chọn mô hình để xem chi tiết", ok_models) if ok_models else None

            if picked:
                res = results[picked]
                st.markdown(f"**{picked}** — path: `{res['path']}`")
                st.write(f"- Accuracy: **{res['accuracy']:.4f}**")
                st.write(f"- F1-macro: **{res['f1_macro']:.4f}**")
                st.write(f"- Precision-macro: **{res['precision_macro']:.4f}**, Recall-macro: **{res['recall_macro']:.4f}**")

                # Confusion matrix
                cm = np.array(res["confusion_matrix"])
                classes = res["classes"]

                fig, ax = plt.subplots(figsize=(4.5, 4.5))
                disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
                disp.plot(ax=ax, cmap="Blues", colorbar=False)
                ax.set_title("Confusion Matrix")
                st.pyplot(fig)

                # Classification report (text)
                with st.expander("📄 Classification Report"):
                    st.code(res["classification_report"])
