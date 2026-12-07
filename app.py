import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import db
import groq_helper
from models import CLASSIFICATION_MODELS, DATASETS, REGRESSION_MODELS, load_dataset

st.set_page_config(page_title="ML Playground", layout="wide")
st.title("ML Playground")

# ---------- Sidebar ----------
with st.sidebar:
    jenis = st.radio("Jenis", ["Regresi", "Klasifikasi"])
    dataset = st.selectbox("Dataset", DATASETS[jenis])
    model_dict = REGRESSION_MODELS if jenis == "Regresi" else CLASSIFICATION_MODELS
    model_name = st.selectbox("Model", list(model_dict))
    test_size = st.slider("Test size", 0.1, 0.5, 0.2, 0.05)
    random_state = int(st.number_input("Random state", 0, 10_000, 42, step=1))
    train = st.button("Train", type="primary", width="stretch")

    st.divider()
    if db.ping():
        st.success("MongoDB: terhubung")
    else:
        st.error("MongoDB: gagal terhubung")


@st.cache_data
def get_data(nama):
    return load_dataset(nama)


# ---------- Train ----------
if train:
    try:
        X, y, target_names = get_data(dataset)
    except Exception as e:
        st.error(f"Gagal memuat dataset **{dataset}**: {e}")
        st.stop()

    # Gabungkan data terbaru dari MongoDB jika ada
    mongo_rows_used = 0
    try:
        df_up = db.load_uploads(dataset)
        if not df_up.empty:
            fitur_cols = list(X.columns)
            df_up_clean = df_up[fitur_cols + ["target"]].dropna()
            if not df_up_clean.empty:
                X = pd.concat([X, df_up_clean[fitur_cols]], ignore_index=True)
                y = pd.concat([y, df_up_clean["target"]], ignore_index=True)
                mongo_rows_used = len(df_up_clean)
    except Exception:
        pass

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state,
        stratify=y if jenis == "Klasifikasi" else None,
    )
    est = model_dict[model_name]()
    if "random_state" in est.get_params():
        est.set_params(random_state=random_state)
    model = make_pipeline(StandardScaler(), est).fit(X_train, y_train)
    y_pred = model.predict(X_test)

    if jenis == "Regresi":
        metrics_dict = {
            "MAE": round(float(mean_absolute_error(y_test, y_pred)), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
            "R2": round(float(r2_score(y_test, y_pred)), 4),
        }
    else:
        metrics_dict = {
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "F1": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        }

    try:
        if db.ping():
            db.insert_experiment(
                jenis, dataset, model_name,
                {"test_size": test_size, "random_state": random_state, "mongo_rows": mongo_rows_used},
                metrics_dict,
                source="ml_playground",
            )
    except Exception:
        pass

    st.session_state["result"] = {
        "jenis": jenis, "dataset": dataset, "model_name": model_name,
        "model": model, "X_cols": list(X.columns), "X_means": X.mean(numeric_only=True).to_dict(),
        "X_test": X_test, "y_test": y_test,
        "y_pred": y_pred, "target_names": target_names,
        "metrics": metrics_dict, "mongo_rows_used": mongo_rows_used,
    }

res = st.session_state.get("result")
if res is None:
    st.info("Pilih pengaturan di sidebar lalu klik **Train**.")
    st.stop()

st.caption(
    f"Model terakhir: **{res['model_name']}** pada **{res['dataset']}** ({res['jenis']}) "
    f"| Data tambahan MongoDB: **{res.get('mongo_rows_used', 0)}** baris"
)
y_test, y_pred = res["y_test"], res["y_pred"]
tab_vis, tab_metric, tab_pred = st.tabs(["Training & Visualisasi", "Evaluation Metrics", "Prediksi Data Baru"])

# ---------- Tab 1 ----------
with tab_vis:
    if res["jenis"] == "Regresi":
        df = pd.DataFrame({"Aktual": y_test.values, "Prediksi": y_pred})
        fig = px.scatter(df, x="Aktual", y="Prediksi", opacity=0.6, title="Aktual vs Prediksi")
        lo, hi = df.min().min(), df.max().max()
        fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color="gray"))
        st.plotly_chart(fig, width="stretch")

        df["Residual"] = df["Aktual"] - df["Prediksi"]
        st.plotly_chart(px.histogram(df, x="Residual", nbins=40, title="Distribusi Residual"),
                        width="stretch")
    else:
        X_test = res["X_test"]
        names = res["target_names"]
        df = X_test.iloc[:, :2].copy()
        df["Prediksi"] = [str(names[i]) for i in y_pred]
        df["Benar"] = np.where(y_pred == y_test.values, "Benar", "Salah")
        fig = px.scatter(df, x=df.columns[0], y=df.columns[1], color="Prediksi", symbol="Benar",
                         title="Prediksi pada data test (2 fitur pertama)")
        st.plotly_chart(fig, width="stretch")

# ---------- Tab 2 ----------
with tab_metric:
    if res["jenis"] == "Regresi":
        c1, c2, c3 = st.columns(3)
        c1.metric("MAE", f"{res['metrics']['MAE']:.4f}")
        c2.metric("RMSE", f"{res['metrics']['RMSE']:.4f}")
        c3.metric("R²", f"{res['metrics']['R2']:.4f}")
    else:
        names = [str(n) for n in res["target_names"]]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{res['metrics']['Accuracy']:.4f}")
        c2.metric("Precision", f"{res['metrics']['Precision']:.4f}")
        c3.metric("Recall", f"{res['metrics']['Recall']:.4f}")
        c4.metric("F1-Score", f"{res['metrics']['F1']:.4f}")
        cm = confusion_matrix(y_test, y_pred, labels=range(len(names)))
        fig = px.imshow(cm, x=names, y=names, text_auto=True, color_continuous_scale="Blues",
                        labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
                        title="Confusion Matrix")
        st.plotly_chart(fig, width="stretch")

# ---------- Tab 3: Prediksi Data Baru ----------
with tab_pred:
    st.subheader(f"Prediksi Data Baru ({res['model_name']} — {res['dataset']})")
    with st.form("form_prediksi_baru"):
        cols_in = st.columns(min(4, max(1, len(res["X_cols"]))))
        input_vals = {}
        for idx, col in enumerate(res["X_cols"]):
            default_v = float(res["X_means"].get(col, 0.0))
            input_vals[col] = cols_in[idx % len(cols_in)].number_input(
                col, value=round(default_v, 4), format="%.4f"
            )
        submitted_pred = st.form_submit_button("Prediksi Sekarang", type="primary")
    if submitted_pred:
        df_new = pd.DataFrame([input_vals])
        pred_val = res["model"].predict(df_new)[0]
        if res["jenis"] == "Regresi":
            st.success(f"Hasil Prediksi Target: **{pred_val:.4f}**")
        else:
            label_out = res["target_names"][int(pred_val)] if res["target_names"] is not None else pred_val
            st.success(f"Hasil Prediksi Kelas: **{label_out}**")

# ---------- Diskusi dengan Groq AI ----------
summary = (
    f"Jenis: {res['jenis']}\n"
    f"Dataset: {res['dataset']} (data tambahan MongoDB: {res.get('mongo_rows_used', 0)} baris)\n"
    f"Model: {res['model_name']}\n"
    f"Metrik Evaluasi: {res['metrics']}"
)
groq_helper.render_groq_discussion(f"playground_{res['jenis']}_{res['dataset']}", summary)
