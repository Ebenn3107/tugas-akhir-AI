import pandas as pd
import plotly.express as px
import streamlit as st

import db
import sensor_ai

st.set_page_config(page_title="Sistem Cerdas Sensor", layout="wide")
st.title("Sistem Cerdas Pemantauan Lingkungan & Rekomendasi Ventilasi")
st.caption(
    "Integrasi Machine Learning (Klasifikasi & Deteksi Anomali) + Penalaran Fuzzy Mamdani "
    "berbasis data sensor MQTT FSM UKSW (Sensor 4)."
)


@st.cache_data
def get_sensor_pipeline():
    raw_df, pivoted_df, clean_df = sensor_ai.load_sensor_data()
    feat_df = sensor_ai.engineer_features(clean_df)
    res_df, fitted, X_test, y_test = sensor_ai.run_classification_benchmark(feat_df)
    anom_df, sil_score = sensor_ai.run_anomaly_detection(clean_df)
    return raw_df, pivoted_df, clean_df, feat_df, res_df, fitted, anom_df, sil_score


raw_df, pivoted_df, clean_df, feat_df, res_df, fitted, anom_df, sil_score = get_sensor_pipeline()
best_name = res_df.iloc[0]["Model"]
best_model = fitted[best_name]

tab_eda, tab_exp, tab_sim, tab_arch = st.tabs([
    "1. Eksplorasi Data Sensor",
    "2. Eksperimen ML & Anomali",
    "3. Simulasi & 3 Skenario Keputusan",
    "4. Arsitektur & Riwayat MongoDB",
])

with tab_eda:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observasi Mentah", len(raw_df))
    c2.metric("Timestamp Unik", len(pivoted_df))
    c3.metric("Baris Lengkap (3 Variabel)", len(clean_df))
    c4.metric("Periode Pengamatan", "7 Hari (Sep 2026)")

    st.subheader("Deret Waktu Data Sensor")
    var_pilih = st.selectbox("Pilih Variabel", ["Kualitas Udara", "Curah Hujan", "Intensitas Cahaya"])
    fig_ts = px.line(
        clean_df.reset_index(),
        x="Waktu",
        y=var_pilih,
        markers=True,
        title=f"Tren {var_pilih} (n={len(clean_df)})",
    )
    st.plotly_chart(fig_ts, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Statistik Deskriptif")
        st.dataframe(clean_df.describe().round(2), use_container_width=True)
    with col_b:
        st.subheader("Matriks Korelasi")
        fig_corr = px.imshow(clean_df.corr().round(3), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        st.plotly_chart(fig_corr, use_container_width=True)

with tab_exp:
    st.subheader("Perbandingan Model Klasifikasi Status Kualitas Udara vs Baseline")
    st.dataframe(res_df.style.format({
        "Accuracy": "{:.4f}",
        "Precision (Weighted)": "{:.4f}",
        "Recall (Weighted)": "{:.4f}",
        "F1-Macro": "{:.4f}",
        "F1-Weighted": "{:.4f}",
    }), use_container_width=True)

    st.subheader(f"Deteksi Anomali Multivariat — Isolation Forest (Silhouette = {sil_score:.4f})")
    fig_anom = px.scatter(
        anom_df.reset_index(),
        x="Kualitas Udara",
        y="Curah Hujan",
        color="Anomaly_IF",
        hover_data=["Waktu", "Intensitas Cahaya"],
        title="Sebaran Kondisi Normal vs Anomali Lingkungan",
        color_discrete_map={False: "#0E8074", True: "#E53E3E"},
    )
    st.plotly_chart(fig_anom, use_container_width=True)

with tab_sim:
    st.subheader("Pengujian 3 Skenario Input Berbeda")
    rows_sc = []
    for sc in sensor_ai.THREE_SCENARIOS:
        X_sc = pd.DataFrame([{
            "Curah Hujan": sc["curah_hujan"],
            "Intensitas Cahaya": sc["intensitas_cahaya"],
            "hour": sc["hour"],
            "ku_lag1": sc["ku_lag1"],
            "ch_lag1": sc["ch_lag1"],
            "ic_lag1": sc["ic_lag1"],
            "ku_roll3": sc["ku_roll3"],
        }])
        pred_ml = best_model.predict(X_sc)[0]
        fz = sensor_ai.fuzzy_ventilation_decision(
            sc["kualitas_udara"], sc["curah_hujan"], sc["intensitas_cahaya"]
        )
        rows_sc.append({
            "Skenario": sc["nama"],
            "Kualitas Udara (µg/m³)": sc["kualitas_udara"],
            "Curah Hujan (mm)": sc["curah_hujan"],
            "Cahaya (lux)": sc["intensitas_cahaya"],
            f"Prediksi ML ({best_name})": pred_ml,
            "Skor Fuzzy (0-100)": fz["skor_ventilasi"],
            "Keputusan Ventilasi": fz["keputusan_ventilasi"],
            "Keputusan Pencahayaan": fz["keputusan_cahaya"],
            "Baseline Crisp": sensor_ai.crisp_baseline_decision(sc["kualitas_udara"], sc["curah_hujan"]),
        })
    st.dataframe(pd.DataFrame(rows_sc), use_container_width=True)

    st.divider()
    st.subheader("Simulasi Interaktif Kustom")
    c_in1, c_in2, c_in3, c_in4 = st.columns(4)
    in_ku = c_in1.number_input("Kualitas Udara (µg/m³)", 0.0, 100.0, 32.0, step=1.0)
    in_ch = c_in2.number_input("Curah Hujan (mm)", 0.0, 100.0, 4.0, step=0.5)
    in_ic = c_in3.number_input("Intensitas Cahaya (lux)", 0.0, 1200.0, 520.0, step=10.0)
    in_hr = c_in4.number_input("Jam (0-23)", 0, 23, 10, step=1)

    if st.button("Jalankan Keputusan Cerdas", type="primary"):
        X_in = pd.DataFrame([{
            "Curah Hujan": in_ch,
            "Intensitas Cahaya": in_ic,
            "hour": in_hr,
            "ku_lag1": in_ku,
            "ch_lag1": in_ch,
            "ic_lag1": in_ic,
            "ku_roll3": in_ku,
        }])
        pred_ml = best_model.predict(X_in)[0]
        fz = sensor_ai.fuzzy_ventilation_decision(in_ku, in_ch, in_ic)

        r1, r2, r3 = st.columns(3)
        r1.metric("Prediksi Status Udara (ML)", pred_ml)
        r2.metric("Skor Kelayakan Ventilasi (Fuzzy)", f"{fz['skor_ventilasi']} / 100")
        r3.metric("Keputusan Ventilasi", fz["keputusan_ventilasi"])
        st.info(f"**Rekomendasi Pencahayaan:** {fz['keputusan_cahaya']}  \n**Alasan:** {fz['alasan']}")

        if db.ping():
            db.insert_sensor_decision(
                "Simulasi Interaktif",
                {"ku": in_ku, "ch": in_ch, "ic": in_ic, "hour": in_hr},
                pred_ml,
                fz["skor_ventilasi"],
                fz["keputusan_ventilasi"],
                fz["keputusan_cahaya"],
            )
            st.success("Keputusan tersimpan ke MongoDB Atlas (`sensor_decisions`).")

with tab_arch:
    st.subheader("Diagram Arsitektur Sistem & Flowchart")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.image("docs/figures/arsitektur_sistem.png", caption="Arsitektur Sistem Cerdas", use_container_width=True)
    with col_d2:
        st.image("docs/figures/flowchart_proses.png", caption="Flowchart Proses Pengambilan Keputusan", use_container_width=True)

    st.subheader("Riwayat Keputusan di MongoDB Atlas")
    if db.ping():
        logs = db.load_sensor_decisions(20)
        if logs:
            st.dataframe(pd.DataFrame([
                {
                    "Waktu": l.get("created_at"),
                    "Skenario": l.get("skenario"),
                    "Prediksi ML": l.get("prediksi_ml"),
                    "Skor Fuzzy": l.get("skor_fuzzy"),
                    "Keputusan Ventilasi": l.get("keputusan_ventilasi"),
                }
                for l in logs
            ]), use_container_width=True)
        else:
            st.info("Belum ada riwayat simulasi tersimpan.")
    else:
        st.warning("MongoDB tidak terhubung; riwayat tidak dapat ditampilkan.")
