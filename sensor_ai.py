"""Modul AI untuk Sistem Cerdas Pemantauan Lingkungan & Rekomendasi Ventilasi.

Menggabungkan:
1. Pra-pemrosesan dan feature engineering data sensor MQTT (Sensor 4 FSM UKSW).
2. Model Machine Learning (Klasifikasi Status Kualitas Udara & Anomaly Detection).
3. Penalaran Fuzzy Mamdani untuk rekomendasi keputusan ventilasi dan pencahayaan.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path(__file__).parent / "data" / "sensor_4_lingkungan.csv"
FEATURE_COLS = [
    "Curah Hujan",
    "Intensitas Cahaya",
    "hour",
    "ku_lag1",
    "ch_lag1",
    "ic_lag1",
    "ku_roll3",
]


def load_sensor_data(csv_path=None):
    """Muat dataset sensor long-format, pivot per timestamp, dan bersihkan baris lengkap."""
    path = Path(csv_path) if csv_path else DATA_PATH
    raw = pd.read_csv(path)
    raw["Waktu"] = pd.to_datetime(raw["Waktu"])
    pivoted = (
        raw.pivot_table(index="Waktu", columns="Variabel", values="Nilai", aggfunc="mean")
        .sort_index()
    )
    clean = pivoted.dropna().copy()
    return raw, pivoted, clean


def label_air_quality(val):
    """Klasifikasikan konsentrasi partikulat (µg/m³) ke kategori kualitas udara."""
    if val <= 15.5:
        return "Baik"
    if val <= 55.4:
        return "Sedang"
    return "Tidak Sehat"


def engineer_features(clean_df):
    """Bangun fitur temporal dan lag untuk prediksi status kualitas udara langkah berikutnya."""
    df = clean_df.copy()
    df["hour"] = df.index.hour
    df["ku_lag1"] = df["Kualitas Udara"].shift(1)
    df["ch_lag1"] = df["Curah Hujan"].shift(1)
    df["ic_lag1"] = df["Intensitas Cahaya"].shift(1)
    df["ku_roll3"] = df["Kualitas Udara"].rolling(3).mean().shift(1)
    df = df.dropna().copy()
    df["Status_KU"] = df["Kualitas Udara"].apply(label_air_quality)
    return df


def run_classification_benchmark(feat_df, test_size=0.25, random_state=42):
    """Latih dan bandingkan baseline serta 4 model klasifikasi AI."""
    X = feat_df[FEATURE_COLS]
    y = feat_df["Status_KU"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    candidates = {
        "Baseline (Dummy Most Frequent)": DummyClassifier(strategy="most_frequent"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=random_state),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=random_state),
        "MLP Classifier": MLPClassifier(
            hidden_layer_sizes=(32, 16), max_iter=1000, random_state=random_state
        ),
    }
    results = []
    fitted = {}
    for name, clf in candidates.items():
        pipe = make_pipeline(StandardScaler(), clf)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        fitted[name] = pipe
        results.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision (Weighted)": precision_score(y_test, pred, average="weighted", zero_division=0),
                "Recall (Weighted)": recall_score(y_test, pred, average="weighted", zero_division=0),
                "F1-Macro": f1_score(y_test, pred, average="macro", zero_division=0),
                "F1-Weighted": f1_score(y_test, pred, average="weighted", zero_division=0),
            }
        )
    res_df = pd.DataFrame(results).sort_values("F1-Macro", ascending=False).reset_index(drop=True)
    return res_df, fitted, X_test, y_test


def run_anomaly_detection(clean_df, contamination=0.05, random_state=42):
    """Deteksi anomali multivariat menggunakan Isolation Forest dan baseline Z-Score."""
    cols = ["Kualitas Udara", "Curah Hujan", "Intensitas Cahaya"]
    X_scaled = StandardScaler().fit_transform(clean_df[cols])
    iso = IsolationForest(contamination=contamination, random_state=random_state)
    labels = iso.fit_predict(X_scaled)
    scores = iso.decision_function(X_scaled)
    sil = silhouette_score(X_scaled, labels)

    # Baseline Z-Score (|z| > 2.5 pada minimal satu variabel)
    z_anom = (np.abs(X_scaled) > 2.5).any(axis=1)

    out = clean_df.copy()
    out["Anomaly_IF"] = labels == -1
    out["Anomaly_Score"] = scores
    out["Anomaly_ZScore"] = z_anom
    return out, sil


def _trap(x, a, b, c, d):
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a) if b != a else 1.0
    return (d - x) / (d - c) if d != c else 1.0


def _tri(x, a, b, c):
    return _trap(x, a, b, b, c)


def fuzzy_ventilation_decision(kualitas_udara, curah_hujan, intensitas_cahaya):
    """Sistem Inferensi Fuzzy Mamdani untuk rekomendasi ventilasi & pencahayaan ruangan."""
    ku = float(np.clip(kualitas_udara, 0, 100))
    ch = float(np.clip(curah_hujan, 0, 100))
    ic = float(np.clip(intensitas_cahaya, 0, 1200))

    # Derajat keanggotaan input
    mu_ku = {
        "Baik": _trap(ku, -1, 0, 12, 25),
        "Sedang": _tri(ku, 15, 35, 58),
        "Buruk": _trap(ku, 45, 60, 100, 101),
    }
    mu_ch = {
        "Kering": _trap(ch, -1, 0, 2, 6),
        "Gerimis": _tri(ch, 3, 12, 25),
        "Deras": _trap(ch, 18, 30, 100, 101),
    }
    mu_ic = {
        "Redup": _trap(ic, -1, 0, 200, 350),
        "Cukup": _tri(ic, 250, 480, 700),
        "Terang": _trap(ic, 600, 780, 1200, 1201),
    }

    # Evaluasi rule base -> output agregasi pada domain skor ventilasi [0, 100]
    # Tutup (0..35), Sebagian (25..75), Buka Penuh (65..100)
    r_tutup = max(
        mu_ku["Buruk"],
        mu_ch["Deras"],
        min(mu_ku["Sedang"], mu_ch["Gerimis"], mu_ic["Redup"]),
    )
    r_sebagian = max(
        min(mu_ku["Sedang"], mu_ch["Kering"]),
        min(mu_ku["Baik"], mu_ch["Gerimis"]),
        min(mu_ku["Sedang"], mu_ch["Gerimis"], max(mu_ic["Cukup"], mu_ic["Terang"])),
    )
    r_buka = max(
        min(mu_ku["Baik"], mu_ch["Kering"]),
        min(mu_ku["Sedang"], mu_ch["Kering"], mu_ic["Terang"]) * 0.6,
    )

    xs = np.linspace(0, 100, 201)
    agg = np.zeros_like(xs)
    for i, x in enumerate(xs):
        out_tutup = min(r_tutup, _trap(x, -1, 0, 18, 38))
        out_sebagian = min(r_sebagian, _tri(x, 28, 50, 72))
        out_buka = min(r_buka, _trap(x, 62, 80, 100, 101))
        agg[i] = max(out_tutup, out_sebagian, out_buka)

    skor = float(np.sum(xs * agg) / np.sum(agg)) if np.sum(agg) > 0 else 50.0

    if skor >= 68:
        keputusan_vent = "Buka Ventilasi Penuh"
        alasan = "Udara bersih dan kondisi kering mendukung sirkulasi alami."
    elif skor >= 38:
        keputusan_vent = "Buka Sebagian / Mode Waspada"
        alasan = "Kualitas udara sedang atau gerimis ringan; batasi bukaan ventilasi."
    else:
        keputusan_vent = "Tutup Ventilasi & Aktifkan Air Purifier"
        alasan = "Polusi tinggi atau hujan deras; cegah masuknya partikulat dan air."

    if ic >= 600:
        keputusan_cahaya = "Matikan Lampu Buatan (Optimalisasi Cahaya Alami)"
    elif ic >= 300:
        keputusan_cahaya = "Pencahayaan Hibrida (50% Lampu + Tirai Terbuka)"
    else:
        keputusan_cahaya = "Nyalakan Lampu Ruangan Penuh"

    return {
        "skor_ventilasi": round(skor, 2),
        "keputusan_ventilasi": keputusan_vent,
        "keputusan_cahaya": keputusan_cahaya,
        "alasan": alasan,
        "mu_ku": {k: round(v, 3) for k, v in mu_ku.items()},
        "mu_ch": {k: round(v, 3) for k, v in mu_ch.items()},
        "mu_ic": {k: round(v, 3) for k, v in mu_ic.items()},
        "rules": {
            "Tutup": round(r_tutup, 3),
            "Sebagian": round(r_sebagian, 3),
            "Buka": round(r_buka, 3),
        },
    }


def crisp_baseline_decision(kualitas_udara, curah_hujan):
    """Baseline aturan tegas (if-else sederhana) untuk perbandingan dengan Fuzzy."""
    if kualitas_udara > 55.4 or curah_hujan > 20.0:
        return "Tutup Ventilasi & Aktifkan Air Purifier"
    if kualitas_udara <= 15.5 and curah_hujan <= 2.0:
        return "Buka Ventilasi Penuh"
    return "Buka Sebagian / Mode Waspada"


THREE_SCENARIOS = [
    {
        "nama": "Skenario 1: Pagi Cerah & Udara Bersih",
        "kualitas_udara": 11.5,
        "curah_hujan": 0.0,
        "intensitas_cahaya": 780.0,
        "hour": 9,
        "ku_lag1": 12.0,
        "ch_lag1": 0.0,
        "ic_lag1": 740.0,
        "ku_roll3": 12.2,
    },
    {
        "nama": "Skenario 2: Malam Kering dengan Polusi Tinggi",
        "kualitas_udara": 68.4,
        "curah_hujan": 1.2,
        "intensitas_cahaya": 180.0,
        "hour": 21,
        "ku_lag1": 64.0,
        "ch_lag1": 0.5,
        "ic_lag1": 210.0,
        "ku_roll3": 61.5,
    },
    {
        "nama": "Skenario 3: Hujan Deras Ekstrem & Udara Sedang",
        "kualitas_udara": 36.0,
        "curah_hujan": 72.5,
        "intensitas_cahaya": 390.0,
        "hour": 14,
        "ku_lag1": 38.2,
        "ch_lag1": 58.0,
        "ic_lag1": 410.0,
        "ku_roll3": 39.0,
    },
]
