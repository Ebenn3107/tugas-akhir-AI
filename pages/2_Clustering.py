import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

import db
import groq_helper
from models import load_dataset

st.set_page_config(page_title="Clustering", layout="wide")
st.title("Clustering — K-Means, Agglomerative & DBSCAN")
st.caption("Kelompokkan data tanpa label. Bandingkan metode klasterisasi, kurva elbow, dan profil klaster.")

PILIHAN = ["Iris", "Wine", "Wine Quality (UCI)", "Diabetes"]

with st.sidebar:
    dataset = st.selectbox("Dataset", PILIHAN)
    metode = st.selectbox("Metode Klasterisasi", ["K-Means", "Agglomerative Clustering", "DBSCAN"])
    if metode == "DBSCAN":
        eps = st.slider("Epsilon (eps)", 0.2, 3.0, 0.8, 0.1)
        min_samples = st.slider("Min samples", 2, 20, 5)
        k = 3
    else:
        k = st.slider("Jumlah cluster (k)", 2, 10, 3)
    random_state = int(st.number_input("Random state", 0, 10_000, 42, step=1))
    standardisasi = st.checkbox("Standardisasi fitur", value=True)
    st.caption("K-Means memakai n_init=10 dan inisialisasi k-means++.")


@st.cache_data
def get_data(nama):
    return load_dataset(nama)


def skor_silhouette(Xs, labels, random_state):
    """Silhouette dengan sampel maksimal 2000 baris agar tetap cepat."""
    if len(set(labels)) < 2:
        return float("nan")
    n = min(2000, len(Xs))
    return silhouette_score(Xs, labels, sample_size=n, random_state=random_state)


@st.cache_data
def kurva_k(nama, standardisasi, random_state):
    X, _, _ = get_data(nama)
    X = X.select_dtypes(include="number").dropna()
    Xs = StandardScaler().fit_transform(X) if standardisasi else X.to_numpy()
    baris = []
    for kk in range(2, 11):
        km = KMeans(n_clusters=kk, n_init=10, random_state=random_state).fit(Xs)
        baris.append({
            "k": kk,
            "inertia": km.inertia_,
            "silhouette": skor_silhouette(Xs, km.labels_, random_state),
        })
    return pd.DataFrame(baris)


try:
    X, y, target_names = get_data(dataset)
except Exception as e:
    st.error(f"Gagal memuat dataset **{dataset}**: {e}")
    st.stop()

X = X.select_dtypes(include="number")
mask = X.notna().all(axis=1)
X = X[mask]
y = y.loc[mask] if y is not None else None

if len(X) < k:
    st.error(f"Jumlah baris ({len(X)}) lebih sedikit dari k ({k}).")
    st.stop()

Xs = StandardScaler().fit_transform(X) if standardisasi else X.to_numpy()
km_ref = None
if metode == "K-Means":
    km_ref = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(Xs)
    labels = km_ref.labels_
elif metode == "Agglomerative Clustering":
    labels = AgglomerativeClustering(n_clusters=k).fit_predict(Xs)
else:
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Xs)

sil = skor_silhouette(Xs, labels, random_state)
n_clusters_found = len(set(labels) - {-1})

c1, c2, c3 = st.columns(3)
c1.metric("Jumlah data", f"{len(X):,}")
c2.metric("Silhouette", "-" if np.isnan(sil) else f"{sil:.4f}")
if target_names is not None and y is not None:
    c3.metric("ARI vs label asli", f"{adjusted_rand_score(y, labels):.4f}")
elif km_ref is not None:
    c3.metric("Inertia", f"{km_ref.inertia_:,.2f}")
else:
    c3.metric("Jumlah Klaster Terbentuk", f"{n_clusters_found}")

with st.spinner("Menghitung kurva elbow dan silhouette..."):
    df_kurva = kurva_k(dataset, standardisasi, random_state)

kiri, kanan = st.columns(2)
with kiri:
    fig = px.line(df_kurva, x="k", y="inertia", markers=True, title="Elbow — inertia")
    fig.add_vline(x=k, line_dash="dash", line_color="crimson")
    st.plotly_chart(fig, width="stretch")
with kanan:
    fig = px.line(df_kurva, x="k", y="silhouette", markers=True, title="Silhouette per k")
    fig.add_vline(x=k, line_dash="dash", line_color="crimson")
    st.plotly_chart(fig, width="stretch")

# ---------- Sebaran cluster dalam 2D ----------
pca = PCA(n_components=2, random_state=random_state)
koord = pca.fit_transform(Xs)
df_pca = pd.DataFrame({
    "PC1": koord[:, 0],
    "PC2": koord[:, 1],
    "Cluster": ["Noise (-1)" if v == -1 else f"Cluster {v}" for v in labels],
})
fig = px.scatter(
    df_pca, x="PC1", y="PC2", color="Cluster", opacity=0.7,
    title=f"Sebaran cluster {metode} (PCA 2D) — total variansi {pca.explained_variance_ratio_.sum():.1%}",
)
if km_ref is not None:
    pusat = pca.transform(km_ref.cluster_centers_)
    fig.add_scatter(
        x=pusat[:, 0], y=pusat[:, 1], mode="markers", name="Pusat cluster",
        marker=dict(symbol="x", size=14, color="black", line=dict(width=2)),
    )
st.plotly_chart(fig, width="stretch")

# ---------- Profil tiap cluster ----------
st.subheader("Profil cluster")
df_profil = X.copy()
df_profil["Cluster"] = labels
profil = df_profil.groupby("Cluster").mean(numeric_only=True).round(3)
profil.insert(0, "Jumlah", df_profil.groupby("Cluster").size())
st.dataframe(profil, width="stretch")
st.caption(
    "Nilai pada tabel adalah rata-rata fitur asli per cluster (bukan hasil standardisasi)."
)

# Simpan ringkasan klasterisasi ke MongoDB & Groq
try:
    if db.ping():
        db.insert_experiment(
            "Klasterisasi", dataset, metode,
            {"k": k if metode != "DBSCAN" else None, "standardisasi": standardisasi},
            {"Silhouette": None if np.isnan(sil) else round(float(sil), 4), "n_clusters": int(n_clusters_found)},
            source="clustering",
        )
except Exception:
    pass

groq_summary = (
    f"Jenis: Klasterisasi ({metode})\n"
    f"Dataset: {dataset} ({len(X)} baris)\n"
    f"Jumlah Klaster: {n_clusters_found}\n"
    f"Silhouette Score: {sil if np.isnan(sil) else round(float(sil), 4)}"
)
groq_helper.render_groq_discussion(f"cluster_{dataset}_{metode}", groq_summary)
