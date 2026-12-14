import itertools
import os
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PowerTransformer, StandardScaler

st.set_page_config(
    page_title="Spotify Audio Clustering · K-Means (K=6)",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for clean cards and badges
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #121212 0%, #1a2e22 100%);
        border-left: 6px solid #1DB954;
        padding: 1.4rem 1.6rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
    }
    .hero-sub {
        color: #1DB954;
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        color: #FFFFFF;
    }
    .hero-meta {
        color: #CCCCCC;
        font-size: 0.92rem;
        margin: 0;
    }
    .cluster-card {
        background: rgba(29, 185, 84, 0.10);
        border: 1.5px solid #1DB954;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
    }
    .cluster-badge {
        display: inline-block;
        background: #1DB954;
        color: #000000;
        font-weight: 800;
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
        font-size: 0.85rem;
        margin-bottom: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

FITUR_CLUSTER = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_min",
]

FITUR_LABEL = {
    "danceability": "Danceability (0–1)",
    "energy": "Energy (0–1)",
    "loudness": "Loudness (dB)",
    "speechiness": "Speechiness (0–1)",
    "acousticness": "Acousticness (0–1)",
    "instrumentalness": "Instrumentalness (0–1)",
    "liveness": "Liveness (0–1)",
    "valence": "Valence / Keceriaan (0–1)",
    "tempo": "Tempo (BPM)",
    "duration_min": "Durasi (Menit)",
}

# Reference centroids (z-score) from Laporan Akhir Tabel 4.9 to keep Cluster 0-5 numbering identical across platforms
REF_CENTROIDS = np.array(
    [
        [-0.725, 0.951, 0.895, 0.544, -0.780, -0.188, 0.595, -0.390, 0.682, 0.028],
        [-1.059, -1.650, -1.682, -0.372, 1.509, 1.603, -0.285, -0.992, -0.564, -0.385],
        [0.836, 0.065, 0.079, 1.509, 0.017, -0.493, 0.047, 0.503, -0.195, -0.426],
        [0.272, 0.407, -0.162, -0.137, -0.711, 1.658, -0.308, -0.386, 0.140, 0.830],
        [0.493, 0.417, 0.408, -0.527, -0.384, -0.525, -0.129, 0.778, -0.054, -0.053],
        [-0.286, -0.941, -0.527, -0.710, 0.928, -0.538, -0.100, -0.321, -0.234, 0.019],
    ]
)

CLUSTER_INFO = {
    0: {
        "nama": "Energik dan Keras",
        "ikon": "⚡",
        "warna": "#1f77b4",
        "deskripsi": (
            "Memiliki energy, loudness, tempo, dan liveness tinggi, namun danceability "
            "dan acousticness rendah. Umumnya ditempati musik rock ekstrem dan metal."
        ),
        "genre_contoh": "grindcore, death-metal, heavy-metal",
        "preset": {
            "danceability": 0.35,
            "energy": 0.92,
            "loudness": -4.2,
            "speechiness": 0.11,
            "acousticness": 0.01,
            "instrumentalness": 0.05,
            "liveness": 0.35,
            "valence": 0.28,
            "tempo": 148.0,
            "duration_min": 3.6,
        },
    },
    1: {
        "nama": "Tenang, Akustik, dan Instrumental",
        "ikon": "🌿",
        "warna": "#ff7f0e",
        "deskripsi": (
            "Ditandai energy, loudness, danceability, dan valence sangat rendah, disertai "
            "acousticness dan instrumentalness sangat tinggi. Cocok untuk relaksasi, tidur, dan fokus."
        ),
        "genre_contoh": "new-age, sleep, ambient",
        "preset": {
            "danceability": 0.25,
            "energy": 0.12,
            "loudness": -22.0,
            "speechiness": 0.04,
            "acousticness": 0.92,
            "instrumentalness": 0.88,
            "liveness": 0.11,
            "valence": 0.12,
            "tempo": 88.0,
            "duration_min": 3.1,
        },
    },
    2: {
        "nama": "Mudah Diajak Berjoget & Banyak Ucapan",
        "ikon": "🎤",
        "warna": "#2ca02c",
        "deskripsi": (
            "Menonjol pada speechiness, danceability, dan valence tinggi dengan durasi relatif "
            "pendek. Banyak berisi rekaman ritmis kaya vokal/ucapan seperti rap, dancehall, dan komedi."
        ),
        "genre_contoh": "comedy, dancehall, kids",
        "preset": {
            "danceability": 0.76,
            "energy": 0.66,
            "loudness": -6.8,
            "speechiness": 0.32,
            "acousticness": 0.25,
            "instrumentalness": 0.00,
            "liveness": 0.18,
            "valence": 0.64,
            "tempo": 115.0,
            "duration_min": 2.7,
        },
    },
    3: {
        "nama": "Instrumental Berdurasi Panjang",
        "ikon": "🎧",
        "warna": "#d62728",
        "deskripsi": (
            "Memiliki instrumentalness dan durasi lagu paling tinggi, energy cukup tinggi, "
            "namun acousticness rendah. Khas musik elektronik klub seperti techno dan house."
        ),
        "genre_contoh": "minimal-techno, detroit-techno, chicago-house",
        "preset": {
            "danceability": 0.68,
            "energy": 0.78,
            "loudness": -8.5,
            "speechiness": 0.05,
            "acousticness": 0.04,
            "instrumentalness": 0.82,
            "liveness": 0.11,
            "valence": 0.32,
            "tempo": 126.0,
            "duration_min": 5.8,
        },
    },
    4: {
        "nama": "Ceria dan Berenergi Sedang",
        "ikon": "☀️",
        "warna": "#9467bd",
        "deskripsi": (
            "Memiliki valence (keceriaan), danceability, energy, dan loudness di atas rata-rata, "
            "serta speechiness dan instrumentalness rendah. Lagu vokal populer yang mudah dinikmati."
        ),
        "genre_contoh": "salsa, forro, disco",
        "preset": {
            "danceability": 0.70,
            "energy": 0.76,
            "loudness": -5.8,
            "speechiness": 0.04,
            "acousticness": 0.15,
            "instrumentalness": 0.00,
            "liveness": 0.13,
            "valence": 0.78,
            "tempo": 120.0,
            "duration_min": 3.5,
        },
    },
    5: {
        "nama": "Akustik Santai",
        "ikon": "🎸",
        "warna": "#8c564b",
        "deskripsi": (
            "Ditandai acousticness tinggi, energy rendah, serta speechiness dan instrumentalness "
            "rendah. Didominasi lagu-lagu akustik bervokal dan balada santai."
        ),
        "genre_contoh": "honky-tonk, cantopop, acoustic",
        "preset": {
            "danceability": 0.50,
            "energy": 0.34,
            "loudness": -10.5,
            "speechiness": 0.03,
            "acousticness": 0.74,
            "instrumentalness": 0.00,
            "liveness": 0.13,
            "valence": 0.36,
            "tempo": 112.0,
            "duration_min": 3.6,
        },
    },
}


def _find_dataset_path() -> str:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base_dir, "dataset_csv.zip"),
        os.path.join(base_dir, "dataset.csv"),
        os.path.join(os.path.dirname(base_dir), "dataset.csv"),
        os.path.join(os.path.dirname(base_dir), "dataset_csv.zip"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Berkas dataset_csv.zip atau dataset.csv tidak ditemukan di folder aplikasi."
    )


def _align_centroids(learned_centers: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    best_perm = None
    best_cost = float("inf")
    for perm in itertools.permutations(range(len(REF_CENTROIDS))):
        cost = float(np.sum((learned_centers[list(perm)] - REF_CENTROIDS) ** 2))
        if cost < best_cost:
            best_cost = cost
            best_perm = perm
    aligned_centers = learned_centers[list(best_perm)]
    old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(best_perm)}
    return aligned_centers, old_to_new


def _nearest_centroid(X_scaled: np.ndarray, centers: np.ndarray) -> np.ndarray:
    dists = np.linalg.norm(X_scaled[:, None, :] - centers[None, :, :], axis=2)
    return np.argmin(dists, axis=1)


@st.cache_resource(show_spinner="Memuat dataset Spotify Tracks dan melatih model K-Means (K=6)...")
def load_and_train_pipeline():
    data_path = _find_dataset_path()
    if data_path.endswith(".zip"):
        with zipfile.ZipFile(data_path) as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            with zf.open(csv_names[0]) as f:
                df_raw = pd.read_csv(f)
    else:
        df_raw = pd.read_csv(data_path)

    if "Unnamed: 0" in df_raw.columns:
        df = df_raw.drop(columns=["Unnamed: 0"])
    else:
        df = df_raw.copy()

    # Tahap Data Cleaning (identik dengan notebook proyek akhir)
    df_clean = df.dropna().copy()
    df_clean = df_clean.drop_duplicates().copy()
    df_clean = df_clean.drop_duplicates(subset="track_id", keep="first").copy()
    valid = (
        (df_clean["duration_ms"] > 0)
        & (df_clean["tempo"] > 0)
        & (df_clean["time_signature"] > 0)
    )
    df_clean = df_clean[valid].reset_index(drop=True)
    for kol in ["artists", "album_name", "track_name", "track_genre"]:
        df_clean[kol] = df_clean[kol].astype(str).str.strip()

    # Capping outlier selektif
    batas_durasi_ms = float(df_clean["duration_ms"].quantile(0.99))
    df_clean["duration_ms"] = df_clean["duration_ms"].clip(upper=batas_durasi_ms)
    df_clean["loudness"] = df_clean["loudness"].clip(upper=0.0)

    # Feature engineering
    df_fe = df_clean.copy()
    df_fe["explicit"] = df_fe["explicit"].astype(int)
    df_fe["genre_id"] = df_fe["track_genre"].astype("category").cat.codes
    df_fe["duration_min"] = df_fe["duration_ms"] / 60000.0
    df_fe["popularity_level"] = pd.cut(
        df_fe["popularity"],
        bins=[-1, 30, 60, 100],
        labels=["Rendah", "Sedang", "Tinggi"],
    ).astype(str)

    # Transformasi Yeo-Johnson pada fitur dengan |skewness| > 1
    skew_awal = df_fe[FITUR_CLUSTER].skew()
    fitur_skew = skew_awal[skew_awal.abs() > 1].index.tolist()

    df_trans = df_fe[FITUR_CLUSTER].copy()
    pt = PowerTransformer(method="yeo-johnson", standardize=False)
    df_trans[fitur_skew] = pt.fit_transform(df_trans[fitur_skew])

    scaler = StandardScaler()
    X_all = scaler.fit_transform(df_trans)

    # Train-test split 80:20 (random_state=42)
    idx_all = np.arange(len(df_fe))
    idx_train, idx_test = train_test_split(idx_all, test_size=0.2, random_state=42)

    X_train = X_all[idx_train]
    X_test = X_all[idx_test]

    km = KMeans(n_clusters=6, n_init=10, random_state=42)
    km.fit(X_train)

    centers, _ = _align_centroids(km.cluster_centers_)
    labels_all = _nearest_centroid(X_all, centers)
    labels_train = labels_all[idx_train]
    labels_test = labels_all[idx_test]

    df_songs = df_fe[
        [
            "track_id",
            "track_name",
            "artists",
            "album_name",
            "track_genre",
            "genre_id",
            "popularity",
            "popularity_level",
        ]
        + FITUR_CLUSTER
    ].copy()
    df_songs["cluster"] = labels_all
    df_songs["split"] = "Training"
    df_songs.loc[idx_test, "split"] = "Testing"

    # PCA 2D pada data training -> proyeksikan sampel data testing untuk visualisasi cepat
    pca = PCA(n_components=2, random_state=42)
    pca.fit(X_train)
    rng = np.random.RandomState(42)
    sample_test_pos = rng.choice(len(X_test), size=min(4000, len(X_test)), replace=False)
    P_test_sample = pca.transform(X_test[sample_test_pos])
    labels_test_sample = labels_test[sample_test_pos]
    P_centers = pca.transform(centers)

    # Metrik evaluasi internal (adil pada ukuran sampel setara)
    sample_train_pos = rng.choice(len(X_train), size=len(X_test), replace=False)
    metrik_eval = pd.DataFrame(
        {
            "Data Training": {
                "Silhouette Score": silhouette_score(
                    X_train[sample_train_pos],
                    labels_train[sample_train_pos],
                    sample_size=5000,
                    random_state=42,
                ),
                "Davies-Bouldin Index": davies_bouldin_score(
                    X_train[sample_train_pos], labels_train[sample_train_pos]
                ),
                "Calinski-Harabasz Index": calinski_harabasz_score(
                    X_train[sample_train_pos], labels_train[sample_train_pos]
                ),
            },
            "Data Testing": {
                "Silhouette Score": silhouette_score(
                    X_test, labels_test, sample_size=5000, random_state=42
                ),
                "Davies-Bouldin Index": davies_bouldin_score(X_test, labels_test),
                "Calinski-Harabasz Index": calinski_harabasz_score(X_test, labels_test),
            },
        }
    )
    metrik_eval["Selisih (Test - Train)"] = (
        metrik_eval["Data Testing"] - metrik_eval["Data Training"]
    )

    nmi_score = float(normalized_mutual_info_score(df_songs["genre_id"], labels_all))

    # Ringkasan popularitas pada data testing & genre dominan pada seluruh data
    df_test_songs = df_songs.iloc[idx_test]
    pop_summary = df_test_songs.groupby("cluster")["popularity"].agg(
        Jumlah_Testing="count", Rata_Rata_Popularity="mean"
    )
    for lvl in ["Rendah", "Sedang", "Tinggi"]:
        pop_summary[f"{lvl} (%)"] = (
            df_test_songs.groupby("cluster")["popularity_level"].apply(
                lambda s: (s == lvl).mean() * 100.0
            )
        )

    top_genres = {}
    for c in range(6):
        vc = (
            df_songs[df_songs["cluster"] == c]["track_genre"]
            .value_counts(normalize=True)
            .head(3)
        )
        top_genres[c] = ", ".join(f"{g} ({p:.0%})" for g, p in vc.items())

    return {
        "df_songs": df_songs,
        "X_all": X_all,
        "centers": centers,
        "pt": pt,
        "scaler": scaler,
        "fitur_skew": fitur_skew,
        "batas_durasi_min": batas_durasi_ms / 60000.0,
        "pca": pca,
        "P_test_sample": P_test_sample,
        "labels_test_sample": labels_test_sample,
        "P_centers": P_centers,
        "metrik_eval": metrik_eval,
        "nmi_score": nmi_score,
        "pop_summary": pop_summary,
        "top_genres": top_genres,
        "n_raw": len(df_raw),
    }


def transform_single_input(raw_dict: dict, bundle: dict) -> np.ndarray:
    row = pd.DataFrame([raw_dict])[FITUR_CLUSTER].copy()
    row["duration_min"] = row["duration_min"].clip(upper=bundle["batas_durasi_min"])
    row["loudness"] = row["loudness"].clip(upper=0.0)
    fitur_skew = bundle["fitur_skew"]
    row[fitur_skew] = bundle["pt"].transform(row[fitur_skew])
    x_scaled = bundle["scaler"].transform(row)[0]
    return x_scaled


def find_similar_songs(
    x_scaled: np.ndarray,
    bundle: dict,
    top_n: int = 10,
    exclude_track_id: str | None = None,
    exclude_genre: str | None = None,
) -> pd.DataFrame:
    df_songs = bundle["df_songs"]
    X_all = bundle["X_all"]
    dists = np.linalg.norm(X_all - x_scaled[None, :], axis=1)

    mask = np.ones(len(df_songs), dtype=bool)
    if exclude_track_id is not None:
        mask &= (df_songs["track_id"].values != exclude_track_id)
    if exclude_genre is not None:
        mask &= (df_songs["track_genre"].values != exclude_genre)

    valid_idx = np.where(mask)[0]
    nearest_order = valid_idx[np.argsort(dists[valid_idx])[:top_n]]

    hasil = df_songs.iloc[nearest_order][
        ["track_name", "artists", "track_genre", "popularity", "cluster"]
    ].copy()
    hasil["Karakter Cluster"] = hasil["cluster"].map(lambda c: f"C{c} · {CLUSTER_INFO[c]['nama']}")
    hasil["Jarak Audio"] = np.round(dists[nearest_order], 3)
    hasil["Kemiripan (%)"] = np.round(100.0 / (1.0 + dists[nearest_order]), 1)
    return hasil.rename(
        columns={
            "track_name": "Judul Lagu",
            "artists": "Artis",
            "track_genre": "Genre",
            "popularity": "Popularity",
        }
    )[
        [
            "Judul Lagu",
            "Artis",
            "Genre",
            "Popularity",
            "Karakter Cluster",
            "Jarak Audio",
            "Kemiripan (%)",
        ]
    ]


bundle = load_and_train_pipeline()
df_songs = bundle["df_songs"]
centers = bundle["centers"]

# Sidebar
with st.sidebar:
    st.markdown("## 🎵 Spotify Clustering")
    st.caption("Aplikasi Web Hasil Deployment Proyek Akhir Pembelajaran Mesin")
    st.divider()
    st.markdown(
        """
        **Identitas Pengembang**
        - **Nama:** Yudhistira. Ms
        - **NIM:** 2455301198
        - **Institusi:** Politeknik Caltex Riau
        - **Dosen Pengampu:** Assad Hidayat, S.Kom., M.Kom
        - **AIL / PLP:** Rezky Kurniawan, S.Tr.Kom
        """
    )
    st.divider()
    st.markdown(
        """
        **Spesifikasi Model**
        - **Algoritma:** K-Means Clustering (`K = 6`)
        - **Transformasi:** Yeo-Johnson + StandardScaler
        - **Fitur Masukan:** 10 Fitur Audio
        - **Rasio Split:** 80% Training · 20% Testing
        - **Stabilitas (ARI):** `0,993`
        """
    )

# Hero Banner
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-sub">Project Akhir Pembelajaran Machine Learning · Politeknik Caltex Riau</div>
        <div class="hero-title">Pengelompokan Lagu Spotify Berdasarkan Kemiripan Fitur Audio</div>
        <p class="hero-meta">
            Eksplorasi interaktif model <b>K-Means Clustering (K = 6)</b> pada 89.578 lagu unik lintas 113 genre Spotify.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# KPI Metrics Row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Data Bersih (Unik)", f"{len(df_songs):,}".replace(",", "."), f"dari {bundle['n_raw']:,} baris".replace(",", "."))
k2.metric("Cakupan Genre", f"{df_songs['track_genre'].nunique()} Genre", "10 Fitur Audio")
k3.metric("Jumlah Cluster", "K = 6", "K-Means Clustering")
k4.metric("Stabilitas (ARI)", "0,993", "Sangat Stabil")
k5.metric("NMI vs Genre", f"{bundle['nmi_score']:.3f}".replace(".", ","), "Hubungan Nyata-Lemah")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🎛️ Prediksi & Simulasi Fitur Audio",
        "🔍 Cari Lagu & Rekomendasi Serupa",
        "📊 Visualisasi 6 Cluster (PCA & Centroid)",
        "📈 Evaluasi Model, Genre & Popularitas",
    ]
)

# ===================== TAB 1: SIMULASI & PREDIKSI =====================
with tab1:
    st.subheader("Simulasi Karakter Audio & Prediksi Cluster Lagu")
    st.write(
        "Pilih contoh profil cepat di bawah atau atur ke-10 parameter audio menggunakan *slider* "
        "untuk melihat bagaimana model K-Means mengelompokkan lagu dan mencari lagu Spotify yang paling mirip."
    )

    preset_options = {
        "Preset Default (Ceria & Populer)": CLUSTER_INFO[4]["preset"],
        **{
            f"Contoh Karakter Cluster {c} – {CLUSTER_INFO[c]['nama']}": CLUSTER_INFO[c]["preset"]
            for c in range(6)
        },
    }
    pilihan_preset = st.selectbox("Muat Preset Karakter Audio:", list(preset_options.keys()))
    p_val = preset_options[pilihan_preset]

    col_in1, col_in2 = st.columns(2)
    with col_in1:
        danceability = st.slider(FITUR_LABEL["danceability"], 0.0, 1.0, float(p_val["danceability"]), 0.01)
        energy = st.slider(FITUR_LABEL["energy"], 0.0, 1.0, float(p_val["energy"]), 0.01)
        loudness = st.slider(FITUR_LABEL["loudness"], -45.0, 0.0, float(p_val["loudness"]), 0.2)
        speechiness = st.slider(FITUR_LABEL["speechiness"], 0.0, 1.0, float(p_val["speechiness"]), 0.01)
        acousticness = st.slider(FITUR_LABEL["acousticness"], 0.0, 1.0, float(p_val["acousticness"]), 0.01)
    with col_in2:
        instrumentalness = st.slider(FITUR_LABEL["instrumentalness"], 0.0, 1.0, float(p_val["instrumentalness"]), 0.01)
        liveness = st.slider(FITUR_LABEL["liveness"], 0.0, 1.0, float(p_val["liveness"]), 0.01)
        valence = st.slider(FITUR_LABEL["valence"], 0.0, 1.0, float(p_val["valence"]), 0.01)
        tempo = st.slider(FITUR_LABEL["tempo"], 40.0, 220.0, float(p_val["tempo"]), 1.0)
        duration_min = st.slider(FITUR_LABEL["duration_min"], 0.5, 9.09, float(p_val["duration_min"]), 0.1)

    input_raw = {
        "danceability": danceability,
        "energy": energy,
        "loudness": loudness,
        "speechiness": speechiness,
        "acousticness": acousticness,
        "instrumentalness": instrumentalness,
        "liveness": liveness,
        "valence": valence,
        "tempo": tempo,
        "duration_min": duration_min,
    }
    x_user = transform_single_input(input_raw, bundle)
    jarak_ke_centroid = np.linalg.norm(centers - x_user[None, :], axis=1)
    pred_cluster = int(np.argmin(jarak_ke_centroid))
    info_c = CLUSTER_INFO[pred_cluster]

    st.divider()
    res_col1, res_col2 = st.columns([1.05, 1.25])

    with res_col1:
        st.markdown(
            f"""
            <div class="cluster-card">
                <div class="cluster-badge">HASIL PREDIKSI: CLUSTER {pred_cluster}</div>
                <h3 style="margin:0.2rem 0 0.5rem 0;">{info_c['ikon']} {info_c['nama']}</h3>
                <p style="margin-bottom:0.6rem;">{info_c['deskripsi']}</p>
                <p style="margin:0; font-size:0.9rem;">
                    <b>Genre Dominan di Cluster Ini:</b> {bundle['top_genres'][pred_cluster]}<br>
                    <b>Rata-rata Popularity Cluster:</b> {bundle['pop_summary'].loc[pred_cluster, 'Rata_Rata_Popularity']:.1f} / 100
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        df_dist = pd.DataFrame(
            {
                "Cluster": [f"Cluster {c} – {CLUSTER_INFO[c]['nama']}" for c in range(6)],
                "Jarak Euclidean": np.round(jarak_ke_centroid, 3),
            }
        ).sort_values("Jarak Euclidean")
        st.caption("Jarak ke masing-masing Centroid (semakin kecil berarti semakin mirip):")
        st.dataframe(df_dist, use_container_width=True, hide_index=True)

    with res_col2:
        fig_cmp, ax_cmp = plt.subplots(figsize=(7.2, 4.4))
        y_pos = np.arange(len(FITUR_CLUSTER))
        bar_h = 0.36
        ax_cmp.barh(y_pos - bar_h / 2, x_user, height=bar_h, color="#1DB954", label="Input Lagu Anda (Z-Score)")
        ax_cmp.barh(
            y_pos + bar_h / 2,
            centers[pred_cluster],
            height=bar_h,
            color="#334155",
            alpha=0.85,
            label=f"Centroid Cluster {pred_cluster}",
        )
        ax_cmp.axvline(0, color="#888888", linewidth=0.9, linestyle="--")
        ax_cmp.set_yticks(y_pos)
        ax_cmp.set_yticklabels(FITUR_CLUSTER)
        ax_cmp.invert_yaxis()
        ax_cmp.set_xlabel("Skala Z-Score (0 = Rata-rata Dataset)")
        ax_cmp.set_title(f"Perbandingan Profil Fitur Input vs Centroid Cluster {pred_cluster}")
        ax_cmp.legend(loc="lower right", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig_cmp)
        plt.close(fig_cmp)

    st.markdown("#### 🎶 10 Lagu di Dataset dengan Karakter Audio Paling Mirip")
    st.dataframe(find_similar_songs(x_user, bundle, top_n=10), use_container_width=True, hide_index=True)

# ===================== TAB 2: CARI LAGU & REKOMENDASI =====================
with tab2:
    st.subheader("Cari Lagu dari 89.578 Katalog Lagu Unik Spotify")
    col_s1, col_s2 = st.columns([2, 1])
    with col_s1:
        query = st.text_input(
            "Ketik judul lagu atau nama artis:",
            value=" Acoustic",
            placeholder="Contoh: Shape of You, Linkin Park, Gen Hoshino, ZAYN...",
        ).strip()
    with col_s2:
        lintas_genre = st.checkbox(
            "Hanya rekomendasikan dari genre berbeda (lintas genre)",
            value=False,
            help="Membuktikan bahwa lagu dari genre berbeda dapat memiliki kemiripan karakter suara yang tinggi.",
        )

    if query:
        mask_q = df_songs["track_name"].str.contains(query, case=False, na=False) | df_songs[
            "artists"
        ].str.contains(query, case=False, na=False)
        hasil_cari = df_songs[mask_q].sort_values("popularity", ascending=False).head(50)
    else:
        hasil_cari = df_songs.sort_values("popularity", ascending=False).head(50)

    if hasil_cari.empty:
        st.warning("Tidak ditemukan lagu dengan kata kunci tersebut. Coba kata kunci lain.")
    else:
        opsi_lagu = {
            f"{row.track_name} — {row.artists} [{row.track_genre} · Pop: {row.popularity}]": idx
            for idx, row in hasil_cari.iterrows()
        }
        pilihan_lagu = st.selectbox(
            f"Pilih lagu ({len(hasil_cari)} hasil teratas berdasarkan popularitas):",
            list(opsi_lagu.keys()),
        )
        song_idx = opsi_lagu[pilihan_lagu]
        song_row = df_songs.loc[song_idx]
        c_song = int(song_row["cluster"])
        c_meta = CLUSTER_INFO[c_song]

        d1, d2 = st.columns([1.1, 1.2])
        with d1:
            st.markdown(
                f"""
                <div class="cluster-card">
                    <div class="cluster-badge">CLUSTER {c_song} · {c_meta['nama'].upper()}</div>
                    <h3 style="margin:0.2rem 0 0.25rem 0;">🎵 {song_row['track_name']}</h3>
                    <p style="margin:0 0 0.6rem 0; opacity:0.9;">
                        <b>Artis:</b> {song_row['artists']}<br>
                        <b>Album:</b> {song_row['album_name']}<br>
                        <b>Label Genre Asli:</b> <code>{song_row['track_genre']}</code> ·
                        <b>Popularity:</b> {song_row['popularity']} ({song_row['popularity_level']})
                    </p>
                    <p style="margin:0; font-size:0.88rem;">{c_meta['deskripsi']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with d2:
            fitur_asli_df = pd.DataFrame(
                {
                    "Fitur Audio": FITUR_CLUSTER,
                    "Nilai Asli": [round(float(song_row[f]), 3) for f in FITUR_CLUSTER],
                    "Z-Score": np.round(bundle["X_all"][song_idx], 3),
                }
            )
            st.dataframe(fitur_asli_df, use_container_width=True, hide_index=True, height=265)

        st.markdown("#### 🔁 Rekomendasi 10 Lagu dengan Karakter Audio Paling Mirip")
        rek_df = find_similar_songs(
            bundle["X_all"][song_idx],
            bundle,
            top_n=10,
            exclude_track_id=song_row["track_id"],
            exclude_genre=song_row["track_genre"] if lintas_genre else None,
        )
        st.dataframe(rek_df, use_container_width=True, hide_index=True)

# ===================== TAB 3: VISUALISASI CLUSTER =====================
with tab3:
    st.subheader("Visualisasi Ruang Fitur (PCA 2D) & Profil Centroid 6 Cluster")

    v1, v2 = st.columns(2)
    with v1:
        fig_pca, ax_pca = plt.subplots(figsize=(7.2, 5.4))
        P_s = bundle["P_test_sample"]
        lbl_s = bundle["labels_test_sample"]
        for c in range(6):
            m = lbl_s == c
            ax_pca.scatter(
                P_s[m, 0],
                P_s[m, 1],
                s=10,
                alpha=0.45,
                color=CLUSTER_INFO[c]["warna"],
                label=f"C{c}: {CLUSTER_INFO[c]['nama']}",
            )
        P_c = bundle["P_centers"]
        ax_pca.scatter(
            P_c[:, 0],
            P_c[:, 1],
            c="black",
            marker="X",
            s=190,
            edgecolors="white",
            linewidths=1.2,
            label="Centroid",
        )
        var_ratio = bundle["pca"].explained_variance_ratio_
        ax_pca.set_xlabel(f"PC1 ({var_ratio[0]*100:.1f}% varians)")
        ax_pca.set_ylabel(f"PC2 ({var_ratio[1]*100:.1f}% varians)")
        ax_pca.set_title("Sebaran Cluster pada Data Testing (PCA 2D)")
        ax_pca.legend(fontsize=7.8, loc="upper left", framealpha=0.9)
        plt.tight_layout()
        st.pyplot(fig_pca)
        plt.close(fig_pca)

    with v2:
        fig_hm, ax_hm = plt.subplots(figsize=(7.6, 5.4))
        centroid_df = pd.DataFrame(
            centers,
            index=[f"Cluster {c}" for c in range(6)],
            columns=FITUR_CLUSTER,
        )
        sns.heatmap(
            centroid_df,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            cbar_kws={"label": "Z-Score"},
            ax=ax_hm,
        )
        ax_hm.set_title("Heatmap Profil Centroid Tiap Cluster (Skala Z-Score)")
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        st.pyplot(fig_hm)
        plt.close(fig_hm)

    st.markdown("#### Ringkasan Profil Keenam Cluster")
    ringkasan_rows = []
    total_songs = len(df_songs)
    for c in range(6):
        n_c = int((df_songs["cluster"] == c).sum())
        ringkasan_rows.append(
            {
                "Cluster": f"Cluster {c}",
                "Interpretasi Karakter Audio": f"{CLUSTER_INFO[c]['ikon']} {CLUSTER_INFO[c]['nama']}",
                "Jumlah Lagu": n_c,
                "Proporsi (%)": round(n_c / total_songs * 100.0, 2),
                "Tiga Genre Dominan": bundle["top_genres"][c],
                "Rata-rata Popularity (Testing)": round(
                    float(bundle["pop_summary"].loc[c, "Rata_Rata_Popularity"]), 2
                ),
            }
        )
    st.dataframe(pd.DataFrame(ringkasan_rows), use_container_width=True, hide_index=True)

# ===================== TAB 4: EVALUASI MODEL =====================
with tab4:
    st.subheader("Evaluasi Metrik Internal, Genre (NMI), dan Tingkat Popularitas")

    e1, e2 = st.columns([1.15, 1])
    with e1:
        st.markdown("##### Perbandingan Metrik Evaluasi Internal (Training vs Testing)")
        st.dataframe(
            bundle["metrik_eval"].round(3),
            use_container_width=True,
        )
        st.info(
            "**Interpretasi:** Nilai metrik pada data *training* dan *testing* hampir identik, "
            "membuktikan model tergeneralisasi dengan baik tanpa *overfitting*. "
            "Uji stabilitas lintas 5 *random seed* menghasilkan **rata-rata ARI = 0,993** (sangat stabil). "
            "Nilai *Silhouette* di kisaran 0,14 wajar karena karakteristik audio musik berubah secara kontinu."
        )

    with e2:
        st.markdown("##### Rata-rata Popularity Tiap Cluster (Data Testing)")
        fig_pop, ax_pop = plt.subplots(figsize=(6.4, 3.8))
        pop_df = bundle["pop_summary"]
        bars = ax_pop.bar(
            [f"C{c}" for c in pop_df.index],
            pop_df["Rata_Rata_Popularity"],
            color="#1DB954",
        )
        ax_pop.set_ylim(0, 42)
        ax_pop.set_ylabel("Rata-rata Skor Popularity (0–100)")
        ax_pop.set_title("Perbandingan Rata-rata Popularity Antar-Cluster")
        for bar in bars:
            yval = bar.get_height()
            ax_pop.text(
                bar.get_x() + bar.get_width() / 2,
                yval + 0.7,
                f"{yval:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        plt.tight_layout()
        st.pyplot(fig_pop)
        plt.close(fig_pop)

    st.markdown("##### Sebaran Tingkat Popularitas & Genre Dominan per Cluster")
    tabel_pop_lengkap = pop_df.copy()
    tabel_pop_lengkap.insert(
        0, "Karakteristik Cluster", [CLUSTER_INFO[c]["nama"] for c in tabel_pop_lengkap.index]
    )
    tabel_pop_lengkap["Tiga Genre Dominan"] = [
        bundle["top_genres"][c] for c in tabel_pop_lengkap.index
    ]
    st.dataframe(tabel_pop_lengkap.round(2), use_container_width=True)
    st.caption(
        f"Normalized Mutual Information (NMI) antara Cluster dan 113 Genre = {bundle['nmi_score']:.3f} "
        "(hubungan nyata tetapi lemah: cluster menangkap rumpun besar genre bersuara serupa, "
        "sementara selisih rata-rata popularitas antar-cluster hanya terpaut ±7 poin)."
    )
