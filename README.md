---
title: Spotify Audio Clustering K-Means
emoji: 🎵
colorFrom: green
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
---

# Pengelompokan Lagu Spotify Berdasarkan Kemiripan Fitur Audio (K-Means, K = 6)

Aplikasi web interaktif hasil *deployment* Project Akhir Mata Kuliah **Pembelajaran Machine Learning** — **Politeknik Caltex Riau**.

- **Nama:** Yudhistira. Ms (`2455301198`)
- **Dosen Pengampu:** Assad Hidayat, S.Kom., M.Kom
- **AIL / PLP:** Rezky Kurniawan, S.Tr.Kom

## Fitur Aplikasi
1. **Prediksi & Simulasi Fitur Audio:** Mengelompokkan lagu ke salah satu dari 6 *cluster* K-Means berdasarkan 10 fitur audio (beserta transformasi Yeo-Johnson & StandardScaler) dan merekomendasikan 10 lagu paling mirip.
2. **Pencarian 89.578 Lagu Spotify & Rekomendasi Serupa:** Mencari lagu di dataset, melihat *cluster*-nya, dan menemukan rekomendasi lagu serupa (termasuk opsi lintas genre).
3. **Visualisasi Cluster:** Proyeksi PCA 2D pada *data testing* dan *Heatmap* profil *centroid* dalam skala *z-score*.
4. **Evaluasi Model:** Perbandingan metrik *Training* vs *Testing* (*Silhouette Score*, *Davies-Bouldin Index*, *Calinski-Harabasz Index*), *Normalized Mutual Information* (`NMI = 0,177`), serta analisis popularitas per *cluster*.
