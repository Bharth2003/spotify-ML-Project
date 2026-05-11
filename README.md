# 🎵 Spotify Songs' Genre Segmentation

> **Minor Project | Data Science & Machine Learning**  
> Automated music genre clustering using Spotify audio features

---

## 📌 Project Overview

Spotify's recommendation engine groups songs with similar audio characteristics together — this is what powers "Discover Weekly" and "Song Radio". In this project, I replicate a simplified version of that system using a real Spotify dataset.

The goal is to **automatically segment 28,000+ songs into genre clusters** using only their audio features (danceability, energy, tempo, etc.) — no human genre labels needed.

---

## 🗂️ Repository Structure

```
spotify-genre-segmentation/
│
├── Spotify_Genre_Segmentation.ipynb    # Main Jupyter Notebook (full project)
├── spotify_analysis.py                 # Standalone Python script
├── requirements.txt                    # Python dependencies
├── README.md                           # This file
│
└── plots/                              # Generated visualizations
    ├── 01_genre_distribution.png
    ├── 02_subgenre_distribution.png
    ├── 03_audio_feature_histograms.png
    ├── 04_boxplots_by_genre.png
    ├── 05_avg_features_per_genre.png
    ├── 06_energy_vs_danceability.png
    ├── 07_acousticness_vs_valence.png
    ├── 08_track_popularity_distribution.png
    ├── 09_popularity_by_genre.png
    ├── 10_tempo_distribution_by_genre.png
    ├── 11_correlation_matrix.png
    ├── 12_elbow_method.png
    ├── 13_kmeans_clusters_pca.png
    ├── 14_actual_genres_pca.png
    ├── 15_cluster_genre_heatmap.png
    └── 16_avg_features_per_cluster.png
```

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| Source | Spotify Songs Dataset |
| Total Songs | 32,833 (28,351 after cleaning) |
| Genres | 6 (EDM, Pop, Rap, R&B, Latin, Rock) |
| Audio Features | 12 (danceability, energy, key, loudness, mode, speechiness, acousticness, instrumentalness, liveness, valence, tempo, duration_ms) |

### Audio Features Explained

| Feature | What It Measures | Range |
|---------|-----------------|-------|
| **Danceability** | How suitable a track is for dancing | 0.0 – 1.0 |
| **Energy** | Intensity and activity (fast, loud, noisy) | 0.0 – 1.0 |
| **Valence** | Musical positiveness (happy vs. sad) | 0.0 – 1.0 |
| **Acousticness** | Confidence the track is acoustic | 0.0 – 1.0 |
| **Speechiness** | Presence of spoken words | 0.0 – 1.0 |
| **Instrumentalness** | No vocal content | 0.0 – 1.0 |
| **Liveness** | Presence of a live audience | 0.0 – 1.0 |
| **Tempo** | Estimated beats per minute (BPM) | 0 – 240 |
| **Loudness** | Overall loudness in decibels | -60 – 0 dB |

---

## 🔬 Methodology

```
Raw Dataset (32,833 songs)
        ↓
  Data Pre-processing
  (drop NaN, remove duplicates, StandardScaler)
        ↓
  Data Analysis & Visualizations
  (10+ plots for EDA)
        ↓
  Correlation Matrix
  (understand feature relationships)
        ↓
  K-Means Clustering
  (Elbow method → K=6, PCA for 2D viz)
        ↓
  Genre Segmentation Model
  (28,351 songs → 6 clusters)
        ↓
  Recommendation System
  (find similar songs by cluster)
```

---

## 📈 Key Results

### Correlation Findings
- **Energy ↔ Loudness: +0.68** — Louder songs are more energetic
- **Acousticness ↔ Energy: -0.55** — Acoustic songs are less energetic
- **Valence ↔ Danceability: +0.33** — Happier songs are more danceable

### Cluster Results (K=6, Silhouette Score: 0.099)

| Cluster | Size | Dominant Genre | Characteristic |
|---------|------|---------------|----------------|
| 0 | 5,469 | Rock | High energy, low danceability |
| 1 | 3,649 | R&B | High acousticness, moderate energy |
| 2 | 6,300 | Latin | High danceability, high valence |
| 3 | 3,332 | Rap | Highest speechiness |
| 4 | 7,311 | Pop | Balanced features |
| 5 | 2,290 | EDM | Extreme energy, low acousticness |

---

## 🎯 Visualizations

### Genre Distribution
![Genre Distribution](plots/01_genre_distribution.png)

### Audio Feature Distributions
![Audio Features](plots/03_audio_feature_histograms.png)

### Correlation Matrix
![Correlation Matrix](plots/11_correlation_matrix.png)

### K-Means Clusters vs Actual Genres (PCA)
![Clusters](plots/13_kmeans_clusters_pca.png)
![Genres](plots/14_actual_genres_pca.png)

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/spotify-genre-segmentation.git
cd spotify-genre-segmentation
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add the dataset
Place your Spotify dataset Excel file in the project root and rename it `spotify_songs.xlsx`.

### 4. Run the notebook
```bash
jupyter notebook Spotify_Genre_Segmentation.ipynb
```

Or run the standalone script:
```bash
python spotify_analysis.py
```

---

## 🔧 Recommendation System Demo

```python
from spotify_analysis import recommend_songs

# Get 5 songs similar to "Memories"
recommend_songs("Memories - Dillon Francis Remix", df, km_model, scaler, audio_features, n=5)
```

**Output:**
```
Song: 'Memories - Dillon Francis Remix' by Maroon 5
Genre: pop
Assigned to Cluster: 4

Top 5 Similar Songs from Cluster 4:
  1. Blinding Lights — The Weeknd (pop)
  2. Dance Monkey — Tones and I (pop)
  3. Shape of You — Ed Sheeran (pop)
  4. Bad Guy — Billie Eilish (pop)
  5. Señorita — Shawn Mendes (latin)
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| **Python 3.10** | Core language |
| **Pandas** | Data manipulation |
| **NumPy** | Numerical operations |
| **Matplotlib / Seaborn** | Visualizations |
| **Scikit-learn** | K-Means, PCA, StandardScaler |
| **Jupyter Notebook** | Interactive analysis |

---

## 📚 Concepts Used

- **Exploratory Data Analysis (EDA)** — Understanding data through statistics and plots
- **Feature Scaling (StandardScaler)** — Normalizing features for ML
- **K-Means Clustering** — Unsupervised ML algorithm
- **Elbow Method** — Finding optimal number of clusters
- **PCA (Principal Component Analysis)** — Dimensionality reduction for visualization
- **Correlation Analysis** — Understanding feature relationships
- **Content-Based Filtering** — Foundation of recommendation systems

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 👤 Author

**Bharth**  
📧 bharthks29@gmail.com  
🔗 [GitHub](https://github.com/YOUR_USERNAME)

---

*This project was created as a minor project for a Data Science course.*
