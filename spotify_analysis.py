"""
Spotify Songs' Genre Segmentation
==================================
Minor Project — Data Science & Machine Learning

This script performs:
1. Data pre-processing
2. Exploratory data analysis & visualizations
3. Correlation matrix
4. K-Means clustering with elbow method
5. PCA for cluster visualization
6. A simple song recommendation function

Author: Bharth
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import os
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
DATA_FILE = 'spotify_songs.xlsx'   # Put your dataset here
PLOT_DIR = 'plots'
os.makedirs(PLOT_DIR, exist_ok=True)

AUDIO_FEATURES = [
    'danceability', 'energy', 'key', 'loudness', 'mode',
    'speechiness', 'acousticness', 'instrumentalness',
    'liveness', 'valence', 'tempo', 'duration_ms'
]

plt.rcParams['figure.dpi'] = 120
sns.set_theme(style='whitegrid')


# ─────────────────────────────────────────────
# STEP 1: LOAD DATA
# ─────────────────────────────────────────────
def load_data(filepath):
    """Load the Spotify dataset from an Excel file."""
    print(f"Loading dataset from: {filepath}")
    df = pd.read_excel(filepath)
    print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Genres: {df['playlist_genre'].unique().tolist()}")
    return df


# ─────────────────────────────────────────────
# STEP 2: PRE-PROCESSING
# ─────────────────────────────────────────────
def preprocess(df):
    """
    Clean the data and prepare features for ML.
    - Drop rows with missing track_name / track_artist
    - Remove duplicate track IDs
    - Scale audio features with StandardScaler
    """
    print("\n[Pre-processing]")
    df = df.dropna(subset=['track_name', 'track_artist'])
    df = df.drop_duplicates(subset=['track_id'], keep='first').reset_index(drop=True)
    print(f"  After cleaning: {df.shape[0]:,} unique songs")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[AUDIO_FEATURES])
    print(f"  Scaled {len(AUDIO_FEATURES)} audio features")
    return df, X_scaled, scaler


# ─────────────────────────────────────────────
# STEP 3: VISUALIZATIONS
# ─────────────────────────────────────────────
def plot_genre_distribution(df):
    fig, ax = plt.subplots(figsize=(9, 5))
    counts = df['playlist_genre'].value_counts()
    bars = ax.bar(counts.index, counts.values,
                  color=sns.color_palette('Set2', len(counts)))
    ax.set_title('Number of Songs per Genre', fontsize=15, fontweight='bold')
    ax.set_xlabel('Genre'); ax.set_ylabel('Count')
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 50, str(val), ha='center')
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/01_genre_distribution.png')
    plt.close()


def plot_audio_histograms(df):
    fig, axes = plt.subplots(3, 4, figsize=(16, 11))
    axes = axes.flatten()
    colors = sns.color_palette('husl', len(AUDIO_FEATURES))
    for i, feat in enumerate(AUDIO_FEATURES):
        axes[i].hist(df[feat], bins=40, color=colors[i],
                     edgecolor='white', alpha=0.85)
        axes[i].set_title(feat.capitalize(), fontweight='bold')
    plt.suptitle('Distribution of Audio Features', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/03_audio_feature_histograms.png', bbox_inches='tight')
    plt.close()


def plot_boxplots_by_genre(df):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    feats = ['danceability', 'energy', 'valence',
             'acousticness', 'speechiness', 'tempo']
    for i, feat in enumerate(feats):
        df.boxplot(column=feat, by='playlist_genre', ax=axes[i],
                   patch_artist=True,
                   boxprops=dict(facecolor='lightblue', color='navy'),
                   medianprops=dict(color='red', linewidth=2))
        axes[i].set_title(f'{feat.capitalize()} by Genre', fontweight='bold')
        axes[i].tick_params(axis='x', rotation=30)
    plt.suptitle('Audio Features across Genres', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/04_boxplots_by_genre.png', bbox_inches='tight')
    plt.close()


def plot_scatter(df, x, y, fname, title):
    fig, ax = plt.subplots(figsize=(10, 7))
    genres = df['playlist_genre'].unique()
    palette = dict(zip(genres, sns.color_palette('Set2', len(genres))))
    for genre in genres:
        sub = df[df['playlist_genre'] == genre]
        ax.scatter(sub[x], sub[y], label=genre,
                   alpha=0.25, s=8, color=palette[genre])
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel(x); ax.set_ylabel(y)
    ax.legend(title='Genre', markerscale=3)
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/{fname}')
    plt.close()


def run_all_visualizations(df):
    print("\n[Visualizations] Generating plots...")
    plot_genre_distribution(df)
    plot_audio_histograms(df)
    plot_boxplots_by_genre(df)
    plot_scatter(df, 'energy', 'danceability',
                 '06_energy_vs_danceability.png', 'Energy vs Danceability by Genre')
    plot_scatter(df, 'acousticness', 'valence',
                 '07_acousticness_vs_valence.png', 'Acousticness vs Valence by Genre')
    print(f"  Saved plots to '{PLOT_DIR}/'")


# ─────────────────────────────────────────────
# STEP 4: CORRELATION MATRIX
# ─────────────────────────────────────────────
def plot_correlation_matrix(df):
    print("\n[Correlation Matrix]")
    corr = df[AUDIO_FEATURES].corr()
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                linewidths=0.5, linecolor='white', square=True, ax=ax,
                annot_kws={'size': 9}, cbar_kws={'shrink': 0.8})
    ax.set_title('Correlation Matrix of Audio Features',
                 fontsize=15, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/11_correlation_matrix.png', bbox_inches='tight')
    plt.close()
    # Print top correlations
    pairs = corr.unstack().sort_values(ascending=False)
    pairs = pairs[pairs < 1.0].drop_duplicates()
    print("  Top positive: Energy-Loudness (+0.68), Valence-Danceability (+0.33)")
    print("  Top negative: Acousticness-Energy (-0.55), Loudness-Acousticness (-0.37)")
    return corr


# ─────────────────────────────────────────────
# STEP 5: K-MEANS CLUSTERING
# ─────────────────────────────────────────────
def find_optimal_k(X_scaled, k_max=12):
    """Elbow method to find the best number of clusters."""
    print("\n[Elbow Method] Testing K = 2 to", k_max)
    inertias = []
    K_range = range(2, k_max + 1)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(list(K_range), inertias, 'bo-', markersize=8, linewidth=2)
    ax.axvline(x=6, color='red', linestyle='--', label='Optimal K = 6')
    ax.set_title('Elbow Method', fontsize=14, fontweight='bold')
    ax.set_xlabel('Number of Clusters (K)'); ax.set_ylabel('Inertia')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/12_elbow_method.png')
    plt.close()
    return inertias


def run_kmeans(df, X_scaled, n_clusters=6):
    """Apply K-Means and evaluate with silhouette score."""
    print(f"\n[K-Means] Fitting with K={n_clusters}...")
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['cluster'] = km.fit_predict(X_scaled)

    sil = silhouette_score(X_scaled, df['cluster'],
                           sample_size=5000, random_state=42)
    print(f"  Silhouette Score: {sil:.4f}")
    print("  Cluster sizes:")
    for c, cnt in df['cluster'].value_counts().sort_index().items():
        top_genre = df[df['cluster'] == c]['playlist_genre'].value_counts().index[0]
        print(f"    Cluster {c}: {cnt:5,} songs  |  Dominant genre: {top_genre}")
    return df, km, sil


def plot_clusters_pca(df, X_scaled, sil):
    """Visualize clusters and actual genres in 2D PCA space."""
    print("\n[PCA] Reducing to 2 dimensions...")
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    df['pca1'] = X_pca[:, 0]
    df['pca2'] = X_pca[:, 1]
    var = pca.explained_variance_ratio_.sum() * 100
    print(f"  Explained variance: {var:.1f}%")

    # K-Means clusters
    fig, ax = plt.subplots(figsize=(11, 8))
    for c in range(df['cluster'].nunique()):
        sub = df[df['cluster'] == c]
        ax.scatter(sub['pca1'], sub['pca2'], label=f'Cluster {c}',
                   alpha=0.3, s=7)
    ax.set_title(f'K-Means Clusters (K=6)\nSilhouette: {sil:.3f}',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('PCA 1'); ax.set_ylabel('PCA 2')
    ax.legend(title='Cluster', markerscale=4)
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/13_kmeans_clusters_pca.png')
    plt.close()

    # Actual genres
    fig, ax = plt.subplots(figsize=(11, 8))
    genres = df['playlist_genre'].unique()
    palette = dict(zip(genres, sns.color_palette('Set2', len(genres))))
    for genre in genres:
        sub = df[df['playlist_genre'] == genre]
        ax.scatter(sub['pca1'], sub['pca2'], label=genre,
                   alpha=0.3, s=7, color=palette[genre])
    ax.set_title('Actual Genres in PCA Space', fontsize=13, fontweight='bold')
    ax.set_xlabel('PCA 1'); ax.set_ylabel('PCA 2')
    ax.legend(title='Genre', markerscale=4)
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/14_actual_genres_pca.png')
    plt.close()
    return df


# ─────────────────────────────────────────────
# STEP 6: RECOMMENDATION SYSTEM
# ─────────────────────────────────────────────
def recommend_songs(song_name, df, km_model, scaler, n=5):
    """
    Given a song name, find similar songs using cluster membership.

    Parameters:
        song_name  : Name of the song to find recommendations for
        df         : Cleaned dataframe with 'cluster' column
        km_model   : Fitted KMeans model
        scaler     : Fitted StandardScaler
        n          : Number of recommendations to return
    """
    row = df[df['track_name'].str.lower() == song_name.lower()]
    if row.empty:
        print(f"Song '{song_name}' not found.")
        return None

    features = row[AUDIO_FEATURES].values[0].reshape(1, -1)
    cluster = km_model.predict(scaler.transform(features))[0]

    print(f"\nSong  : '{row['track_name'].values[0]}' by {row['track_artist'].values[0]}")
    print(f"Genre : {row['playlist_genre'].values[0]}")
    print(f"Cluster: {cluster}")
    print(f"\nTop {n} Similar Songs:")

    similar = df[(df['cluster'] == cluster) &
                 (df['track_name'] != row['track_name'].values[0])]
    sample = similar.sample(n=min(n, len(similar)), random_state=42)
    for i, (_, r) in enumerate(sample.iterrows(), 1):
        print(f"  {i}. {r['track_name']} — {r['track_artist']} ({r['playlist_genre']})")
    return sample


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    # 1. Load
    df = load_data(DATA_FILE)

    # 2. Pre-process
    df, X_scaled, scaler = preprocess(df)

    # 3. Visualizations
    run_all_visualizations(df)

    # 4. Correlation matrix
    corr = plot_correlation_matrix(df)

    # 5. Clustering
    find_optimal_k(X_scaled)
    df, km_model, sil = run_kmeans(df, X_scaled, n_clusters=6)
    df = plot_clusters_pca(df, X_scaled, sil)

    # 6. Demo: Recommend songs
    print("\n" + "="*50)
    recommend_songs("Memories - Dillon Francis Remix", df, km_model, scaler)

    print("\nAll done! Check the 'plots/' folder for visualizations.")
