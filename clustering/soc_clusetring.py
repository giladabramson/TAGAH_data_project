import matplotlib
# — use the non‑GUI Agg backend so we never call show() —
matplotlib.use('Agg')

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

def main():
    # 1) Load the data
    df = pd.read_excel('merged_project_data.xlsx')

    # 2) Select features and drop any rows with missing values
    features = [
        'Professional Level Soc',
        'Teamwork Soc',
        'Responsibility Soc',
        'Reliability Soc',
        'Interpersonal Skills Soc',
        'Motivation Soc',
        'Job Fit Soc'
    ]
    X = df[features].dropna()
    idx = X.index

    # 3) Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 4) Elbow: inertia vs. k
    inertias = []
    ks = range(1, 11)
    for k in ks:
        km = KMeans(n_clusters=k, random_state=0)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    plt.figure()
    plt.plot(ks, inertias, 'o-')
    plt.xlabel('k')
    plt.ylabel('Inertia')
    plt.title('Elbow Method')
    plt.tight_layout()
    plt.savefig('elbow.png')
    plt.close()

    # 5) Silhouette: score vs. k
    sil_scores = []
    ks2 = range(2, 11)
    for k in ks2:
        km = KMeans(n_clusters=k, random_state=0)
        labels = km.fit_predict(X_scaled)
        sil_scores.append(silhouette_score(X_scaled, labels))

    plt.figure()
    plt.plot(ks2, sil_scores, 'o-')
    plt.xlabel('k')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Analysis')
    plt.tight_layout()
    plt.savefig('silhouette.png')
    plt.close()

    # 6) Pick best k
    optimal_k = ks2[np.argmax(sil_scores)]
    print(f'Optimal k (highest silhouette): {optimal_k}')

    # 7) Final clustering
    km_final = KMeans(n_clusters=optimal_k, random_state=0)
    labels = km_final.fit_predict(X_scaled)

    # 8) Attach cluster labels
    df.loc[idx, 'Cluster'] = labels
    df['Cluster'] = df['Cluster'].astype('Int64')

    # 9) Summary
    print('\nCluster sizes:')
    print(df['Cluster'].value_counts(dropna=False))

    print('\nSample of clustered data:')
    print(df[features + ['Cluster']].head(10))

    # 10) Centroids in original scale
    centroids = scaler.inverse_transform(km_final.cluster_centers_)
    centroids_df = pd.DataFrame(centroids, columns=features)
    print('\nCentroids:')
    print(centroids_df)

    # 11) 2D PCA plot
    pca = PCA(n_components=2)
    proj = pca.fit_transform(X_scaled)
    plt.figure(figsize=(6,5))
    plt.scatter(proj[:,0], proj[:,1], c=labels, cmap='tab10', alpha=0.7)
    plt.xlabel('PC1'); plt.ylabel('PC2')
    plt.title('Clusters via PCA')
    plt.tight_layout()
    plt.savefig('pca.png')
    plt.close()

if __name__ == '__main__':
    main()
