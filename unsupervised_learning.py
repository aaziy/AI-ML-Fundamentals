"""
AI Assignment 02: Unsupervised Learning
Clustering and dimensionality reduction algorithms

Topics:
- K-Means Clustering
- Hierarchical Clustering
- DBSCAN
- Principal Component Analysis (PCA)
- t-SNE for Visualization
- Anomaly Detection
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_circles, load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.ensemble import IsolationForest

# Clustering algorithms
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, SpectralClustering

# ============================================================================
# 1. CLUSTERING ALGORITHMS
# ============================================================================

class ClusteringDemo:
    """✓ Complete clustering examples"""
    
    @staticmethod
    def kmeans_clustering():
        """✓ K-Means: Simple and effective"""
        print("\n" + "="*70)
        print("K-MEANS CLUSTERING")
        print("="*70)
        
        # Generate synthetic data
        X, _ = make_blobs(n_samples=300, centers=3, n_features=2,
                         cluster_std=0.8, random_state=42)
        
        # Try different K values
        print("\nTesting different K values:")
        print("K\tInertia\t\tSilhouette\tDavies-Bouldin")
        print("-" * 60)
        
        for k in [2, 3, 4, 5, 6]:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            clusters = kmeans.fit_predict(X)
            
            inertia = kmeans.inertia_
            silhouette = silhouette_score(X, clusters)
            davies_bouldin = davies_bouldin_score(X, clusters)
            
            print(f"{k}\t{inertia:.1f}\t\t{silhouette:.4f}\t\t{davies_bouldin:.4f}")
        
        print("\nAlgorithm:")
        print("1. Initialize K random centroids")
        print("2. Assign each point to nearest centroid")
        print("3. Update centroid as mean of assigned points")
        print("4. Repeat until convergence")
        
        # Show optimal K
        print("\n✓ K=3 seems optimal (elbow in inertia, high silhouette)")
    
    @staticmethod
    def kmeans_elbow_method():
        """✓ Elbow Method to find optimal K"""
        print("\n" + "="*70)
        print("ELBOW METHOD FOR OPTIMAL K")
        print("="*70)
        
        X, _ = make_blobs(n_samples=300, centers=3, n_features=2, random_state=42)
        
        inertias = []
        silhouettes = []
        K_range = range(1, 11)
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            clusters = kmeans.fit_predict(X)
            inertias.append(kmeans.inertia_)
            
            if k > 1:
                silhouettes.append(silhouette_score(X, clusters))
            else:
                silhouettes.append(0)
        
        print("\nInertia values (sum of squared distances):")
        for k, inertia in zip(K_range, inertias):
            print(f"K={k}: {inertia:.1f}")
        
        print("\nLook for 'elbow' where inertia decrease slows down")
        print("Typically around K=3 in this dataset")
    
    @staticmethod
    def hierarchical_clustering():
        """✓ Hierarchical Clustering: Bottom-up"""
        print("\n" + "="*70)
        print("HIERARCHICAL CLUSTERING")
        print("="*70)
        
        X, _ = make_blobs(n_samples=100, centers=3, n_features=2,
                         cluster_std=0.8, random_state=42)
        
        linkages = ['ward', 'complete', 'average', 'single']
        
        print("\nTesting different linkage methods:")
        print("Linkage\t\tSilhouette\tDavies-Bouldin")
        print("-" * 50)
        
        for linkage in linkages:
            model = AgglomerativeClustering(n_clusters=3, linkage=linkage)
            clusters = model.fit_predict(X)
            
            silhouette = silhouette_score(X, clusters)
            davies_bouldin = davies_bouldin_score(X, clusters)
            
            print(f"{linkage:15}\t{silhouette:.4f}\t\t{davies_bouldin:.4f}")
        
        print("\nLinkage methods:")
        print("- ward: Minimizes variance (most common)")
        print("- complete: Maximum distance between clusters")
        print("- average: Average distance between clusters")
        print("- single: Minimum distance between clusters")
    
    @staticmethod
    def dbscan_clustering():
        """✓ DBSCAN: Density-based clustering"""
        print("\n" + "="*70)
        print("DBSCAN (DENSITY-BASED CLUSTERING)")
        print("="*70)
        
        # Create data with different densities
        X, _ = make_blobs(n_samples=300, centers=3, n_features=2,
                         cluster_std=0.6, random_state=42)
        
        # Normalize features
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        
        print("\nTesting different parameters:")
        print("eps\tmin_samples\tClusters\tNoise\tSilhouette")
        print("-" * 60)
        
        params = [(0.3, 5), (0.3, 10), (0.5, 5), (0.5, 10)]
        
        for eps, min_samples in params:
            model = DBSCAN(eps=eps, min_samples=min_samples)
            clusters = model.fit_predict(X)
            
            n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
            n_noise = list(clusters).count(-1)
            
            # Silhouette only for clusters >= 2
            if n_clusters > 1:
                silhouette = silhouette_score(X, clusters)
            else:
                silhouette = 0
            
            print(f"{eps}\t{min_samples}\t\t{n_clusters}\t\t{n_noise}\t\t{silhouette:.4f}")
        
        print("\nAdvantages:")
        print("✓ Finds arbitrary-shaped clusters")
        print("✓ Identifies outliers as noise (-1)")
        print("✓ No need to specify number of clusters")
        
        print("\nParameters:")
        print("- eps: Radius of neighborhood")
        print("- min_samples: Points in neighborhood to form cluster")
    
    @staticmethod
    def spectral_clustering():
        """✓ Spectral Clustering: Works with non-convex shapes"""
        print("\n" + "="*70)
        print("SPECTRAL CLUSTERING")
        print("="*70)
        
        # Create non-convex clusters
        X, _ = make_circles(n_samples=300, noise=0.05, random_state=42)
        
        # Standard K-Means fails on this data
        kmeans = KMeans(n_clusters=2, random_state=42)
        km_clusters = kmeans.fit_predict(X)
        km_silhouette = silhouette_score(X, km_clusters)
        
        # Spectral Clustering handles it better
        spectral = SpectralClustering(n_clusters=2, affinity='nearest_neighbors',
                                     assign_labels='kmeans', random_state=42)
        spec_clusters = spectral.fit_predict(X)
        spec_silhouette = silhouette_score(X, spec_clusters)
        
        print(f"K-Means silhouette: {km_silhouette:.4f}")
        print(f"Spectral silhouette: {spec_silhouette:.4f}")
        print("\n✓ Spectral performs better on non-convex data")

# ============================================================================
# 2. DIMENSIONALITY REDUCTION
# ============================================================================

class DimensionalityReductionDemo:
    """✓ Dimensionality reduction techniques"""
    
    @staticmethod
    def pca_explained_variance():
        """✓ PCA: Reduce dimensions while preserving variance"""
        print("\n" + "="*70)
        print("PRINCIPAL COMPONENT ANALYSIS (PCA)")
        print("="*70)
        
        iris = load_iris()
        X = iris.data
        
        # Apply PCA with all components
        pca = PCA()
        pca.fit(X)
        
        explained_var = pca.explained_variance_ratio_
        cumsum = np.cumsum(explained_var)
        
        print("\nExplained variance by component:")
        print("Component\tVariance\tCumulative")
        print("-" * 45)
        for i, (var, cum) in enumerate(zip(explained_var, cumsum)):
            print(f"{i+1}\t\t{var:.4f}\t\t{cum:.4f}")
        
        # How many components for 95% variance?
        n_components = np.argmax(cumsum >= 0.95) + 1
        print(f"\nComponents needed for 95% variance: {n_components}")
        print(f"Original features: {X.shape[1]}")
        print(f"Reduction: {X.shape[1]} → {n_components} ({n_components/X.shape[1]*100:.1f}%)")
    
    @staticmethod
    def pca_application():
        """✓ Reduce to 2D for visualization"""
        print("\n" + "="*70)
        print("PCA FOR VISUALIZATION")
        print("="*70)
        
        iris = load_iris()
        X = iris.data
        
        # Reduce to 2D
        pca = PCA(n_components=2)
        X_reduced = pca.fit_transform(X)
        
        print(f"Original shape: {X.shape}")
        print(f"Reduced shape: {X_reduced.shape}")
        print(f"Variance explained: {pca.explained_variance_ratio_.sum():.4f}")
        print(f"Principal components:\n{pca.components_}")
        
        print("\nFirst 5 samples (original vs reduced):")
        print(f"Original: {X[0]}")
        print(f"Reduced: {X_reduced[0]}")
        
        print("\n✓ Can now visualize 4D data in 2D")
        print("✓ Variance in reduced space: {:.1f}%".format(
            pca.explained_variance_ratio_.sum() * 100))
    
    @staticmethod
    def tsne_visualization():
        """✓ t-SNE: Better visualization than PCA"""
        print("\n" + "="*70)
        print("t-SNE (t-DISTRIBUTED SNE)")
        print("="*70)
        
        iris = load_iris()
        X = iris.data
        
        # Standardize features
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        
        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
        X_tsne = tsne.fit_transform(X)
        
        print(f"Original shape: {X.shape}")
        print(f"t-SNE shape: {X_tsne.shape}")
        
        print("\nCharacteristics:")
        print("✓ Better separation of clusters than PCA")
        print("✓ Preserves local structure (nearby points stay nearby)")
        print("✗ Computationally expensive")
        print("✗ Non-deterministic (variable results)")
        print("✗ Not suitable for new data (must recompute)")
    
    @staticmethod
    def incremental_pca():
        """✓ Incremental PCA for large datasets"""
        print("\n" + "="*70)
        print("INCREMENTAL PCA (FOR LARGE DATASETS)")
        print("="*70)
        
        from sklearn.decomposition import IncrementalPCA
        
        # Simulate large dataset
        X = np.random.randn(1000, 100)
        
        # Standard PCA
        pca = PCA(n_components=10)
        pca.fit(X)
        
        # Incremental PCA (batch processing)
        ipca = IncrementalPCA(n_components=10, batch_size=10)
        ipca.fit(X)
        
        print("Standard PCA: Load entire dataset into memory")
        print("Incremental PCA: Process in batches (memory efficient)")
        print("\nBoth produce same results:")
        print(f"Standard PCA variance: {pca.explained_variance_ratio_.sum():.4f}")
        print(f"Incremental PCA variance: {ipca.explained_variance_ratio_.sum():.4f}")

# ============================================================================
# 3. ANOMALY DETECTION
# ============================================================================

class AnomalyDetectionDemo:
    """✓ Anomaly detection techniques"""
    
    @staticmethod
    def isolation_forest():
        """✓ Isolation Forest: Unsupervised anomaly detection"""
        print("\n" + "="*70)
        print("ISOLATION FOREST")
        print("="*70)
        
        # Generate data with outliers
        X_normal, _ = make_blobs(n_samples=300, centers=1, n_features=2,
                                cluster_std=0.5, random_state=42)
        
        # Add some outliers
        X_outliers = np.random.uniform(-10, 10, (20, 2))
        X = np.vstack([X_normal, X_outliers])
        
        # Detect anomalies
        model = IsolationForest(contamination=0.06, random_state=42)
        predictions = model.fit_predict(X)
        anomaly_scores = model.score_samples(X)
        
        n_anomalies = (predictions == -1).sum()
        print(f"Normal points: {(predictions == 1).sum()}")
        print(f"Anomalies detected: {n_anomalies}")
        print(f"Anomaly scores (lower = more anomalous):")
        print(f"  Min: {anomaly_scores.min():.4f}")
        print(f"  Max: {anomaly_scores.max():.4f}")
        
        print("\nHow it works:")
        print("1. Build isolation trees")
        print("2. Anomalies require fewer splits to isolate")
        print("3. Lower average path length = anomaly")
        
        print("\nAdvantages:")
        print("✓ No assumptions about data distribution")
        print("✓ Efficient for high-dimensional data")
        print("✓ No need for distance calculations")
    
    @staticmethod
    def density_based_anomaly():
        """✓ Local Outlier Factor (LOF)"""
        print("\n" + "="*70)
        print("LOCAL OUTLIER FACTOR (LOF)")
        print("="*70)
        
        from sklearn.neighbors import LocalOutlierFactor
        
        X_normal, _ = make_blobs(n_samples=200, centers=1, cluster_std=0.5,
                                n_features=2, random_state=42)
        X_outliers = np.random.uniform(-8, 8, (15, 2))
        X = np.vstack([X_normal, X_outliers])
        
        lof = LocalOutlierFactor(n_neighbors=20)
        predictions = lof.fit_predict(X)
        anomaly_scores = lof.negative_outlier_factor_
        
        n_anomalies = (predictions == -1).sum()
        print(f"Anomalies detected: {n_anomalies}")
        print(f"Anomaly scores (higher = more anomalous):")
        print(f"  Min: {anomaly_scores.min():.4f}")
        print(f"  Max: {anomaly_scores.max():.4f}")
        
        print("\nHow it works:")
        print("1. Calculate local density for each point")
        print("2. Compare with neighbors' densities")
        print("3. Low local density = anomaly")
        
        print("\nAdvantages:")
        print("✓ Detects local anomalies")
        print("✓ Works with varying density regions")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("UNSUPERVISED LEARNING: Clustering & Dimensionality Reduction")
    print("="*70)
    
    # Clustering examples
    print("\n\n" + "CLUSTERING ALGORITHMS".center(70))
    clustering = ClusteringDemo()
    clustering.kmeans_clustering()
    clustering.kmeans_elbow_method()
    clustering.hierarchical_clustering()
    clustering.dbscan_clustering()
    clustering.spectral_clustering()
    
    # Dimensionality reduction
    print("\n\n" + "DIMENSIONALITY REDUCTION".center(70))
    dimreduction = DimensionalityReductionDemo()
    dimreduction.pca_explained_variance()
    dimreduction.pca_application()
    dimreduction.tsne_visualization()
    dimreduction.incremental_pca()
    
    # Anomaly detection
    print("\n\n" + "ANOMALY DETECTION".center(70))
    anomaly = AnomalyDetectionDemo()
    anomaly.isolation_forest()
    anomaly.density_based_anomaly()
    
    print("\n" + "="*70)
    print("KEY TAKEAWAYS")
    print("="*70)
    print("✓ K-Means for spherical clusters")
    print("✓ DBSCAN for arbitrary shapes and outliers")
    print("✓ PCA for dimensionality reduction")
    print("✓ t-SNE for visualization")
    print("✓ Isolation Forest for anomaly detection")
    print("✓ Always scale features before clustering")
    print("="*70 + "\n")
