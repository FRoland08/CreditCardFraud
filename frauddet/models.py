# frauddet/models.py
from typing import Dict, Tuple, Optional

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM


# -------------------------
# K-Means
# -------------------------
def kmeans_train(X_train: np.ndarray, k: int = 2) -> KMeans:
    """Train K-Means model."""
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(X_train)
    return km


def kmeans_scores_test(model: KMeans, X_test: np.ndarray) -> np.ndarray:
    """Compute anomaly scores as distance to nearest cluster center."""
    labels = model.predict(X_test)
    centers = model.cluster_centers_
    dists = np.linalg.norm(X_test - centers[labels], axis=1)
    return dists


# -------------------------
# DBSCAN
# -------------------------
def dbscan_train(
    X_train: np.ndarray,
    eps: float = 3.5,
    min_samples: int = 60,
) -> Tuple[DBSCAN, np.ndarray]:
    """Train DBSCAN and return fitted model and training labels."""
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels_train = db.fit_predict(X_train)
    return db, labels_train


def dbscan_predict_test(
    X_train: np.ndarray,
    eps: float,
    min_samples: int,
    X_test: np.ndarray,
    batch_size: int = 10000,
) -> np.ndarray:
    """
    Predict anomalies on test set using a nearest-neighbors within radius approach,
    mirroring DBSCAN's notion of core/neighbor density.
    """
    nn = NearestNeighbors(radius=eps, algorithm="auto").fit(X_train)
    n_test = len(X_test)
    predictions = np.zeros(n_test, dtype=int)
    n_batches = (n_test + batch_size - 1) // batch_size

    for i in range(n_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, n_test)
        batch = X_test[start_idx:end_idx]
        ind_list = nn.radius_neighbors(batch, return_distance=False)
        counts = np.array([len(ix) for ix in ind_list])
        predictions[start_idx:end_idx] = (counts < min_samples).astype(int)

    return predictions


# -------------------------
# Isolation Forest & OCSVM
# -------------------------
def isolation_forest_train(
    X_train: np.ndarray, contamination: float = 0.002, n_jobs: int = -1
) -> IsolationForest:
    """Train Isolation Forest model."""
    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=n_jobs,
    )
    iso.fit(X_train)
    return iso


def ocsvm_train(X_train: np.ndarray, nu: float = 0.002) -> OneClassSVM:
    """Train One-Class SVM model."""
    svm = OneClassSVM(nu=nu, kernel="rbf", gamma="scale")
    svm.fit(X_train)
    return svm


# -------------------------
# Supervised Random Forest
# -------------------------
def random_forest_train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 500,
    max_depth: Optional[int] = None,
    class_weight: Optional[str] = "balanced_subsample",
    n_jobs: int = -1,
) -> RandomForestClassifier:
    """Train a supervised Random Forest classifier."""
    cw = None if (class_weight is None or str(class_weight).lower() == "none") else class_weight
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=cw,
        n_jobs=n_jobs,
        random_state=42,
    )
    rf.fit(X_train, y_train)
    return rf


# -------------------------
# Elbow & Silhouette for KMeans
# -------------------------
def elbow_and_silhouette(
    X: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    sil_sample_size: int = 5000,
    sil_on_pca: bool = True,
    sil_pca_components: int = 10,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Run elbow and silhouette analysis for K-Means."""
    X_for_sil = X
    if sil_on_pca:
        _pca = PCA(n_components=sil_pca_components)
        X_for_sil = _pca.fit_transform(X)

    inertias: Dict[int, float] = {}
    silhouettes: Dict[int, float] = {}

    print(f"Running K-Means elbow analysis (K={k_min} to {k_max})...")

    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, max_iter=300, random_state=42)
        labels = km.fit_predict(X)
        inertias[k] = float(km.inertia_)

        try:
            s = silhouette_score(
                X_for_sil,
                labels,
                sample_size=min(sil_sample_size, len(X_for_sil)),
                random_state=42,
            )
        except Exception:
            s = float("nan")
        silhouettes[k] = s

        print(f"  K={k}: Inertia={inertias[k]:.2f}, Silhouette={s:.4f}")

    return inertias, silhouettes
