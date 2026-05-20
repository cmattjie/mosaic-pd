# utils/metrics.py

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    fowlkes_mallows_score,
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)


# ------------------------- helpers -------------------------

def _impute_nan_median(X: np.ndarray) -> np.ndarray:
    """
    Column-wise median imputation (NaN-safe). If an entire column is NaN,
    fills with 0.0. Returns a float64 copy.
    """
    X = np.asarray(X, dtype=np.float64)
    if not np.isnan(X).any():
        return X
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_imp = X.copy()
    r, c = np.where(np.isnan(X_imp))
    X_imp[r, c] = med[c]
    return X_imp


def _filter_noise(X: np.ndarray, labels: np.ndarray):
    """
    Remove noise points labeled as -1 (DBSCAN/HDBSCAN convention).
    Returns (X_filtered, labels_filtered) or (None, None) if fewer than
    2 clusters remain.
    """
    labels = np.asarray(labels)
    mask = labels != -1
    if mask.sum() == 0:
        return None, None
    Xf = X[mask]
    lf = labels[mask]
    if np.unique(lf).size < 2:
        return None, None
    return Xf, lf


def _safe_silhouette(X: np.ndarray, labels: np.ndarray, metric: str) -> float:
    Xf, lf = _filter_noise(X, labels)
    if Xf is None:
        return float("nan")
    try:
        return float(silhouette_score(Xf, lf, metric=metric))
    except Exception:
        return float("nan")


def _safe_ch(X: np.ndarray, labels: np.ndarray) -> float:
    Xf, lf = _filter_noise(X, labels)
    if Xf is None:
        return float("nan")
    try:
        return float(calinski_harabasz_score(Xf, lf))
    except Exception:
        return float("nan")


def _safe_db(X: np.ndarray, labels: np.ndarray) -> float:
    Xf, lf = _filter_noise(X, labels)
    if Xf is None:
        return float("nan")
    try:
        return float(davies_bouldin_score(Xf, lf))
    except Exception:
        return float("nan")


# ------------------------- public API -------------------------

def compute_supervised_metrics(labels_true, labels_pred):
    """
    Computes supervised clustering metrics that compare predicted labels to ground truth.

    Parameters
    ----------
    labels_true : array-like
        Ground truth labels.
    labels_pred : array-like
        Predicted cluster labels.

    Returns
    -------
    dict
        Dictionary with ARI, NMI, and Fowlkes–Mallows scores.
    """
    metrics = {}
    metrics['Adjusted Rand Index'] = adjusted_rand_score(labels_true, labels_pred)
    metrics['Normalized Mutual Information Score'] = normalized_mutual_info_score(labels_true, labels_pred)
    metrics['Fowlkes-Mallows Score'] = fowlkes_mallows_score(labels_true, labels_pred)
    return metrics


def compute_unsupervised_metrics(X, labels_pred):
    """
    Computes unsupervised clustering validity indices.

    Robust features:
    - NaN-safe: imputes column medians before computing metrics.
    - Noise-safe: excludes samples with label -1 (DBSCAN/HDBSCAN) for metrics
      requiring >= 2 clusters.
    - Adds both Euclidean and Manhattan silhouettes.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Feature data (may contain NaNs).
    labels_pred : array-like, shape (n_samples,)
        Cluster labels (may include -1 for noise).

    Returns
    -------
    dict
        {
          'Silhouette Score': float (euclidean), or NaN,
          'Silhouette Score (L1)': float (manhattan), or NaN,
          'Calinski-Harabasz Score': float, or NaN,
          'Davies-Bouldin Score': float, or NaN,
        }
    """
    X = _impute_nan_median(np.asarray(X))
    labels_pred = np.asarray(labels_pred)

    metrics = {}
    metrics['Silhouette Score'] = _safe_silhouette(X, labels_pred, metric='euclidean')
    metrics['Silhouette Score (L1)'] = _safe_silhouette(X, labels_pred, metric='manhattan')
    metrics['Calinski-Harabasz Score'] = _safe_ch(X, labels_pred)
    metrics['Davies-Bouldin Score'] = _safe_db(X, labels_pred)

    return metrics
