import os
import numpy as np
import pandas as pd

# Clustering
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import KMeans, AgglomerativeClustering, SpectralClustering, DBSCAN
from sklearn.mixture import GaussianMixture
import hdbscan

# DR
from sklearn.decomposition import PCA, NMF
from sklearn.manifold import TSNE
try:
    import umap  # umap-learn
except Exception:
    umap = None

# other

import torch

# project utils
from .data import get_data, preprocess_data, correction, replicate_preprocess, save_gmm_probabilities
from .autoencoder import Train_Autoencoder
from .array_plot import gmm_probabilities
from .path_tags import (
    _scaler_dir_for,
    _datasets_tag,
)

# ---------------- internal helpers ----------------

def _reindex_to_patno_order(X: np.ndarray, ids: np.ndarray, patno_order: np.ndarray) -> np.ndarray:
    """Reindex rows of X to exactly match patno_order (no sorting)."""
    ids = np.asarray(ids, dtype=str)
    patno_order = np.asarray(patno_order, dtype=str)
    if set(ids) != set(patno_order):
        missing = set(patno_order) - set(ids)
        extra   = set(ids) - set(patno_order)
        raise AssertionError(f"PATNO mismatch. Missing={missing} Extra={extra}")
    pos = {pid: i for i, pid in enumerate(ids)}
    order_idx = np.fromiter((pos[pid] for pid in patno_order), dtype=np.int64, count=len(patno_order))
    return X[order_idx]



# ---------------- L1 utilities & models ----------------

def _impute_nan_with_median(X: np.ndarray) -> np.ndarray:
    """Column-wise median imputation (NaN-safe). Returns a COPY in float64."""
    X = np.asarray(X, dtype=np.float64)
    if not np.isnan(X).any():
        return X
    med = np.nanmedian(X, axis=0)
    # if a feature is all-NaN, fall back to 0
    med = np.where(np.isfinite(med), med, 0.0)
    X_imp = X.copy()
    inds = np.where(np.isnan(X_imp))
    X_imp[inds] = np.take(med, inds[1])
    return X_imp

def _manhattan_distances(X, Y):
    """Compute pairwise L1 distances between rows of X and rows of Y. Returns [len(X), len(Y)]."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    return np.sum(np.abs(X[:, None, :] - Y[None, :, :]), axis=2)


def _weighted_median(values, weights):
    """Weighted median for 1D arrays. Assumes non-negative weights. Returns scalar."""
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.size == 0:
        return np.nan
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w)
    cutoff = 0.5 * np.sum(w)
    idx = np.searchsorted(cdf, cutoff, side="left")
    idx = min(idx, len(v) - 1)
    return v[idx]


class KMedianClustering:
    """
    L1 analogue of k-means: centers are coordinate-wise medians.
    NaN-safe: imputes column medians inside fit/predict.
    """
    def __init__(self, n_clusters=3, n_init=10, max_iter=300, tol=1e-4, random_state=None):
        self.n_clusters = int(n_clusters)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = random_state
        self.cluster_centers_ = None
        self.inertia_ = None
        self.labels_ = None

    def _init_centers(self, X, rng):
        if X.shape[0] < self.n_clusters:
            raise ValueError(f"k-medians: n_samples ({X.shape[0]}) < n_clusters ({self.n_clusters})")
        idx = rng.choice(X.shape[0], size=self.n_clusters, replace=False)
        return X[idx].copy()

    def _fit_once(self, X, rng):
        centers = self._init_centers(X, rng)
        prev_cost = np.inf
        for _ in range(self.max_iter):
            dists = _manhattan_distances(X, centers)
            # If any NaNs survived, bail
            if not np.isfinite(dists).all():
                break
            labels = np.argmin(dists, axis=1)

            new_centers = np.zeros_like(centers)
            for k in range(self.n_clusters):
                mask = (labels == k)
                if not np.any(mask):
                    # Reseed empty cluster to farthest point
                    far_idx = np.argmax(np.min(dists, axis=1))
                    new_centers[k] = X[far_idx]
                else:
                    new_centers[k] = np.nanmedian(X[mask], axis=0)

            centers = new_centers
            d2 = _manhattan_distances(X, centers)
            if not np.isfinite(d2).all():
                break
            cost = np.sum(np.min(d2, axis=1))
            if prev_cost - cost < self.tol * max(1.0, prev_cost):
                prev_cost = cost
                break
            prev_cost = cost

        inertia = np.sum(np.min(_manhattan_distances(X, centers), axis=1))
        return centers, inertia, np.argmin(_manhattan_distances(X, centers), axis=1)

    def fit(self, X):
        X = _impute_nan_with_median(X)
        rng = np.random.default_rng(self.random_state)
        best_centers, best_inertia, best_labels = None, np.inf, None
        n_trials = max(1, self.n_init)
        for _ in range(n_trials):
            centers, inertia, labels = self._fit_once(X, rng)
            if np.isfinite(inertia) and (inertia < best_inertia):
                best_centers, best_inertia, best_labels = centers, inertia, labels

        # Defensive fallback: ensure centers are set
        if best_centers is None:
            best_centers = self._init_centers(X, rng)
            best_labels = np.argmin(_manhattan_distances(X, best_centers), axis=1)
            best_inertia = np.sum(np.min(_manhattan_distances(X, best_centers), axis=1))

        self.cluster_centers_ = best_centers
        self.inertia_ = float(best_inertia)
        self.labels_ = best_labels
        return self

    def predict(self, X):
        X = _impute_nan_with_median(X)
        if self.cluster_centers_ is None:
            raise ValueError("KMedianClustering: model is not fitted yet.")
        dists = _manhattan_distances(X, self.cluster_centers_)
        return np.argmin(dists, axis=1)


class KMedoidsClustering:
    """
    PAM-like k-medoids using L1 distance. Medoids are actual data points.
    NaN-safe: imputes column medians inside fit/predict.
    """
    def __init__(self, n_clusters=3, max_iter=300, n_init=10, random_state=None):
        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.n_init = int(n_init)
        self.random_state = random_state
        self.medoid_indices_ = None
        self.cluster_centers_ = None
        self.inertia_ = None
        self.labels_ = None

    def _init_medoids(self, n, rng):
        if n < self.n_clusters:
            raise ValueError(f"k-medoids: n_samples ({n}) < n_clusters ({self.n_clusters})")
        return rng.choice(n, size=self.n_clusters, replace=False)

    def _fit_once(self, X, rng):
        n = X.shape[0]
        medoid_idx = self._init_medoids(n, rng)
        D = _manhattan_distances(X, X)
        prev_total = np.inf
        for _ in range(self.max_iter):
            if not np.isfinite(D).all():
                break
            assign = np.argmin(D[:, medoid_idx], axis=1)
            total = np.sum(D[np.arange(n), medoid_idx[assign]])
            improved = False

            for i in range(self.n_clusters):
                for h in range(n):
                    if h in medoid_idx:
                        continue
                    trial_idx = medoid_idx.copy()
                    trial_idx[i] = h
                    assign_trial = np.argmin(D[:, trial_idx], axis=1)
                    total_trial = np.sum(D[np.arange(n), trial_idx[assign_trial]])
                    if total_trial + 1e-9 < total:
                        medoid_idx = trial_idx
                        total = total_trial
                        improved = True
                        break
                if improved:
                    break

            if not improved or prev_total - total < 1e-9:
                break
            prev_total = total

        assign = np.argmin(D[:, medoid_idx], axis=1)
        total = np.sum(D[np.arange(n), medoid_idx[assign]])
        return medoid_idx, total, assign

    def fit(self, X):
        X = _impute_nan_with_median(X)
        rng = np.random.default_rng(self.random_state)
        best_idx, best_total, best_assign = None, np.inf, None
        n_trials = max(1, self.n_init)
        for _ in range(n_trials):
            idx, tot, assign = self._fit_once(X, rng)
            if np.isfinite(tot) and (tot < best_total):
                best_idx, best_total, best_assign = idx, tot, assign

        if best_idx is None:
            # fallback: pick random medoids
            best_idx = self._init_medoids(X.shape[0], rng)
            D = _manhattan_distances(X, X)
            best_assign = np.argmin(D[:, best_idx], axis=1)
            best_total = np.sum(D[np.arange(X.shape[0]), best_idx[best_assign]])

        self.medoid_indices_ = np.asarray(best_idx)
        self.cluster_centers_ = X[self.medoid_indices_].copy()
        self.inertia_ = float(best_total)
        self.labels_ = best_assign
        return self

    def predict(self, X):
        X = _impute_nan_with_median(X)
        if self.cluster_centers_ is None:
            raise ValueError("KMedoidsClustering: model is not fitted yet.")
        return np.argmin(_manhattan_distances(X, self.cluster_centers_), axis=1)


class LaplaceMixture:
    """
    Mixture of independent Laplace components (diagonal scales) with EM.
    p(x | k) = Prod_j [ (1/(2 b_kj)) * exp(-|x_j - mu_kj|/b_kj) ]
    NaN-safe: imputes column medians inside fit; predict* assume no NaNs after imputation.
    """
    def __init__(self, n_components=3, max_iter=300, tol=1e-4, reg_b=1e-6, random_state=None, n_init=3):
        self.n_components = int(n_components)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.reg_b = float(reg_b)
        self.random_state = random_state
        self.n_init = int(n_init)

        self.mu_ = None
        self.b_ = None
        self.pi_ = None
        self.converged_ = False
        self.n_iter_ = 0
        self.lower_bound_ = -np.inf

    @staticmethod
    def _log_laplace_pdf(X, mu, b):
        X = np.asarray(X, dtype=np.float64)
        mu = np.asarray(mu, dtype=np.float64)
        b = np.maximum(np.asarray(b, dtype=np.float64), 1e-12)
        abs_term = np.abs(X[:, None, :] - mu[None, :, :]) / b[None, :, :]
        log_pdf = -np.sum(np.log(2.0 * b[None, :, :]) + abs_term, axis=2)
        return log_pdf  # [N,K]

    @staticmethod
    def _logsumexp(a, axis=1):
        m = np.max(a, axis=axis, keepdims=True)
        return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)

    def _init_params(self, X, rng):
        km = KMedianClustering(n_clusters=self.n_components, n_init=1, max_iter=50, random_state=rng.integers(1<<31))
        km.fit(X)
        mu = km.cluster_centers_.copy()

        labels = km.labels_
        D = X.shape[1]
        b = np.zeros((self.n_components, D), dtype=np.float64)
        for k in range(self.n_components):
            mask = (labels == k)
            if np.any(mask):
                med = np.nanmedian(X[mask], axis=0)
                b[k] = np.nanmedian(np.abs(X[mask] - med), axis=0) + self.reg_b
            else:
                med = np.nanmedian(X, axis=0)
                b[k] = np.nanmedian(np.abs(X - med), axis=0) + self.reg_b

        pi = np.ones(self.n_components, dtype=np.float64) / self.n_components
        return mu, b, pi

    def _em(self, X, mu0, b0, pi0):
        mu, b, pi = mu0.copy(), b0.copy(), pi0.copy()
        prev_ll = -np.inf
        for it in range(self.max_iter):
            # E-step
            log_pdf = self._log_laplace_pdf(X, mu, b)  # [N,K]
            log_weighted = log_pdf + np.log(np.maximum(pi, 1e-16))[None, :]
            m = self._logsumexp(log_weighted, axis=1)
            ll = np.sum(m)
            resp = np.exp(log_weighted - m[:, None])

            # M-step
            Nk = np.sum(resp, axis=0) + 1e-12
            pi = Nk / X.shape[0]

            D = X.shape[1]
            new_mu = np.zeros_like(mu)
            for k in range(self.n_components):
                w = resp[:, k]
                for j in range(D):
                    new_mu[k, j] = _weighted_median(X[:, j], w)
            mu = new_mu

            b = np.zeros_like(b)
            for k in range(self.n_components):
                diff = np.abs(X - mu[k][None, :])
                b[k] = np.sum(resp[:, k][:, None] * diff, axis=0) / Nk[k]
            b = np.maximum(b, self.reg_b)

            if ll - prev_ll < self.tol * max(1.0, abs(prev_ll)):
                self.converged_ = True
                self.n_iter_ = it + 1
                self.lower_bound_ = ll
                return mu, b, pi, ll
            prev_ll = ll

        self.converged_ = False
        self.n_iter_ = self.max_iter
        self.lower_bound_ = prev_ll
        return mu, b, pi, prev_ll

    def fit(self, X):
        X = _impute_nan_with_median(X)
        rng = np.random.default_rng(self.random_state)
        best_ll = -np.inf
        best = None
        n_trials = max(1, self.n_init)
        for _ in range(n_trials):
            mu0, b0, pi0 = self._init_params(X, rng)
            mu, b, pi, ll = self._em(X, mu0, b0, pi0)
            if np.isfinite(ll) and ll > best_ll:
                best_ll = ll
                best = (mu, b, pi, ll)
        if best is None:
            # Fallback: single-component-like init
            mu = np.tile(np.nanmedian(X, axis=0), (self.n_components, 1))
            b = np.tile(np.nanmedian(np.abs(X - np.nanmedian(X, axis=0)), axis=0) + self.reg_b, (self.n_components, 1))
            pi = np.ones(self.n_components) / self.n_components
            best = (mu, b, pi, -np.inf)
        self.mu_, self.b_, self.pi_, self.lower_bound_ = best
        return self

    def _log_resp(self, X):
        log_pdf = self._log_laplace_pdf(X, self.mu_, self.b_)
        log_weighted = log_pdf + np.log(np.maximum(self.pi_, 1e-16))[None, :]
        log_norm = self._logsumexp(log_weighted, axis=1)
        return log_weighted - log_norm[:, None], log_norm

    def predict_proba(self, X):
        X = _impute_nan_with_median(X)
        log_r, _ = self._log_resp(X)
        return np.exp(log_r)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def score_samples(self, X):
        X = _impute_nan_with_median(X)
        _, log_norm = self._log_resp(X)
        return log_norm

def _compute_l1_scale_vector(data: np.ndarray, method: str) -> np.ndarray:
    """
    Returns per-feature positive scale vector for 'l1_mad' or 'l1_maf'.
    NaN-robust:
      - l1_mad: MAD_j = nanmedian(|x_ij - nanmedian(x_:j)|)
      - l1_maf: sqrt(MAF_j * (1 - MAF_j)), where MAF from genotype means ignoring NaNs.
    """
    eps = 1e-8
    if method == "l1_mad":
        med = np.nanmedian(data, axis=0)
        mad = np.nanmedian(np.abs(data - med), axis=0)
        s = np.where(mad > eps, mad, 1.0)
        return s.astype(np.float32, copy=False)
    elif method == "l1_maf":
        # p = E[g]/2 with NaN-safe mean; MAF = min(p, 1-p)
        mean_g = np.nanmean(data, axis=0)
        p = 0.5 * np.clip(mean_g, eps, 2.0 - eps)  # genotype in [0,2] ⇒ p in (0,1)
        p = np.clip(p, eps, 1.0 - eps)
        maf = np.minimum(p, 1.0 - p)
        s = np.sqrt(maf * (1.0 - maf))
        s = np.where(s > eps, s, 1.0)
        return s.astype(np.float32, copy=False)
    else:
        raise ValueError(f"Unknown L1 scale method: {method}")

def _save_scaler_vector(scale_vec: np.ndarray, args, modality: str):
    os.makedirs(_scaler_dir_for(args), exist_ok=True)
    path = os.path.join(_scaler_dir_for(args), f"{modality}_{args.preprocess}.npz")
    np.savez(path,
             scale=scale_vec,
             method=args.preprocess,
             modality=str(modality),
             datasets_tag=_datasets_tag(args),
             reduction=str(args.reduction),
             seed=int(args.set_seed))
    return path

def _load_scaler_vector(old_args, modality: str):
    dir_ = _scaler_dir_for(old_args, datasets_tag=_datasets_tag(old_args))
    path = os.path.join(dir_, f"{modality}_{old_args.preprocess}.npz")
    if not os.path.exists(path):
        return None, path
    with np.load(path) as z:
        scale = z["scale"].astype(np.float32)
    return scale, path


# ---------------- dimensionality reduction (fit) ----------------

def preprocess_dimensionality_reduction(modality, PATNO_list, args):
    """
    Returns (model, reduced_data).
    For 'autoencoder' returns the trained model + latent codes.
    """
    print("Getting data...")
    data, mod_PATNO, _ = get_data(dataset=modality, args=args)
    mask = np.isin(mod_PATNO, PATNO_list)
    data = data[mask]
    mod_PATNO = mod_PATNO[mask].astype(str)
    PATNO_list = np.asarray(PATNO_list, dtype=str)
    data = _reindex_to_patno_order(data, mod_PATNO, PATNO_list)

    if args.correction in ["age", "sex", "both"]:
        print(f"Correcting data for {args.correction}...")
        data = correction(data, PATNO_list, args)

    # -------- robust L1 preprocessing --------
    if str(args.preprocess).lower() in ("l1_mad", "l1_maf"):
        method = str(args.preprocess).lower()
        print(f"[Preprocess] Applying robust L1 scaling: {method} (compute on discovery, save for replication)")
        scale_vec = _compute_l1_scale_vector(data, method)
        data = data / scale_vec  # no centering
        path = _save_scaler_vector(scale_vec, args, modality)
        print(f"[Preprocess] Saved scaler for modality='{modality}' to: {path}")
    elif args.preprocess != "none":
        print("Preprocessing data...")
        data = preprocess_data(data, method=args.preprocess, args=args, modality=modality)

    print(f"Data shape: {data.shape}")

    if args.reduction == "pca":
        model = PCA(n_components=args.n_dimensions, random_state=args.set_seed)
        reduced_data = model.fit_transform(data)

    elif args.reduction == "nmf":
        model = NMF(n_components=args.n_dimensions, random_state=args.set_seed, init="nndsvda", max_iter=1000)
        reduced_data = model.fit_transform(np.maximum(data, 0))

    elif args.reduction == "tsne":
        model = TSNE(n_components=int(args.n_dimensions), random_state=args.set_seed, init="pca")
        reduced_data = model.fit_transform(data)

    elif args.reduction == "umap":
        if umap is None:
            raise ImportError("umap-learn is not installed.")
        model = umap.UMAP(
            n_components=args.n_dimensions,
            random_state=args.set_seed,
            n_neighbors=args.umap_neighbors,
            min_dist=args.umap_mindist,
            metric=args.umap_metric,
            n_epochs=None,
        )
        reduced_data = model.fit_transform(data)

    elif args.reduction == "autoencoder":
        model, reduced_data = Train_Autoencoder(data=data, args=args, labels=PATNO_list, modality=modality, all_instances=True)

    elif args.reduction == "none":
        print("No dimensionality reduction applied")
        return None, data

    else:
        raise ValueError(f"Unknown dimensionality reduction method: {args.reduction}")

    return model, reduced_data


# ---------------- dimensionality reduction (replicate) ----------------

def replicate_dimensionality_reduction(reduc_model, modality, PATNO_list, args, old_args=None, old_mod=None):
    print("Getting data...")
    data, mod_PATNO, _ = get_data(dataset=modality, args=args)
    mask = np.isin(mod_PATNO, PATNO_list)
    data = data[mask]
    mod_PATNO = mod_PATNO[mask].astype(str)
    PATNO_list = np.asarray(PATNO_list, dtype=str)
    data = _reindex_to_patno_order(data, mod_PATNO, PATNO_list)

    if args.correction in ["age", "sex", "both"]:
        print(f"Correcting data for {args.correction}...")
        data = correction(data, PATNO_list, args)

    # L1 preprocessing: replay the discovery-cohort scaler
    method = str(args.preprocess).lower()
    if method in ("l1_mad", "l1_maf"):
        base_args = (old_args or args)
        base_mod  = (old_mod or modality)
        scale_vec, path = _load_scaler_vector(base_args, base_mod)
        if scale_vec is None:
            print(f"[ERROR] Missing required scaler for replication at '{path}'.")
            print("Cannot proceed with replication without the scaler from the original dataset.")
            # Raising an error is the safest and most statistically valid option.
            raise FileNotFoundError(f"Missing required scaler at: {path}")
        else:
            print(f"[Preprocess] Loaded scaler for modality='{base_mod}' from: {path}")
        data = data / scale_vec
    elif args.preprocess != "none":
        print("Preprocessing data with trained scaler...")
        data = replicate_preprocess(data, args=(old_args or args), modality=(old_mod or modality))

    if args.reduction == "autoencoder":
        from torch.utils.data import DataLoader, TensorDataset

        if not hasattr(reduc_model, "latent_space"):
            raise ValueError("Expected an Autoencoder instance with .latent_space for AE replication.")

        data_tensor = torch.tensor(data, dtype=torch.float32)
        loader = DataLoader(
            TensorDataset(data_tensor),
            batch_size=150,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False,
        )
        # Ensure model is in eval mode and on its configured device
        if hasattr(reduc_model, "eval"):
            reduc_model.eval()
        reduced_data = reduc_model.latent_space(loader)

    elif args.reduction in ["pca", "nmf", "umap"]:
        reduced_data = reduc_model.transform(data)
    elif args.reduction == "none":
        print("No dimensionality reduction applied")
        return data
    else:
        raise ValueError("Reduction method incapable of replicating, exiting code...")

    return reduced_data


# ---------------- clustering (fit) ----------------

def apply_clustering(data, args, PATNO_list=None, params_dict=None, file_name=None):
    """
    Fits a clustering model on `data` and returns:
      - (None, linkage_matrix) for hierarchical (unconstrained), so main_all can cut & plot
      - (model, clusters) for every other case
    """

    # Enforce single method
    if isinstance(args.cluster, (list, tuple)):
        if len(args.cluster) != 1:
            raise ValueError("Pass a single --cluster method per run.")
        method = str(args.cluster[0])
    else:
        method = str(args.cluster)

    n_clusters = args.n_clusters

    if method == "hierarchical":
        Z = linkage(data, method="ward")
        return None, Z


    elif method == "kmeans":
        model = KMeans(n_clusters=n_clusters, n_init=10, max_iter=1000, random_state=args.set_seed)
        model.fit(data)
        clusters = model.predict(data)

        return model, clusters

    elif method == "kmedians":
        model = KMedianClustering(n_clusters=n_clusters, n_init=10, max_iter=300, tol=1e-4, random_state=args.set_seed)
        model.fit(data)
        clusters = model.predict(data)
        return model, clusters

    elif method == "kmedoids":
        model = KMedoidsClustering(n_clusters=n_clusters, max_iter=300, n_init=10, random_state=args.set_seed)
        model.fit(data)
        clusters = model.predict(data)
        return model, clusters

    elif method == "spectral":
        model = SpectralClustering(n_clusters=n_clusters, random_state=args.set_seed, assign_labels="kmeans")
        clusters = model.fit_predict(data)
        return model, clusters

    elif method == "gmm":
        covariance_type = params_dict["covariance_type"]
        tol = params_dict["tol"]
        reg_covar = params_dict["reg_covar"]
        model = GaussianMixture(
            n_components=n_clusters, covariance_type=covariance_type, tol=tol, reg_covar=reg_covar,
            max_iter=2000, random_state=args.set_seed, init_params="k-means++",
        )
        model.fit(data)
        clusters = model.predict(data)
        probabilities = model.predict_proba(data)
        gmm_probabilities(probabilities, args, file_name=file_name)
        if PATNO_list is not None:
            save_gmm_probabilities(probabilities, PATNO_list, args, file_name=file_name)
        return model, clusters

    elif method == "laplace":
        model = LaplaceMixture(n_components=n_clusters, max_iter=300, tol=1e-4, reg_b=1e-6, random_state=args.set_seed, n_init=3)
        model.fit(data)
        probabilities = model.predict_proba(data)
        clusters = probabilities.argmax(axis=1)
        gmm_probabilities(probabilities, args, file_name=file_name)
        if PATNO_list is not None:
            save_gmm_probabilities(probabilities, PATNO_list, args, file_name=file_name)
        setattr(model, "_last_probs", probabilities)
        return model, clusters

    elif method == "dbscan":
        model = DBSCAN()
        clusters = model.fit_predict(data)
        return model, clusters

    elif method == "hdbscan":
        model = hdbscan.HDBSCAN()
        clusters = model.fit_predict(data)
        return model, clusters

    else:
        raise ValueError("Unknown clustering method")


# ---------------- clustering (replicate / predict) ----------------

def replicate_clustering(model, data, args, PATNO_list=None, file_name=None):
    """
    Applies a fitted clustering model to new data and returns cluster assignments.
    Supports: kmeans, gmm, kmedians, kmedoids, laplace.
    """
    method = args.cluster[0] if isinstance(args.cluster, (list, tuple)) else args.cluster
    if method not in ["kmeans", "gmm", "kmedians", "kmedoids", "laplace"]:
        raise ValueError("Clustering method incapable of replicating, exiting code...")

    if method == "kmeans":
        return model.predict(data)

    if method == "kmedians":
        return model.predict(data)

    if method == "kmedoids":
        return model.predict(data)

    if method == "gmm":
        clusters = model.predict(data)
        probabilities = model.predict_proba(data)
        gmm_probabilities(probabilities, args, file_name=file_name)
        if PATNO_list is not None:
            save_gmm_probabilities(probabilities, PATNO_list, args, file_name=file_name)
        return clusters

    if method == "laplace":
        probabilities = model.predict_proba(data)
        clusters = probabilities.argmax(axis=1)
        gmm_probabilities(probabilities, args, file_name=file_name)
        if PATNO_list is not None:
            save_gmm_probabilities(probabilities, PATNO_list, args, file_name=file_name)
        return clusters

    with torch.no_grad():
        Zt = torch.tensor(data, dtype=torch.float32, device=model.device if hasattr(model, "device") else "cpu")
        _, q_c = model.mixture_log_prob(Zt)
        probabilities = q_c.detach().cpu().numpy()
        clusters = probabilities.argmax(axis=1)

    setattr(model, "_last_probs", probabilities)
    return clusters
