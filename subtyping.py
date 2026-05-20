import os
import random
from sys import exit
import argparse
from typing import List, Iterable, Union
from glob import glob

import numpy as np
import pandas as pd
from tqdm import tqdm

# data & preprocessing
from utils.data import save_gmm_probabilities, _load_data_config
from utils.filtering import filtering_main as filtering

# clustering & plots
from utils.metrics import compute_unsupervised_metrics
from utils.array_plot import saving_array_plot, plot_dendrogram, create_clusters, find_cut_point, gmm_probabilities
from utils.reduction_cluster import (
    apply_clustering,
    preprocess_dimensionality_reduction,
)
from utils.path_tags import (
    _gmm_param_grid,
    build_filter_extras,
    build_run_stem,
    _stem_variants_for_check,
    _original_and_rep_paths_exist,
    _pd_types_tag
)

from utils.pd import analyze_clusters
from utils.replicate import replicate

# AE loaders
from utils.autoencoder import load_ae_and_transform



# ----------------------------- CLI -----------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Unsupervised Machine Learning for Data Clustering")
    p.add_argument("--datasets", type=str, nargs="*", required=True, help="Names of the datasets separated by a space")
    p.add_argument("--reduction", type=str, default="pca",
                   choices=["pca", "nmf", "tsne", "umap", "none", "autoencoder"],
                   help="Dimensionality reduction algorithm")
    p.add_argument("--cluster", type=str, default="gmm",
                   choices=[
                       "gmm", "kmeans", "spectral", "hierarchical", "dbscan", "hdbscan",
                       "kmedoids", "kmedians", "laplace"
                   ],
                   help="Clustering algorithm")
    p.add_argument("--n_dimensions", type=float, default=3, help="Number of dimensions for dimensionality reduction")
    p.add_argument("--n_clusters", type=int, default=3, help="Number of clusters for clustering algorithms")
    p.add_argument("--preprocess", type=str, default="none",
                   help="Feature scaling applied before dimensionality reduction: "
                        "none, standardize, normalize, robust, quantile_uniform, l1_mad, l1_maf")
    p.add_argument("--epochs", type=int, default=10000, help="Ignored by subtyping; accepted for CLI parity with train_autoencoder.py")
    p.add_argument("--PD_type", type=str, nargs="*", default=["PD"],
                   help="Patient phenotype filter (space-separated). Must match CONSENSUS_<type> columns "
                        "in the cross-sectional CSV. Common values: PD, HC, sporadic, LRRK2, GBA")
    p.add_argument("--correction", type=str, default="none",
                   help="Pre-pipeline feature correction: none, age, sex, or both. "
                        "ANCOVA for cluster statistics is always applied; configure covariates via "
                        "the 'ancova:' section in data_config.yaml.")
    p.add_argument("--set_seed", type=int, default=43, help="random seed for numpy and random")
    p.add_argument("--filter_var", type=str, nargs="*", default=[None],
                   help="Keep only patients who have a valid measurement for these longitudinal variable(s) "
                        "at the timepoint(s) given by --filter_year. Names must match the variable part of "
                        "PATNO_<Timepoint>_<VariableName> columns in the longitudinal CSV.")
    p.add_argument("--filter_year", type=str, nargs="*", default=[None],
                   help="Timepoint(s) at which --filter_var is required. "
                        "Valid values: BLSC, Y01, Y02, Y03, Y04, Y05, diffY01 … diffY05")
    p.add_argument("--filter_PD_duration", type=int, default=None,
                   help="Keep only patients with PD duration ≤ N years at baseline "
                        "(uses COMPUTE-PD_DURATION_BL column in the cross-sectional CSV)")
    p.add_argument("--post_hoc", type=str, nargs="*", default=["all"],
                   help="Post-hoc analysis flags (space-separated). Use 'all' to run everything, "
                        "'diff3' for 3-year difference scores only, 'no_ancova' to skip ANCOVA.")
    p.add_argument("--replicate", default=False, action="store_true", help="Replicate in the other dataset?")
    p.add_argument("--no_sweep", default=False, action="store_true",
                   help="Skip GMM parameter sweep; run a single fit with sklearn defaults "
                        "(covariance_type=full, tol=1e-3, reg_covar=1e-6, n_clusters=--n_clusters). "
                        "Overrides any 'gmm:' section in data_config.yaml.")
    p.add_argument("--scaler_path", type=str, default=None, help="(optional) explicit scaler path override")

    p.add_argument("--discovery", type=str, default=None,
                   help="Either 'path:/path/to/discovery_patnos.txt' or a comma list like 'ppmi,pdbp,steady'")
    p.add_argument("--validation", type=str, default=None,
                   help="Either 'path:/path/to/validation_patnos.txt' or a comma list like 'ppmi'")

    # Optional override for trained model roots
    p.add_argument("--models_root", type=str, default=None,
                   help="Base directory for saved AE models (overrides defaults)")

    # Data paths — all required; no hardcoded defaults
    p.add_argument("--longitudinal_data", type=str, required=True,
                   help="Path to longitudinal clinical CSV (columns: PATNO, PATNO_YXX_VariableName, ...)")
    p.add_argument("--cross_sectional_data", type=str, required=True,
                   help="Path to cross-sectional demographics/phenotype CSV")
    p.add_argument("--data_config", type=str, default="data_config.yaml",
                   help="YAML file mapping dataset names to file paths (see data_config.yaml template)")
    # UMAP config
    p.add_argument("--umap_neighbors", type=int, default=15)
    p.add_argument("--umap_mindist", type=float, default=0.1)
    p.add_argument("--umap_metric", type=str, default="euclidean")

    # AE architecture/device (must match trainer settings for checkpoint + scaler)
    p.add_argument("--ae_divisor", type=float, default=3.0)
    p.add_argument("--ae_dropout", type=float, default=0.0)
    p.add_argument("--ae_round", type=str, default="down")
    p.add_argument("--ae_device", type=int, default=0)

    p.add_argument("--ae_recon_kind", type=str, default="binomial",
                   choices=["binomial", "betabinomial", "ordinal", "mae", "mse"],
                   help="Autoencoder reconstruction loss: Binomial/BetaBinomial/Ordinal/mae/mse")

    return p.parse_args()

# ----------------------------- Main -----------------------------

if __name__ == "__main__":
    args = parse_args()

    np.random.seed(args.set_seed)
    random.seed(args.set_seed)

    args.datasets = [d.lower() for d in args.datasets]
    args.reduction = (args.reduction or "pca").lower()
    args.cluster = (args.cluster or "gmm").lower()
    args.post_hoc = [p.lower() for p in args.post_hoc]
    if args.correction is not None:
        args.correction = args.correction.lower()
    if args.n_dimensions > 1:
        args.n_dimensions = int(args.n_dimensions)

    # normalize divisor to int if integral (cosmetic for tags)
    _div_f = float(args.ae_divisor)
    args.ae_divisor = int(round(_div_f))

    print("Post-hoc analysis: ", args.post_hoc)
    print("-------------------------------------------------------------------------------------------------------")
    print("Modalities: ", args.datasets)
    print(f"[reduction={args.reduction}] Running {args.cluster} clusters on ({args.preprocess}) → {args.n_dimensions}D")
    
    if args.reduction == "autoencoder":
        print(f"[AE] recon_kind={args.ae_recon_kind}")
    if args.reduction != "pca" and args.n_dimensions < 1:
        raise ValueError("n_dimensions must be >= 1 for reduction methods other than PCA")
    if args.reduction == "tsne" and args.n_dimensions > 3:
        raise ValueError("n_dimensions must be <= 3 for t-SNE")

    # getting PATNOs with args filters, no data loaded yet
    PATNO_list = filtering(args)
    print(f"Number of patients: {len(PATNO_list)}")
    PATNO_list = np.sort(np.array(PATNO_list).astype(str))
    if len(PATNO_list) < 20:
        print("Not enough patients to cluster, exiting...")
        exit()

    # Preload clinical tables for post-hoc stats
    longitudinal_data = pd.read_csv(args.longitudinal_data, low_memory=False)
    cs_data = pd.read_csv(args.cross_sectional_data, low_memory=False)

    # ------------------- PRECOMPUTE REDUCTION ONCE -------------------
    print("Processing each modality (one-time reduction pass)...")
    reduced_data_list: List[np.ndarray] = []
    reduction_models: List = []

    for mod in args.datasets:
        if args.reduction == "autoencoder":
            AE, Z = load_ae_and_transform(
                modality=mod,
                PATNO_list=PATNO_list,
                args=args,
                preloaded_model=None,
                scaler_args=args,
                scaler_modality=mod,
                all_instances=True,           # STRICT: only use all_instances models 
            )
            reduced_data_list.append(Z)
            reduction_models.append(AE)
            print(f"[AE] {mod}: latent shape = {Z.shape}")
        else:
            model, reduced_mod = preprocess_dimensionality_reduction(
                modality=mod, PATNO_list=PATNO_list, args=args
            )
            reduced_data_list.append(reduced_mod)
            reduction_models.append(model)
            print(f"[{args.reduction}] {mod}: shape = {reduced_mod.shape}")

    # Concatenate once; reused for each parameter setting
    reduced_data_master = np.concatenate(reduced_data_list, axis=1).astype(np.float32, copy=False)
    print(f"Reduced data (master) shape: {reduced_data_master.shape}")

    # ------------------- PARAMETER SWEEP -------------------

    # Load config once — used for both GMM grid and ANCOVA covariates
    _cfg = _load_data_config(args.data_config)
    ancova_covariates = _cfg.get("ancova", {}).get("covariates", ["AGE_BL", "SEX"])

    if args.cluster == "gmm" and not args.no_sweep:
        # YAML gmm: section overrides the built-in grid; falls back to built-in if absent.
        _gmm_cfg = _cfg.get("gmm", {})
        if _gmm_cfg:
            params_exploration_dict = {
                "covariance_type": _gmm_cfg.get("covariance_types", ["full", "diag", "tied"]),
                "tol":             _gmm_cfg.get("tols",             [1e-4, 1e-3, 1e-2]),
                "reg_covar":       _gmm_cfg.get("reg_covars",       [1e-6, 1e-5, 1e-4]),
                "n_clusters":      _gmm_cfg.get("n_clusters",       [2, 3, 4]),
            }
        else:
            params_exploration_dict = _gmm_param_grid()
        param_combinations_list = [
            {"covariance_type": cv, "tol": tol, "reg_covar": rc, "n_clusters": nc}
            for cv in params_exploration_dict["covariance_type"]
            for tol in params_exploration_dict["tol"]
            for rc in params_exploration_dict["reg_covar"]
            for nc in params_exploration_dict["n_clusters"]
        ]
    elif args.cluster == "gmm":
        param_combinations_list = [
            {"covariance_type": "full", "tol": 1e-3, "reg_covar": 1e-6, "n_clusters": args.n_clusters}
        ]
    else:
        param_combinations_list = [{"covariance_type": None, "tol": None, "reg_covar": None, "n_clusters": args.n_clusters}]

    print(f"Starting multiple clustering experiments. Number of experiments to run: {len(param_combinations_list)}")

    datasets_tag = "-".join(args.datasets)
    results_folder_name = f"results_{datasets_tag}_{args.reduction}_{args.set_seed}"
    os.makedirs(results_folder_name, exist_ok=True)

    pd_tag = _pd_types_tag(getattr(args, "PD_type", ["PD"]))
    filter_PD = f"{args.filter_PD_duration}Y" if args.filter_PD_duration is not None else "all"

    # Build extra_suffix (for naming files) - will be the same across param combinations
    extras_suffix = build_filter_extras(args)

    for params in tqdm(param_combinations_list):
        # Build file stem (GMM needs it upfront to save probabilities inside apply_clustering)
        if args.cluster == "gmm":
            args.n_clusters = params["n_clusters"]
            file_stem = build_run_stem(
                args=args, datasets_tag=datasets_tag, pd_tag=pd_tag,
                filter_PD=filter_PD, n_clusters=args.n_clusters, gmm_params=params
            )
        else:
            file_stem = build_run_stem(
                args=args, datasets_tag=datasets_tag, pd_tag=pd_tag,
                filter_PD=filter_PD, n_clusters=args.n_clusters
            )

        # ----- Per-combo skip (robust) -----
        if file_stem is not None:
            stems_to_check = _stem_variants_for_check(file_stem, args)
            if _original_and_rep_paths_exist(args, datasets_tag, stems_to_check, extras_suffix):
                print(f"[SKIP] Outputs already exist for: {file_stem}{extras_suffix}")
                continue
        # --------------- Clustering --------------------

        cluster_model = None
        if args.cluster == "hierarchical":
            _, linkage_matrix = apply_clustering(data=reduced_data_master, args=args)
            cut_point = find_cut_point(linkage_matrix, args.n_clusters)
            clusters = create_clusters(linkage_matrix, cut_point, criterion="distance") - 1
            plot_dendrogram(linkage_matrix, args, cut_point=cut_point)
            uc, counts = np.unique(clusters, return_counts=True)
            for cid, cnt in zip(uc, counts):
                print(f"Cluster {cid}: {cnt} patients")
        else:
            try:
                cluster_model, clusters = apply_clustering(
                    data=reduced_data_master, args=args, PATNO_list=PATNO_list,
                    params_dict=(params if isinstance(params, dict) else None), file_name=file_stem
                )
            except (ValueError, KeyError) as e:
                print(f"{type(e).__name__}: {e}\nContinuing to next parameter set...")
                continue

        # Optional extra tags (same, cleaned rule as early check)
        file_name_full = file_stem + extras_suffix

        # Optional plot (2D/3D)
        if args.reduction not in [None, "none"] and args.n_dimensions in [2, 3]:
            try:
                saving_array_plot(
                    data=reduced_data_master, labels=PATNO_list, clusters=clusters, args=args, file_name=file_name_full
                )
            except Exception as e:
                print(f"Plotting error: {e}")

        # Metrics
        metrics = compute_unsupervised_metrics(X=reduced_data_master, labels_pred=clusters)
        print("Metrics:")
        for metric, value in metrics.items():
            print(f"{metric}: {value}")

        metrics_dir = f"{results_folder_name}/metrics/"
        os.makedirs(metrics_dir, exist_ok=True)
        with open(f"{metrics_dir}{file_name_full}.txt", "w") as f:
            for metric, value in metrics.items():
                f.write(f"{metric}: {value}\n")

        # Cluster assignment
        print("Saving Cluster assignment...")
        ca_dir = f"{results_folder_name}/cluster_assignment/"
        os.makedirs(ca_dir, exist_ok=True)
        pd.DataFrame({"PATNO": PATNO_list, "Cluster": clusters}).to_csv(f"{ca_dir}{file_name_full}.csv", index=False)

        print("-------------------------------------------------------------------------------------------------------")

        # Post-hoc clinical stats
        print("Analyzing clusters...")
        speech = any("speech" in d for d in args.datasets)

        df_cluster_stats = analyze_clusters(
            patno_list=PATNO_list, cluster_list=clusters,
            speech=speech, post_hoc=args.post_hoc,
            all_clin=longitudinal_data, socio_demo_saa=cs_data,
            covariates=ancova_covariates,
        )

        df_cluster_stats_all = df_cluster_stats.sort_values(by="ANOVA_All", ascending=True)

        print("Saving cluster stats...")
        folder_all = f"{results_folder_name}/cluster_stats/"
        os.makedirs(folder_all, exist_ok=True)
        df_cluster_stats_all.to_csv(f"{folder_all}{file_name_full}.csv", index=False)

        if args.replicate and (cluster_model is not None):
            try:
                replicate(args, reduction_models, cluster_model, file_name_full, longitudinal_data, cs_data)
            except (KeyError, TypeError, ValueError) as e:
                print(f"{type(e).__name__}: {e}\nSkipping replication...")

    print("---------------------------------END-OF-CODE-----------------------------------")
