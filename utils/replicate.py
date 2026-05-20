import os
import copy
import numpy as np
import pandas as pd

# data & metrics
from utils.filtering import filtering_main as filtering
from utils.metrics import compute_unsupervised_metrics
from utils.pd import analyze_clusters
from utils.data import _load_data_config
from utils.reduction_cluster import (
    replicate_clustering,
    replicate_dimensionality_reduction,
)
from utils.path_tags import build_run_stem, build_filter_extras, gmm_params_from_model, _pd_types_tag
from utils.array_plot import gmm_probabilities  # for saving soft responsibilities

# AE extractor
from utils.autoencoder import load_ae_and_transform

# --------- simple in-process cache so a GMM sweep doesn't recompute reductions 81x ----------
# key -> {"PATNO_list": np.ndarray[str], "reduced_data": np.ndarray}
_REP_CACHE = {}


def _datasets_tag(ds_list):
    return "-".join([str(d) for d in ds_list])


# ------------------------- core API -------------------------

def replicate(args, reduction_models, clustering_model, file_name_unused, longitudinal_data, cs_data):
    """
    Replicate the full pipeline on the other cohort (or same, depending on filtering).
    Uses args.reduction and args.cluster exclusively (no isinstance checks).
    """
    print("--------------------------------------REPLICATING-----------------------------------------")

    old_args = copy.deepcopy(args)

    # replication tweaks: drop Y05/diffY05 from filter_year if present;
    if args.filter_year is not None and args.filter_var is not None:
        if "Y05" in args.filter_year: args.filter_year.remove("Y05")
        if "diffY05" in args.filter_year: args.filter_year.remove("diffY05")

    reduction_name = (args.reduction or "unknown").lower()

    print("Replicating experiment on the other dataset (PPMI / PDBP)...")
    original_datasets = args.datasets.copy()
    new_datasets = [original_datasets]

    # -------------- cache lookup for replicated reduced data --------------
    def _rep_key(a, original_ds, reduction_name):
        return (
            tuple(original_ds),
            reduction_name,
            a.preprocess,
            a.correction,
            int(a.n_dimensions),
            int(a.set_seed),
            # ctag,
        )

    cache_key = _rep_key(old_args, original_datasets, reduction_name)
    cached = _REP_CACHE.get(cache_key, None)

    for new_dataset_list in new_datasets:
        args.datasets = new_dataset_list

        if cached is None:
            # Build PATNO list and compute reduced data ONCE
            PATNO_list = filtering(args, val_data=True)
            print(f"Number of patients: {len(PATNO_list)}")
            PATNO_list = np.sort(np.asarray(PATNO_list, dtype=str))
            if len(PATNO_list) == 0:
                print("No patients found in replication cohort. Skipping...")
                args.datasets = original_datasets
                return

            reduced_data_list = []
            print("Processing each modality (replication cohort)...")
            for mod, reduc_model, old_mod in zip(args.datasets, reduction_models, original_datasets):
                if reduction_name == "autoencoder":
                    _, reduced_mod = load_ae_and_transform(
                        modality=mod,
                        PATNO_list=PATNO_list,
                        args=args,
                        preloaded_model=reduc_model,
                        scaler_args=old_args,
                        scaler_modality=old_mod
                    )
                else:
                    reduced_mod = replicate_dimensionality_reduction(
                        reduc_model, modality=mod, PATNO_list=PATNO_list, args=args, old_args=old_args, old_mod=old_mod
                    )
                reduced_data_list.append(reduced_mod)

            for i, reduced_data_mod in enumerate(reduced_data_list):
                print(f"Reduced data shape modality {args.datasets[i]}: {reduced_data_mod.shape}")

            reduced_data = np.concatenate(reduced_data_list, axis=1).astype(np.float32, copy=False)
            print(f"Reduced data shape (replication cohort): {reduced_data.shape}")

            # store
            _REP_CACHE[cache_key] = {"PATNO_list": PATNO_list, "reduced_data": reduced_data}
            cached = _REP_CACHE[cache_key]
        else:
            print("(replicate) Using cached replicated reductions.")
            PATNO_list = cached["PATNO_list"]
            reduced_data = cached["reduced_data"]

        datasets_tag = _datasets_tag(args.datasets)
        results_folder_name = f"results_{datasets_tag}_{reduction_name}_{args.set_seed}"
        os.makedirs(f"{results_folder_name}/metrics/", exist_ok=True)
        os.makedirs(f"{results_folder_name}/cluster_assignment/", exist_ok=True)
        os.makedirs(f"{results_folder_name}/gmm_probabilities/", exist_ok=True)

        pd_tag = _pd_types_tag(getattr(args, "PD_type", ["PD"]))
        filter_PD = f"{args.filter_PD_duration}Y" if args.filter_PD_duration is not None else "all"

        # ----------------- Replicate clustering -----------------
        print("Replicating clustering on replication cohort...")

        # extras built with the shared function
        extras_suffix = build_filter_extras(args)

        if args.cluster == "gmm":
            # include trained GMM params in the replicate stem
            gmm_params = gmm_params_from_model(clustering_model)
            base_stem = build_run_stem(
                args, datasets_tag, pd_tag, filter_PD, args.n_clusters,
                gmm_params=gmm_params
            )
            clusters = replicate_clustering(
                model=clustering_model,
                data=reduced_data,
                args=args,
                PATNO_list=PATNO_list,
                file_name=base_stem,   # probabilities saved with replication cohort
            )
            file_stem = base_stem

        elif args.cluster == "laplace":
            # Laplace mixture: save responsibilities with a clean stem (no extras) like GMM
            base_stem = build_run_stem(args, datasets_tag, pd_tag, filter_PD, args.n_clusters)
            clusters = replicate_clustering(
                model=clustering_model,
                data=reduced_data,
                args=args,
                PATNO_list=PATNO_list,
                file_name=base_stem,   # responsibilities saved for replication cohort
            )
            file_stem = base_stem

        else:
            clusters = replicate_clustering(
                model=clustering_model, data=reduced_data, args=args,
                PATNO_list=PATNO_list, file_name=None
            )
            file_stem = build_run_stem(args, datasets_tag, pd_tag, filter_PD, args.n_clusters)

        # Final filename used for cluster stats / metrics / cluster_assignment
        file_name_full = file_stem + extras_suffix

        # ----------------- Metrics & Outputs -----------------
        print("Computing metrics...")
        metrics = compute_unsupervised_metrics(X=reduced_data, labels_pred=clusters)
        with open(f"{results_folder_name}/metrics/{file_name_full}.txt", "w") as f:
            for metric, value in metrics.items():
                f.write(f"{metric}: {value}\n")
        for metric, value in metrics.items():
            print(f"{metric}: {value}")

        print("Saving Cluster assignment...")
        ca_dir = f"{results_folder_name}/cluster_assignment/replicated_"
        pd.DataFrame({"PATNO": PATNO_list, "Cluster": clusters}).to_csv(
            f"{ca_dir}{file_name_full}.csv", index=False
        )

        print("-------------------------------------------------------------------------------------------------------")

        print("Analyzing replicated clusters...")
        _cfg = _load_data_config(getattr(args, "data_config", "data_config.yaml"))
        ancova_covariates = _cfg.get("ancova", {}).get("covariates", ["AGE_BL", "SEX"])
        df_cluster_stats = analyze_clusters(
            patno_list=PATNO_list, cluster_list=clusters, speech=False,
            post_hoc=args.post_hoc, all_clin=longitudinal_data, socio_demo_saa=cs_data,
            covariates=ancova_covariates,
        )

        sort_var = "ANOVA_All"
        df_cluster_stats_all = df_cluster_stats.sort_values(by=sort_var, ascending=True) \
            if sort_var in df_cluster_stats.columns else df_cluster_stats

        print("Saving Replicated cluster stats...")
        folder_all = f"{results_folder_name}/replicated/cluster_stats/"
        os.makedirs(folder_all, exist_ok=True)
        df_cluster_stats_all.to_csv(f"{folder_all}{file_name_full}.csv", index=False)

    args.datasets = original_datasets


def get_cluster_assignment(PATNO_list, args, reduction_models, clustering_model,
                           longitudinal_data=None, cs_data=None):
    """
    Compute cluster assignments for an explicit PATNO list with the current (args.reduction, args.cluster)
    pipeline. Uses the shared filename builder for outputs.
    """
    print("--------------------------------------REPLICATING-----------------------------------------")
    old_args = copy.deepcopy(args)
    PATNO_list = np.sort(np.asarray(PATNO_list, dtype=str))

    reduction_name = (args.reduction or "unknown").lower()

    reduced_data_list = []
    print("Processing each modality...")
    for mod, reduc_model in zip(args.datasets, reduction_models):
        if reduction_name == "autoencoder":
            _, reduced_mod = load_ae_and_transform(
                modality=mod, PATNO_list=PATNO_list, args=args,
                preloaded_model=reduc_model, scaler_args=old_args, scaler_modality=mod
            )
        else:
            reduced_mod = replicate_dimensionality_reduction(
                reduc_model, modality=mod, PATNO_list=PATNO_list, args=args, old_args=old_args, old_mod=mod
            )
        reduced_data_list.append(reduced_mod)

    for i, reduced_data_mod in enumerate(reduced_data_list):
        print(f"Reduced data shape modality {args.datasets[i]}: {reduced_data_mod.shape}")

    reduced_data = np.concatenate(reduced_data_list, axis=1).astype(np.float32, copy=False)
    print(f"Reduced data shape: {reduced_data.shape}")

    datasets_tag = _datasets_tag(args.datasets)
    results_folder_name = f"results_{datasets_tag}_{reduction_name}_{args.set_seed}"
    os.makedirs(f"{results_folder_name}_paper/cluster_assignment/", exist_ok=True)
    os.makedirs(f"{results_folder_name}_paper/gmm_probabilities/", exist_ok=True)

    pd_tag = _pd_types_tag(getattr(args, "PD_type", ["PD"]))
    filter_PD = f"{args.filter_PD_duration}Y" if args.filter_PD_duration is not None else "all"

    # Build extras once with the shared function
    extras_suffix = build_filter_extras(args)

    # ------------ cluster assignment (GMM-aware / Laplace-aware) ------------
    if args.cluster == "gmm":
        gmm_params = gmm_params_from_model(clustering_model)
        file_stem = build_run_stem(args, datasets_tag, pd_tag, filter_PD, args.n_clusters, gmm_params=gmm_params)
        clusters = replicate_clustering(model=clustering_model, data=reduced_data, args=args,
                                        PATNO_list=PATNO_list, file_name=file_stem)

    elif args.cluster == "laplace":
        file_stem = build_run_stem(args, datasets_tag, pd_tag, filter_PD, args.n_clusters)
        clusters = replicate_clustering(model=clustering_model, data=reduced_data, args=args,
                                        PATNO_list=PATNO_list, file_name=file_stem)

    else:
        clusters = replicate_clustering(model=clustering_model, data=reduced_data, args=args, PATNO_list=PATNO_list)
        file_stem = build_run_stem(args, datasets_tag, pd_tag, filter_PD, args.n_clusters)

    # ------------ metrics ------------
    print("Computing metrics...")
    metrics = compute_unsupervised_metrics(X=reduced_data, labels_pred=clusters)
    print("Metrics:")
    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    # ------------ outputs (with extras) ------------
    file_name_full = file_stem + extras_suffix

    ca_dir = f"{results_folder_name}_paper/cluster_assignment/"
    pd.DataFrame({"PATNO": PATNO_list, "Cluster": clusters}).to_csv(
        f"{ca_dir}{file_name_full}.csv", index=False
    )

    print("-------------------------------------------------------------------------------------------------------")

    if longitudinal_data is not None and cs_data is not None:
        print("Analyzing replicated clusters...")
        _cfg = _load_data_config(getattr(args, "data_config", "data_config.yaml"))
        ancova_covariates = _cfg.get("ancova", {}).get("covariates", ["AGE_BL", "SEX"])
        df_cluster_stats = analyze_clusters(
            patno_list=PATNO_list, cluster_list=clusters, speech=False,
            post_hoc=args.post_hoc, all_clin=longitudinal_data, socio_demo_saa=cs_data,
            covariates=ancova_covariates,
        )
        sort_var = "ANOVA_All"
        df_cluster_stats_all = df_cluster_stats.sort_values(by=sort_var, ascending=True) \
            if sort_var in df_cluster_stats.columns else df_cluster_stats

        print("Saving Replicated cluster stats...")
        folder_all = f"{results_folder_name}_paper/replicated/cluster_stats/"
        os.makedirs(folder_all, exist_ok=True)
        df_cluster_stats_all.to_csv(f"{folder_all}{file_name_full}.csv", index=False)

    print("--------------------------------------------------------------------------------------------")
