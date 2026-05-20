import os
import random
import json

import yaml
import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, PowerTransformer,
    RobustScaler, QuantileTransformer, LabelEncoder,
)
from sklearn.linear_model import LinearRegression


# ---------------------------------------------------------------------------
# Dataset alias mapping
# Short-hand names map to canonical names registered in data_config.yaml.
# ---------------------------------------------------------------------------
DATASET_ALIASES = {
    "ppmi_trans1":      "new_ppmi_delseg_rld",
    "ppmi_trans2":      "new_ppmi_RNAseq_rld",
    "ppmi_trans3":      "new_ppmi_GSVA_TNA",
    "ppmi_neuro":       "ppmi_neuro",
    "ppmi_neuro1":      "ppmi_neuro_var_corr",
    "pdbp_neuro":       "pdbp_neuro",
    "fala_1":           "speech_software",
    "fala":             "speech_audio",
    "pdbp_geno":        "pdbp_terra",
    "pdbp_trans1":      "new_pdbp_delseg_rld",
    "pdbp_trans2":      "new_pdbp_RNAseq_rld",
    "pdbp_trans3":      "new_pdbp_gsva_tna",
    "both_trans1":      "both_delseg_rld",
    "both_trans2":      "both_RNAseq_rld",
    "both_trans3":      "both_gsva_tna",
    "ppmi_subcortical": "ppmi_subcortical",
    "ppmi_cerebellar":  "ppmi_cerebellar",
    "ppmi_subcereb":    "ppmi_subcereb",
}


# ---------------------------------------------------------------------------
# YAML config loader (cached)
# ---------------------------------------------------------------------------
_CONFIG_CACHE: dict = {}


def _load_data_config(config_path: str = "data_config.yaml") -> dict:
    """Load and cache the dataset YAML config."""
    if config_path in _CONFIG_CACHE:
        return _CONFIG_CACHE[config_path]
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Data config file not found: '{config_path}'.\n"
            "Create a data_config.yaml mapping dataset names to file paths.\n"
            "See the data_config.yaml template in this repository for the expected format."
        )
    with open(config_path, "r") as fh:
        cfg = yaml.safe_load(fh) or {}
    _CONFIG_CACHE[config_path] = cfg
    return cfg


# ---------------------------------------------------------------------------
# Core data loader
# ---------------------------------------------------------------------------

def get_data(dataset, args=None, data_config=None):
    """
    Load a modality dataset by name.

    Parameters
    ----------
    dataset : str
        Dataset name.  Can be a short alias (e.g. ``"ppmi_neuro"``) or the
        canonical name registered in ``data_config.yaml``.
    args : argparse.Namespace, optional
        Pipeline args object.  Used for the random seed and to locate the
        ``data_config.yaml`` via ``args.data_config``.
    data_config : dict, optional
        Pre-loaded config dict.  When provided, file lookup is skipped.

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)  — feature matrix (float)
    Y : np.ndarray, shape (n_samples,)  — patient IDs as strings
    supervised : bool  — always False for disease-subtyping modalities
    """
    if args is not None:
        np.random.seed(args.set_seed)
        random.seed(args.set_seed)

    # Resolve alias
    canonical = DATASET_ALIASES.get(dataset, dataset)

    # Load YAML config
    config_path = getattr(args, "data_config", "data_config.yaml")
    cfg = data_config or _load_data_config(config_path)

    datasets_section = cfg.get("datasets", {})
    if canonical not in datasets_section:
        raise ValueError(
            f"Dataset '{dataset}' (resolved: '{canonical}') not found in data config "
            f"at '{config_path}'.\n"
            f"Add an entry for '{canonical}' under 'datasets:' in your data_config.yaml.\n"
            f"See the template file for the expected format."
        )

    ds = datasets_section[canonical]

    # Read file
    path = ds.get("path")
    if not path:
        raise ValueError(
            f"Config entry for '{canonical}' is missing a 'path' field."
        )
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Data file for dataset '{canonical}' not found at: '{path}'.\n"
            f"Check the 'path' field in your data_config.yaml."
        )

    sep = ds.get("sep", ",")
    X_df = pd.read_csv(path, sep=sep, low_memory=False)

    # Transpose if needed (e.g. genomics files are often features × patients)
    if ds.get("transpose", False):
        X_df = X_df.set_index(X_df.columns[0]).T.reset_index()

    # Extract patient ID column
    id_col = ds.get("id_column") or X_df.columns[0]
    if id_col not in X_df.columns:
        raise KeyError(
            f"ID column '{id_col}' not found in dataset '{canonical}'. "
            f"Available columns (first 5): {list(X_df.columns[:5])}"
        )

    Y = X_df[id_col].astype(str).values
    X_df = X_df.drop(columns=[id_col])

    if ds.get("drop_last_column", False):
        X_df = X_df.iloc[:, :-1]

    X = X_df.values.astype(float)

    # Sort by patient ID for deterministic ordering
    order = np.argsort(Y)
    Y, X = Y[order], X[order]

    return X, Y, False


# ---------------------------------------------------------------------------
# Preprocessing & correction utilities
# ---------------------------------------------------------------------------

def correction(data, PATNO, args):
    """Regress out covariates (age/sex/both) via linear regression.

    Requires ``args.cross_sectional_data`` to be set when
    ``args.age_correction == 'simple'``.
    """
    np.random.seed(args.set_seed)
    random.seed(args.set_seed)

    if getattr(args, "age_correction", None) == "simple":
        print("Age correction: simple regression...")
        cs_path = getattr(args, "cross_sectional_data", None)
        if not cs_path:
            raise ValueError(
                "--cross_sectional_data is required for age correction."
            )
        clinical_data = pd.read_csv(cs_path, low_memory=False)
        clinical_data["PATNO"] = clinical_data["PATNO"].astype(type(PATNO[0]))
        clinical_data = clinical_data[clinical_data["PATNO"].isin(PATNO)]

        age = (
            clinical_data.set_index("PATNO")
            .reindex(PATNO)["Age_at_visit_BL_AGE_AT_VISIT"]
            .values.reshape(-1, 1)
        )
        residuals = np.zeros_like(data)
        for i in range(data.shape[1]):
            feature = data[:, i].reshape(-1, 1)
            model = LinearRegression().fit(age, feature)
            residuals[:, i] = feature.flatten() - model.predict(age).flatten()
        return residuals

    return data


def preprocess_data(data, method="normalize", args=None, modality=None):

    if args is not None:
        np.random.seed(args.set_seed)
        random.seed(args.set_seed)

    scaler_map = {
        "standardize":      StandardScaler(),
        "normalize":        MinMaxScaler(),
        "box_cox":          PowerTransformer(method="box-cox"),
        "yeo_johnson":      PowerTransformer(method="yeo-johnson"),
        "robust":           RobustScaler(),
        "quantile_normal":  QuantileTransformer(output_distribution="normal"),
        "quantile_uniform": QuantileTransformer(output_distribution="uniform"),
    }

    if method == "none":
        print("No preprocessing applied, returning data as is...")
        return data
    if method not in scaler_map:
        raise ValueError(f"Unknown preprocessing method: '{method}'")

    scaler = scaler_map[method].fit(data)

    datasets_tag = "-".join(args.datasets)
    results_folder_name = f"results_{datasets_tag}_{args.reduction}_{args.set_seed}"
    scaler_folder = f"{results_folder_name}/scaler/"
    os.makedirs(scaler_folder, exist_ok=True)
    joblib.dump(
        scaler,
        f"{scaler_folder}{modality}_{args.PD_type}_{args.preprocess}_"
        f"{args.filter_year}_{args.filter_var}_{args.filter_PD_duration}_{args.set_seed}.pkl",
    )

    return scaler.transform(data)


def replicate_preprocess(data, args=None, modality=None):

    if args.preprocess == "none":
        return data

    if args is not None:
        np.random.seed(args.set_seed)
        random.seed(args.set_seed)

    datasets_tag = "-".join(args.datasets)
    results_folder_name = f"results_{datasets_tag}_{args.reduction}_{args.set_seed}"

    if getattr(args, "scaler_path", None):
        scaler = joblib.load(args.scaler_path)
    else:
        scaler_folder = f"{results_folder_name}/scaler/"
        scaler = joblib.load(
            f"{scaler_folder}{modality}_{args.PD_type}_{args.preprocess}_"
            f"{args.filter_year}_{args.filter_var}_{args.filter_PD_duration}_{args.set_seed}.pkl"
        )

    return scaler.transform(data)


def dataset_statistics(X, Y, output_file):
    """Print and save basic statistics for a dataset."""
    num_samples, num_features = X.shape
    unique_labels, counts = np.unique(Y, return_counts=True)

    lines = [
        "Dataset statistics:",
        f"Number of samples: {num_samples}",
        f"Number of features: {num_features}",
        f"Number of unique labels: {len(unique_labels)}",
    ]
    for label, count in zip(unique_labels, counts):
        lines.append(f"Label {label} count: {count}, proportion: {count / len(Y):.2f}")

    for line in lines:
        print(line)
    with open(output_file, "w") as f:
        f.write("\n".join(lines) + "\n")


def save_gmm_probabilities(probabilities, PATNO_list, args, file_name=None):
    prob_df = pd.DataFrame(
        probabilities,
        columns=[f"Cluster {i + 1}" for i in range(probabilities.shape[1])],
    )
    prob_df.insert(0, "PATNO", PATNO_list)

    datasets_tag = "-".join(args.datasets)
    results_folder_name = f"results_{datasets_tag}_{args.reduction}_{args.set_seed}"
    plot_folder = f"{results_folder_name}/probabilities/"
    os.makedirs(plot_folder, exist_ok=True)
    prob_df.to_csv(f"{plot_folder}/{file_name}.csv", index=False)


def analyze_pca_components(pca_model, feature_names, args):
    np.random.seed(args.set_seed)
    random.seed(args.set_seed)

    datasets_tag = "-".join(args.datasets)
    results_folder_name = f"results_{datasets_tag}_{args.reduction}_{args.set_seed}"
    file_name = (
        f"{args.datasets}_{args.PD_type}_{args.cluster}_{args.n_clusters}_"
        f"{args.reduction}_{args.preprocess}_{args.n_dimensions}"
    )
    plot_folder = f"{results_folder_name}/PCA/"
    os.makedirs(plot_folder, exist_ok=True)

    print("Explained Variance Ratio:")
    with open(f"{plot_folder}/{file_name}_explained_variance_ratio.txt", "a") as f:
        for idx, var in enumerate(pca_model.explained_variance_ratio_):
            line = f"Principal Component {idx + 1}: {var:.4f} ({var * 100:.2f}%)"
            print(line)
            f.write(line + "\n")

    print("\nPCA Component Loadings:")
    np.savetxt("pca_components.csv", pca_model.components_, delimiter=",")
    with open(f"{plot_folder}/{file_name}_component_loadings.txt", "a") as f:
        for i, comp in enumerate(pca_model.components_):
            loadings = sorted(
                zip(feature_names, comp), key=lambda x: abs(x[1]), reverse=True
            )
            for feature, loading in loadings:
                line = f"Component {i + 1}: {feature}: {loading:.4f}"
                print(f"  {feature}: {loading:.4f}")
                f.write(line + "\n")
