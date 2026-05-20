# utils/paths_naming.py
# ---------------------------------------------------------------------
# Centralized naming, paths, tagging, and existence/skip-check helpers.
# This module must not import any other project modules to avoid cycles.
# ---------------------------------------------------------------------

import os
import re
import datetime
from glob import glob
from typing import Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture


# ============================ Small shared helpers ============================

def join_tag(x):
    if x is None:
        return "none"
    if isinstance(x, (list, tuple, np.ndarray, pd.Series)):
        return "-".join(map(str, x))
    return str(x)


def has_nontrivial_values(v) -> bool:
    """True if v contains something other than None/'none'/'' across scalars or sequences."""
    if v is None:
        return False
    if isinstance(v, (list, tuple, np.ndarray, pd.Series)):
        for x in v:
            if x is None:
                continue
            s = str(x).strip().lower()
            if s not in ("", "none"):
                return True
        return False
    s = str(v).strip().lower()
    return s not in ("", "none")


def build_filter_extras(args) -> str:
    """
    Build the _filter_*_* suffix ONLY when user actually passed filters.
    This is the single canonical implementation used across the codebase.
    """
    if not (has_nontrivial_values(getattr(args, "filter_var", None)) or
            has_nontrivial_values(getattr(args, "filter_year", None))):
        return ""
    years = getattr(args, "filter_year", None)
    vars_ = getattr(args, "filter_var", None)
    y = [str(x) for x in (years if isinstance(years, (list, tuple, np.ndarray, pd.Series)) else [years])
         if x is not None and str(x).strip().lower() not in ("", "none")]
    v = [str(x) for x in (vars_ if isinstance(vars_, (list, tuple, np.ndarray, pd.Series)) else [vars_])
         if x is not None and str(x).strip().lower() not in ("", "none")]
    y_tag = join_tag(y) if y else "all"
    v_tag = join_tag(v) if v else "all"
    return f"_filter_{y_tag}_{v_tag}"


def gmm_params_from_model(model):
    """
    Pull GMM params from a fitted sklearn GaussianMixture so replicate
    filenames match the original (covariance_type, tol, reg_covar).
    Returns a dict or None if not a GMM.
    """
    try:
        if isinstance(model, GaussianMixture):
            return {
                "covariance_type": str(model.covariance_type),
                "tol": float(getattr(model, "tol", 1e-3)),
                "reg_covar": float(getattr(model, "reg_covar", 1e-6)),
            }
    except Exception:
        pass
    return None


def canonical_divisor_tag(div) -> str:
    """
    Canonical textual tag for the AE divisor:
      integral -> '<N>.0'
      non-integral -> shortest float repr
    """
    try:
        f = float(div)
        i = int(round(f))
        if abs(f - i) < 1e-9:
            return f"{i}.0"
        return f"{f:g}"
    except Exception:
        return str(div)


def _divisor_tag_variants(div) -> List[str]:
    """
    Returns the ONLY accepted textual variants for a divisor:
      integral -> ['N', 'N.0']
      non-integral -> ['<float>']
    """
    try:
        f = float(div)
        i = int(round(f))
        if abs(f - i) < 1e-9:
            return [str(i), f"{i}.0"]
        return [f"{f:g}"]
    except Exception:
        s = str(div)
        return [s]


def _pd_types_tag(pd_type_list):
    try:
        return "-".join([str(x) for x in pd_type_list])
    except Exception:
        return str(pd_type_list)


def _now_stamp():
    return datetime.datetime.utcnow().strftime("%Y%m%d-%H%M%S")


def _var_tag_from_args(args) -> str:
    """
    Small, stable tag summarizing args.filter_var.
    Examples:
      ['UPDRS-II-Score','UPDRS-III-Score'] -> 'UPDRS-II&III'
      ['MOCA-Score'] -> 'MOCA'
    Strips any '_<answer>' suffix (e.g., 'VAR_1' -> 'VAR').
    """
    fv = getattr(args, "filter_var", None)
    if not fv:
        return ""
    vals = [str(v) for v in fv if v not in (None, "", "None")]
    if not vals:
        return ""

    bases = [v.split("_", 1)[0] for v in vals]
    cleaned = []
    for b in bases:
        u = b.upper()
        if "MOCA" in u:
            cleaned.append("MOCA")
            continue
        if u.startswith("UPDRS"):
            parts = re.split(r"[-\s]+", b)
            if len(parts) >= 2:
                cleaned.append(f"UPDRS-{parts[1].upper()}")
            else:
                cleaned.append("UPDRS")
            continue
        if u.endswith("-SCORE"):
            cleaned.append(b[: -len("-Score")])
        else:
            cleaned.append(b)

    # dedup preserve order
    seen = set()
    out: List[str] = []
    for x in cleaned:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    if not out:
        return ""
    if all(x.startswith("UPDRS-") for x in out):
        return f"UPDRS-{'&'.join([x.split('UPDRS-', 1)[1] for x in out])}"
    return "&".join(out)


def _discval_tag(args) -> str:
    """Discovery/validation tag for filenames."""
    def _norm(x):
        if x is None:
            return "none"
        if isinstance(x, (list, tuple)):
            x = ",".join(map(str, x))
        s = str(x).strip()
        if s.lower().startswith("path:"):
            p = s.split(":", 1)[1].strip() or "UNKNOWN"
            return f"file-{os.path.splitext(os.path.basename(p))[0]}"
        parts = [t.strip().lower() for t in s.split(",") if t.strip()]
        return "+".join(parts) if parts else "none"

    d = _norm(getattr(args, "discovery", None))
    v = _norm(getattr(args, "validation", None))
    if d == "none" and v == "none":
        return ""
    return f"_disc-{d}_val-{v}"


def _datasets_tag(args):
    return "-".join([str(d) for d in getattr(args, "datasets", [])])


def _scaler_dir_for(args, datasets_tag=None):
    if getattr(args, "scaler_path", None):
        return args.scaler_path
    tag = datasets_tag or _datasets_tag(args)
    return f"results_{tag}_{args.reduction}_{args.set_seed}/scalers"


def _filter_extras_tag(args) -> str:
    """Shared filter/constrained suffix used everywhere (results & models)."""
    s = build_filter_extras(args)
    if getattr(args, "constrained", False):
        s += "_constrained"
    return s


# ============================ TensorBoard directories ==========================

def tb_logdir(project: str, args, *, modality: Optional[str] = None) -> str:
    """
    Unified TB logdir builder for AE. Include 'vars=<tag>' so runs map to filters.
    project: 'ae'
    """
    project = str(project or "ae").lower()
    if project != "ae":
        project = "ae"

    var_tag = _var_tag_from_args(args) or "none"

    parts = [
        f"project={project}",
        *( [f"mod={modality}"] if modality else [] ),
        f"recon={getattr(args,'ae_recon_kind','binomial')}",
        f"vars={var_tag}",
        f"n_features={getattr(args, 'n_dimensions', 'NA')}",
        f"dropout={getattr(args, 'ae_dropout', 'NA')}",
        f"divisor={getattr(args, 'ae_divisor', 'NA')}",
        f"round={getattr(args, 'ae_round', 'NA')}",
        f"pre={getattr(args, 'preprocess', 'none')}",
        f"corr={getattr(args, 'correction', 'none')}",
        f"seed={getattr(args, 'set_seed', 'NA')}",
        _now_stamp(),
    ]
    root = getattr(args, "tb_log_dir", getattr(args, "tb_root", "runs"))
    return os.path.join(root, *parts)


# ====================== AE paths & filenames (checkpoints) =====================

def _base_root(all_instances: bool, models_root: Optional[str] = None) -> str:
    if models_root:
        return models_root
    return "models/autoencoder/all_instances" if all_instances else "models/autoencoder"


def _filename_bases(modality: str, args, all_instances: bool) -> Tuple[str, str, str]:
    """
    Return (base, legacy_divisor_base, underscore_recon_base) WITHOUT extension/path.
    These include the variable tag and constraint tag consistently.
    """
    recon = str(getattr(args, "ae_recon_kind", "binomial")).lower()
    var_tag = _var_tag_from_args(args)
    var_piece = f"_vars-{var_tag}" if var_tag else ""

    if all_instances:
        # matches historical all_instances naming used for inference
        base = (
            f"{modality}_{int(args.n_dimensions)}_{args.preprocess}_{args.correction}_{args.set_seed}_"
            f"{args.ae_divisor}_{args.ae_round}_{args.ae_dropout}_recon-{recon}{var_piece}"
        )
        base_legacy = (
            f"{modality}_{int(args.n_dimensions)}_{args.preprocess}_{args.correction}_{args.set_seed}_"
            f"{args.ae_divisor}.0_{args.ae_round}_{args.ae_dropout}_recon-{recon}{var_piece}"
        )
        base_underscore = (
            f"{modality}_{int(args.n_dimensions)}_{args.preprocess}_{args.correction}_{args.set_seed}_"
            f"{args.ae_divisor}_{args.ae_round}_{args.ae_dropout}_recon_{recon}{var_piece}"
        )
        return base, base_legacy, base_underscore

    # constrained (non-all_instances) naming — includes dataset/PV filters
    pd_tag = _pd_types_tag(getattr(args, "PD_type", ["PD"]))
    base = (
        f"{modality}_{args.n_dimensions}_{args.preprocess}_{pd_tag}_{args.correction}_{args.set_seed}_"
        f"{getattr(args,'filter_var',None)}_{getattr(args,'filter_year',None)}_{getattr(args,'filter_PD_duration',None)}_"
        f"{args.ae_divisor}_{args.ae_round}_{args.ae_dropout}_recon-{recon}{var_piece}"
    )
    base_legacy = base.replace(f"_{args.ae_divisor}_", f"_{args.ae_divisor}.0_")
    base_underscore = base.replace(f"_recon-{recon}", f"_recon_{recon}")

    return base, base_legacy, base_underscore


def resolve_ae_ckpt_with_divisor_fallback(ckpt_path: str, div) -> str:
    """
    Given a ckpt path (usually built with canonical N.0), try the
    alternative N form if integral (and vice-versa). Returns the first
    existing path, or the original if none exist.
    """
    variants = {ckpt_path}

    tags = _divisor_tag_variants(div)
    if len(tags) == 2:
        a, b = tags  # e.g., '2', '2.0'
        # underscore-delimited & boundary-adjacent replacements
        variants.add(ckpt_path.replace(f"_{a}_", f"_{b}_"))
        variants.add(ckpt_path.replace(f"_{b}_", f"_{a}_"))
        variants.add(ckpt_path.replace(f"_{a}.", f"_{b}."))
        variants.add(ckpt_path.replace(f"/{a}_", f"/{b}_"))
        variants.add(ckpt_path.replace(f"_{a}/", f"_{b}/"))

    for p in variants:
        if os.path.isfile(p):
            return p
    return ckpt_path


def ae_build_candidate_ckpt_paths(
    modality: str,
    args,
    all_instances: bool = True,
    models_root: Optional[str] = None
) -> List[str]:
    """
    Unified list of candidate checkpoint paths (with fallbacks).
    Used by BOTH training (pre-fit reuse) and inference.
    """
    root = _base_root(all_instances, models_root)
    base, base_legacy, base_underscore = _filename_bases(modality, args, all_instances)
    candidates = [
        os.path.join(root, f"{base}.pth"),
        os.path.join(root, f"{base_legacy}.pth"),
        os.path.join(root, f"{base_underscore}.pth"),
    ]

    # divisor fallback variants for each
    out: List[str] = []
    div = getattr(args, "ae_divisor", 3.0)
    for c in candidates:
        c2 = resolve_ae_ckpt_with_divisor_fallback(c, div)
        if c2 not in out:
            out.append(c2)
        if c not in out:
            out.append(c)
    return out


def ae_training_paths(
    modality: str,
    args,
    all_instances: bool = True,
    models_root: Optional[str] = None
) -> Tuple[str, str]:
    """
    Canonical training save path (final) and temp path.
    Training always saves to the *first (canonical)* base style, and inference
    is flexible via ae_build_candidate_ckpt_paths.
    """
    root = _base_root(all_instances, models_root)
    base, _, _ = _filename_bases(modality, args, all_instances)
    final_path = os.path.join(root, f"{base}.pth")
    temp_path = os.path.join(root, "temp", f"{base}.pth")
    return final_path, temp_path


# ============================== Results naming ================================

def build_run_stem(
    args,
    datasets_tag: str,
    pd_tag: str,
    filter_PD: str,
    n_clusters: int,
    *,
    gmm_params: dict = None,
) -> str:
    """
    Standard filename stem (original scheme) with consistent suffixes.
    """
    reduction_name = (args.reduction or "pca").lower()
    cluster_name = (args.cluster or "gmm").lower()

    stem = (
        f"{datasets_tag}_{pd_tag}_{filter_PD}_"
        f"{cluster_name}_{int(n_clusters)}_"
        f"{reduction_name}_{args.preprocess}_{int(args.n_dimensions)}_{args.correction}"
    )

    if reduction_name == "autoencoder":
        div = canonical_divisor_tag(args.ae_divisor)
        recon = str(getattr(args, "ae_recon_kind", "binomial")).lower()
        stem += f"_ae_{div}_{args.ae_round}_{args.ae_dropout}_recon-{recon}"

    elif reduction_name == "umap":
        stem += f"_umap_{args.umap_neighbors}_{args.umap_mindist}_{args.umap_metric}"

    if cluster_name == "gmm" and isinstance(gmm_params, dict):
        stem += f"_{gmm_params['covariance_type']}_{gmm_params['tol']}_{gmm_params['reg_covar']}"

    return stem


# ======================== Skip-check / existence helpers ======================

def _gmm_param_grid():
    return {
        "covariance_type": ["full", "diag", "tied"],
        "tol": [1e-4, 1e-3, 1e-2],
        "reg_covar": [1e-6, 1e-5, 1e-4],
        "n_clusters": [2, 3, 4],
    }


def _build_param_list_for_skip(args):
    """Cheap reconstruction of parameter sweeps (no data load)."""
    if args.cluster == "gmm":
        grid = _gmm_param_grid()
        return [
            {"covariance_type": cv, "tol": tol, "reg_covar": rc, "n_clusters": nc}
            for cv in grid["covariance_type"]
            for tol in grid["tol"]
            for rc in grid["reg_covar"]
            for nc in grid["n_clusters"]
        ]
    else:
        # For kmedoids, kmedians, laplace, kmeans, spectral, hierarchical, dbscan, hdbscan:
        return [{"covariance_type": None, "tol": None, "reg_covar": None, "n_clusters": args.n_clusters}]


def _make_results_root(args, datasets_tag):
    return f"results_{datasets_tag}_{args.reduction}_{args.set_seed}"


def _stem_variants_for_check(stem: str, args) -> List[str]:
    """
    Return a list of stem variants to try when checking for existing files.
    Covers:
      - AE divisor formatting via _divisor_tag_variants(): N <-> N.0
      - PD duplication: _PD_PD  ->  _PD
      - Back-compat: optional removal of `_recon-<kind>` tag (older runs had no recon tag)
    """
    variants = {stem}

    # AE divisor variants (only if two variants exist)
    tags = _divisor_tag_variants(getattr(args, "ae_divisor", None))
    if len(tags) == 2:
        a, b = tags
        more = set()
        for s in variants:
            more.add(s.replace(f"_{a}_", f"_{b}_"))
            more.add(s.replace(f"_{b}_", f"_{a}_"))
            more.add(s.replace(f"_{a}.", f"_{b}."))
            more.add(s.replace(f"/{a}_", f"/{b}_"))
            more.add(s.replace(f"_{a}/", f"_{b}/"))
        variants |= more

    # PD duplication variant
    more = set()
    for s in variants:
        if "_PD_PD" in s:
            more.add(s.replace("_PD_PD", "_PD"))
    variants |= more

    # Drop `_recon-<kind>` to match older outputs
    recon = str(getattr(args, "ae_recon_kind", "binomial")).lower()
    more = set()
    for s in variants:
        tag = f"_recon-{recon}"
        if tag in s:
            more.add(s.replace(tag, ""))
    variants |= more

    return sorted(variants)


def _any(globs_: Iterable[str]) -> bool:
    return any(len(glob(p)) > 0 for p in globs_)


def _original_and_rep_paths_exist(args, datasets_tag: str,
                                  stem_or_patterns: Union[str, List[str]],
                                  extras: str) -> bool:
    """
    Given a filename stem (or list of stems/patterns) and extras, check if BOTH:
      - original cluster_stats/<stem><extras>.csv
      - replicated/cluster_stats/replicated_<datasets_tag>_<stem><extras>.csv
    exist. If --replicate is False, only the original file is required.

    Supports wildcards in stem_or_patterns via glob().
    """
    root = _make_results_root(args, datasets_tag)
    stems = [stem_or_patterns] if isinstance(stem_or_patterns, str) else list(stem_or_patterns)

    def exists_for_one(stem_pat: str) -> bool:
        orig = os.path.join(root, "cluster_stats", f"{stem_pat}{extras}.csv")
        orig_ok = _any([orig])

        if not getattr(args, "replicate", False):
            return orig_ok

        rep = os.path.join(root, "replicated", "cluster_stats",
                           f"replicated_{datasets_tag}_{stem_pat}{extras}.csv")
        rep_ok = _any([rep])
        return orig_ok and rep_ok

    # If any variant/pattern confirms existence, we consider this combo done.
    return any(exists_for_one(s) for s in stems)


def _experiment_already_done(args) -> bool:
    """
    Fast, filesystem-only check to skip runs that already produced cluster_stats.
    Works for all clusterers.
    Returns True only if *every* planned combo is already present.

    Prints which patterns satisfied the check (or what's missing).
    """
    datasets_tag = "-".join(getattr(args, "datasets", []))
    pd_tag = _pd_types_tag(getattr(args, "PD_type", ["PD"]))
    filter_PD = f"{getattr(args, 'filter_PD_duration', None)}Y" if getattr(args, "filter_PD_duration", None) is not None else "all"

    # extras that are appended after build_run_stem()
    extras = build_filter_extras(args)
    params_list = _build_param_list_for_skip(args)
    root = _make_results_root(args, datasets_tag)

    def _report_matches(stem_pat: str) -> bool:
        """Print and return True if (orig and replicated, if needed) exist for this pattern."""
        orig = os.path.join(root, "cluster_stats", f"{stem_pat}{extras}.csv")
        orig_hits = glob(orig)
        orig_ok = bool(orig_hits)

        if orig_hits:
            print(f"[FOUND] original cluster_stats ({stem_pat}):")
            for p in orig_hits: print(f"  - {p}")

        if not getattr(args, "replicate", False):
            return orig_ok

        rep = os.path.join(root, "replicated", "cluster_stats",
                           f"replicated_{datasets_tag}_{stem_pat}{extras}.csv")
        rep_hits = glob(rep)
        rep_ok = bool(rep_hits)

        if rep_hits:
            print(f"[FOUND] replicated cluster_stats ({stem_pat}):")
            for p in rep_hits: print(f"  - {p}")

        return orig_ok and rep_ok

    for params in params_list:
        # Build a filename stem (or pattern) and generate robust variants
        if getattr(args, "cluster", "gmm") == "gmm":
            ncl = params["n_clusters"]
            base_stem = build_run_stem(
                args=args, datasets_tag=datasets_tag, pd_tag=pd_tag,
                filter_PD=filter_PD, n_clusters=ncl, gmm_params=params
            )
            stems = _stem_variants_for_check(base_stem, args)

        else:
            base_stem = build_run_stem(
                args=args, datasets_tag=datasets_tag, pd_tag=pd_tag,
                filter_PD=filter_PD, n_clusters=int(getattr(args, "n_clusters", 0) or 1)
            )
            stems = _stem_variants_for_check(base_stem, args)

        # Try each stem variant/pattern; stop at the first that fully satisfies existence
        satisfied = False
        for s in stems:
            print(f"[CHECK] Looking for outputs with stem pattern: {s}{extras}")
            if _report_matches(s):
                print(f"[OK] Satisfied by stem pattern: {s}{extras}\n")
                satisfied = True
                break

        if not satisfied:
            # Print a helpful summary for the first variant to guide debugging
            first = stems[0] if stems else "<none>"
            print(f"[MISSING] Outputs not fully found for any variant of stem '{first}{extras}'.")
            print("          Checked variants:")
            for s in stems:
                print(f"            - {s}{extras}")
            return False

    # If every planned combination already exists, we can skip.
    print("[ALL FOUND] Every planned combo already has outputs. ✅")
    return True
