# utils/filtering.py

import os
import random
from typing import Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from utils.data import get_data

VALID_DATASETS = {"ppmi", "pdbp", "steady"}


# ---------------------------------------------------------------------------
# Core readers & parsers
# ---------------------------------------------------------------------------

def _read_patnos_file(path: str) -> np.ndarray:
    """
    Robust reader for PATNO files. Accepts .txt or .csv.
    - If single-column: uses the first column.
    - If multi-column: tries PATNO/patno column.
    Returns an array of str PATNOs.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Patients file not found: {path}")

    try:
        df = pd.read_csv(path, header=None)
    except Exception:
        df = pd.read_csv(path)

    if df.shape[1] == 1:
        col = df.columns[0]
        vals = df[col].astype(str).values
        return vals
    else:
        for cand in ["PATNO", "patno", "Patno"]:
            if cand in df.columns:
                return df[cand].astype(str).values

    return df[df.columns[0]].astype(str).values


def _parse_selector(value: Optional[Union[str, List[str]]]) -> Optional[Union[Tuple[str, str], List[str]]]:
    """
    Parses args.discovery or args.validation.

    Returns:
      - ('path', '/path/to/file') if value starts with 'path:'
      - ['ppmi', 'pdbp', ...] if value lists dataset codes
      - None if no value

    Accepts comma-separated string or list of strings for dataset selectors.
    """
    if value is None:
        return None

    if isinstance(value, str):
        v = value.strip()
        if v.lower().startswith("path:"):
            path = v.split(":", 1)[1].strip()
            if not path:
                raise ValueError("Split spec 'path:' provided without an actual path.")
            return ("path", path)
        else:
            parts = [p.strip().lower() for p in v.split(",") if p.strip() != ""]
            if not parts:
                return None
            for p in parts:
                if p not in VALID_DATASETS:
                    raise ValueError(f"Invalid dataset selector '{p}'. Valid options: {sorted(VALID_DATASETS)}.")
            return parts

    if isinstance(value, list):
        parts = [str(p).strip().lower() for p in value if str(p).strip() != ""]
        if not parts:
            return None
        # allow path only if value is a single-item list like ['path:/file']
        if len(parts) == 1 and parts[0].startswith("path:"):
            path = parts[0].split(":", 1)[1].strip()
            if not path:
                raise ValueError("Split spec 'path:' provided without an actual path.")
            return ("path", path)
        for p in parts:
            if p not in VALID_DATASETS:
                raise ValueError(f"Invalid dataset selector '{p}'. Valid options: {sorted(VALID_DATASETS)}.")
        return parts

    raise ValueError("Split spec must be a string like 'ppmi,pdbp' or 'path:/file', or a list of dataset strings.")


def _parse_discovery_validation(args) -> Tuple[Optional[Tuple[str, str, str]], Optional[List[str]], Optional[List[str]]]:
    """
    Parses args.discovery and args.validation.

    Returns a tuple:
      (path_mode, discovery_sets, validation_sets)

      - path_mode is ('path', discovery_path, validation_path) or None
      - discovery_sets is list of dataset codes or None
      - validation_sets is list of dataset codes or None

    Rules:
      - If one is a 'path:' spec, the other must also be 'path:'.
      - If using 'path:', both files must exist.
      - If not 'path:', the values must be dataset selectors (ppmi, pdbp, steady).
    """
    disc_raw = _parse_selector(getattr(args, "discovery", None))
    val_raw = _parse_selector(getattr(args, "validation", None))

    # Case 1: neither provided
    if disc_raw is None and val_raw is None:
        return None, None, None

    # If one is path, both must be path
    if isinstance(disc_raw, tuple) or isinstance(val_raw, tuple):
        if not (isinstance(disc_raw, tuple) and isinstance(val_raw, tuple)):
            raise ValueError("If one of discovery/validation uses 'path:', the other must also use 'path:'.")
        # Both are tuples like ('path', '/file')
        _, disc_path = disc_raw
        _, val_path = val_raw
        if not os.path.exists(disc_path):
            raise FileNotFoundError(f"Discovery path not found: {disc_path}")
        if not os.path.exists(val_path):
            raise FileNotFoundError(f"Validation path not found: {val_path}")
        return ("path", disc_path, val_path), None, None

    # Dataset selector mode
    disc_sets = disc_raw if isinstance(disc_raw, list) else []
    val_sets = val_raw if isinstance(val_raw, list) else []

    # It is allowed that validation is empty (no val set)
    # It is allowed that discovery is empty too, meaning do not subset by dataset at step 5
    return None, disc_sets if disc_sets else None, val_sets if val_sets else None


def _load_patnos_from_discovery_validation_paths(path_mode: Tuple[str, str, str], val_data: bool) -> np.ndarray:
    """
    Loads PATNOs directly from explicit discovery/validation files.
    """
    _, disc_path, val_path = path_mode
    chosen = val_path if val_data else disc_path
    print(f"Loading patients from explicit {'validation' if val_data else 'discovery'} path: {chosen} ...")
    patnos = _read_patnos_file(chosen)
    patnos = np.array(sorted(set(map(str, patnos))), dtype=str)
    print(f"Loaded {len(patnos)} patients from explicit {'validation' if val_data else 'discovery'} split.")
    return patnos


def _load_patnos_from_modalities(args) -> np.ndarray:
    """
    Build the patient pool by:
      - call get_data(dataset=mod, args=args) and INTERSECT PATNOs across mods
    """
    mod_patno_list: List[np.ndarray] = []

    for mod in getattr(args, "datasets", []):
        print(f"Loading PATNOs from dataset loader for '{mod}' ...")
        _, patnos, _ = get_data(dataset=mod, args=args)
        mod_patno_list.append(pd.Series(patnos).astype(str).values)

    if not mod_patno_list:
        raise RuntimeError("No datasets provided in args.datasets and no discovery/validation split specified.")

    common = set(mod_patno_list[0])
    for arr in mod_patno_list[1:]:
        common &= set(arr)

    patno_list = np.array(sorted(common), dtype=str)
    print(f"Number of common patients in all datasets: {len(patno_list)}")
    return patno_list


# ---------------------------------------------------------------------------
# Shared reporting & filters
# ---------------------------------------------------------------------------

def _print_dataset_counts(patnos: Iterable[str], cs_df: pd.DataFrame, prefix: str = "") -> Tuple[List[str], List[str], List[str]]:
    if "dataset" not in cs_df.columns:
        raise KeyError(
            "Column 'dataset' not found in the cross-sectional CSV. "
            "This column is required and must contain the cohort label for each patient "
            "(expected values: 'PPMI', 'PDBP', 'Steady'). "
            f"Available columns: {list(cs_df.columns[:10])}"
        )
    s_patnos = set(map(str, patnos))
    ppmi = cs_df.loc[cs_df["dataset"] == "PPMI", "PATNO"].astype(str).tolist()
    pdbp = cs_df.loc[cs_df["dataset"] == "PDBP", "PATNO"].astype(str).tolist()
    steady = cs_df.loc[cs_df["dataset"] == "Steady", "PATNO"].astype(str).tolist()

    ppmi_in = [p for p in s_patnos if p in ppmi]
    pdbp_in = [p for p in s_patnos if p in pdbp]
    steady_in = [p for p in s_patnos if p in steady]

    if prefix:
        print(prefix)
    print(f"Number of patients from PPMI: {len(ppmi_in)}")
    print(f"Number of patients from PDBP: {len(pdbp_in)}")
    print(f"Number of patients from Steady: {len(steady_in)}")

    return ppmi_in, pdbp_in, steady_in


def _filter_by_pd_type(
    patnos: np.ndarray,
    cs_df: pd.DataFrame,
    pd_types: List[str],
) -> np.ndarray:
    if not pd_types or (len(pd_types) == 1 and pd_types[0] == "all"):
        return patnos

    print("Filtering for patients with ENROLL_STATUS in {Enrolled, Withdrew, Withdraw Deceased, Complete, NaN} ...")
    df = cs_df.copy()
    df = df[df["PART_STAT-ENROLL_STATUS"].isin(["Enrolled", "Withdrew", "Complete", "Withdraw Deceased", np.nan])]

    df["CONSENSUS_PD"] = df["PART_STAT-COHORT"]
    df["CONSENSUS_HC"] = (df["CONSENSUS_PD"] == 2).astype(int)

    for g in ["LRRK2", "GBA", "SNCA", "PRKN", "PINK1"]:
        col = f"CONSENSUS_{g}"
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].fillna(0), errors="coerce").fillna(0).astype(int)

    df["CONSENSUS_sporadic"] = (
        (df.get("CONSENSUS_LRRK2", 0) == 0)
        & (df.get("CONSENSUS_GBA", 0) == 0)
        & (df.get("CONSENSUS_SNCA", 0) == 0)
        & (df.get("CONSENSUS_PRKN", 0) == 0)
        & (df.get("CONSENSUS_PINK1", 0) == 0)
        & (df["CONSENSUS_PD"] == 1)
    ).astype(int)

    mask = None
    for pd_t in pd_types:
        col = f"CONSENSUS_{pd_t}"
        if col not in df.columns:
            raise KeyError(f"Requested PD type '{pd_t}' not found as column '{col}' in cross-sectional data.")
        cond = (df[col] == 1)
        mask = cond if mask is None else (mask | cond)

    filtered_patnos = df.loc[mask, "PATNO"].astype(str).values
    print(f"Filtered to PD types {pd_types}: {len(filtered_patnos)} candidates before intersecting with current pool.")

    s = set(map(str, patnos))
    out = np.array(sorted(s.intersection(set(filtered_patnos))), dtype=str)
    print(f"Number of {pd_types} patients after intersection: {len(out)}")
    return out


def _normalize_filter_args(args) -> Tuple[Optional[List[str]], Optional[List[str]]]:
    fy = getattr(args, "filter_year", None)
    fv = getattr(args, "filter_var", None)

    def _clean(x):
        if x is None:
            return None
        if isinstance(x, (list, tuple)):
            vals = [str(v) for v in x if str(v) not in {"", "None", "none", "NULL", "NaN"}]
            return vals if len(vals) > 0 else None
        sx = str(x)
        if sx in {"", "None", "none", "NULL", "NaN"}:
            return None
        return [sx]

    fy = _clean(fy)
    fv = _clean(fv)
    return fy, fv


def _filter_by_variables(
    patnos: np.ndarray,
    filter_year: Optional[List[str]],
    filter_var: Optional[List[str]],
    long_df: Optional[pd.DataFrame],
    long_path: str,
) -> np.ndarray:
    if not filter_year or not filter_var:
        return patnos

    print(f"Filtering for variables {filter_var} in years {filter_year} ...")

    var_specific = {}
    vars_plain: List[str] = []
    for v in filter_var:
        if "_" in v:
            base, answer = v.split("_", 1)
            var_specific[base] = answer
            vars_plain.append(base)
        else:
            vars_plain.append(v)
    vars_plain = list(dict.fromkeys(vars_plain))

    if long_df is None or long_df.empty:
        clinical = pd.read_csv(long_path, low_memory=False)
    else:
        clinical = long_df.copy()

    clinical["PATNO"] = clinical["PATNO"].astype(str)

    cols = [c for c in clinical.columns if c not in {"PATNO", "dataset"}]
    filter_cols = []
    for c in cols:
        parts = c.split("_")
        if len(parts) >= 3:
            year = parts[1]
            var = parts[2]
            if var in vars_plain and year in set(map(str, filter_year)):
                filter_cols.append(c)

    print(f"Matched {len(filter_cols)} longitudinal columns.")

    if len(filter_cols) == 0:
        sample = [c for c in clinical.columns if c not in {"PATNO", "dataset"}][:8]
        raise RuntimeError(
            f"No longitudinal columns matched filter_var={filter_var} at timepoint(s) {filter_year}.\n"
            f"Columns must follow the naming convention: PATNO_<Timepoint>_<VariableName>\n"
            f"  e.g. PATNO_Y02_UPDRS-III-Score, PATNO_diffY03_MoCA-Score\n"
            f"Sample columns found in longitudinal CSV: {sample}\n"
            f"Check that --filter_var names and --filter_year timepoints match your CSV column names exactly."
        )

    keep_cols = ["PATNO"] + filter_cols
    clinical = clinical[keep_cols].dropna()

    for var, answer in var_specific.items():
        print(f"Filtering for specific answer '{answer}' in variable '{var}' ...")
        target_cols = [c for c in filter_cols if c.split("_")[2] == var]
        if not target_cols:
            raise RuntimeError(f"No longitudinal columns found for variable '{var}' to enforce a specific answer.")
        for c in target_cols:
            with pd.option_context("mode.use_inf_as_na", True):
                clinical = clinical[clinical[c].astype(float).astype(int) == int(answer)]

    patno_have_vars = set(clinical["PATNO"].astype(str).tolist())
    out = np.array([p for p in patnos.astype(str) if p in patno_have_vars], dtype=str)
    print(f"Number of patients after variable filter: {len(out)}")
    return out


def _filter_by_pd_duration(
    patnos: np.ndarray,
    cs_df: pd.DataFrame,
    pd_duration,  # float/int or [min, max]
) -> np.ndarray:
    if pd_duration is None:
        return patnos

    print(f"Filtering for PD duration using COMPUTE-PD_DURATION_BL with rule: {pd_duration} ...")
    df = cs_df.copy()
    df = df.dropna(subset=["COMPUTE-PD_DURATION_BL"])

    if isinstance(pd_duration, (list, tuple)) and len(pd_duration) == 2:
        min_lim, max_lim = pd_duration
        df = df[(df["COMPUTE-PD_DURATION_BL"] >= min_lim) & (df["COMPUTE-PD_DURATION_BL"] <= max_lim)]
    else:
        df = df[df["COMPUTE-PD_DURATION_BL"] <= pd_duration]

    allowed = set(df["PATNO"].astype(str).tolist())
    out = np.array([p for p in patnos.astype(str) if p in allowed], dtype=str)
    print(f"Number of patients after PD duration filter: {len(out)}")
    return out


def _subset_by_dataset_choice(
    patnos: np.ndarray,
    cs_df: pd.DataFrame,
    dataset_choice: Optional[List[str]],
) -> np.ndarray:
    """
    Subsets PATNOs by dataset_choice using cs_df["dataset"] labels.
    dataset_choice is a list like ['ppmi','pdbp'] or None.
    """
    if not dataset_choice:
        return patnos

    wanted = set()
    for d in dataset_choice:
        if d == "ppmi":
            wanted |= set(cs_df.loc[cs_df["dataset"] == "PPMI", "PATNO"].astype(str))
        elif d == "pdbp":
            wanted |= set(cs_df.loc[cs_df["dataset"] == "PDBP", "PATNO"].astype(str))
        elif d == "steady":
            wanted |= set(cs_df.loc[cs_df["dataset"] == "Steady", "PATNO"].astype(str))
    out = np.array(sorted(set(map(str, patnos)).intersection(wanted)), dtype=str)
    print(f"Subset by dataset choice {dataset_choice}: {len(out)}")
    return out


# ---------------------------------------------------------------------------
# Harmonized filtering for "main" (single split) and AE (train + val)
# ---------------------------------------------------------------------------

def filtering_main(
    args,
    val_data: bool = False,
    clin_path: Optional[str] = None,
    cs_data: Optional[pd.DataFrame] = None,
    long_data: Optional[pd.DataFrame] = None,
    all_data: bool = False,
) -> np.ndarray:
    """
    Harmonized filtering for a single split (discovery or validation depending on val_data).

    Steps (for BOTH discovery and validation):
      1) Initial PATNO pool:
         - If explicit 'path:' splits are given, load the corresponding file (discovery if val_data=False, validation if val_data=True).
         - Else, intersect PATNOs across the selected modalities.
      2) PD type filter (args.PD_type).
      3) Variable/year filter (args.filter_year + args.filter_var).
      4) PD duration filter (args.filter_PD_duration).
      5) Optional dataset subsetting if dataset selectors were provided:
         - Use discovery selectors for val_data=False, validation selectors for val_data=True.
      6) Legacy ordering for 'all_data' and 'all_geno' cases (only when no dataset selectors were provided).
    """
    np.random.seed(args.set_seed)
    random.seed(args.set_seed)

    # Load CS data once
    if cs_data is None or getattr(cs_data, "empty", False):
        cs_path = getattr(args, "cross_sectional_data", None)
        if not cs_path:
            raise ValueError(
                "--cross_sectional_data is required. "
                "Pass the path to your cross-sectional CSV as a CLI argument."
            )
        cs_df = pd.read_csv(cs_path, low_memory=False)
    else:
        cs_df = cs_data.copy()

    # Parse discovery/validation
    path_mode, discovery_sets, validation_sets = _parse_discovery_validation(args)

    # 1) Initial pool
    if path_mode is not None:
        patnos = _load_patnos_from_discovery_validation_paths(path_mode, val_data=val_data)
        used_dataset_selectors = False
    else:
        patnos = _load_patnos_from_modalities(args)
        used_dataset_selectors = (discovery_sets is not None or validation_sets is not None)

    _print_dataset_counts(patnos, cs_df, prefix="Initial dataset counts:")

    # 2) PD type
    pd_types = getattr(args, "PD_type", ["all"])
    patnos = _filter_by_pd_type(patnos, cs_df, pd_types)
    print(f"Number of {pd_types} patients: {len(patnos)}")
    _print_dataset_counts(patnos, cs_df)

    # 3) Variable/year
    filter_year, filter_var = _normalize_filter_args(args)
    resolved_clin_path = clin_path or getattr(args, "longitudinal_data", None)
    patnos = _filter_by_variables(
        patnos=patnos,
        filter_year=filter_year,
        filter_var=filter_var,
        long_df=long_data,
        long_path=resolved_clin_path,
    )
    _print_dataset_counts(patnos, cs_df)

    # 4) PD duration
    patnos = _filter_by_pd_duration(
        patnos=patnos,
        cs_df=cs_df,
        pd_duration=getattr(args, "filter_PD_duration", None),
    )
    _print_dataset_counts(patnos, cs_df)

    # 5) dataset selectors (only if provided and not using explicit paths)
    if used_dataset_selectors:
        chosen_sets = validation_sets if val_data else discovery_sets
        patnos = _subset_by_dataset_choice(patnos, cs_df, chosen_sets)
        _print_dataset_counts(patnos, cs_df)
    else:
        if all_data:
            ppmi_in, pdbp_in, steady_in = _print_dataset_counts(patnos, cs_df)
            patnos = np.array(ppmi_in + pdbp_in + steady_in, dtype=str)
        elif any("all_geno" in d for d in getattr(args, "datasets", [])):
            ppmi_in, pdbp_in, steady_in = _print_dataset_counts(patnos, cs_df)
            if val_data:
                patnos = np.array(pdbp_in + steady_in, dtype=str)
            else:
                patnos = np.array(ppmi_in, dtype=str)

    patnos = np.array(sorted(set(map(str, patnos))), dtype=str)
    return patnos


def filtering_modality_ae(
    args,
    clin_path: Optional[str] = None,
    cs_data: Optional[pd.DataFrame] = None,
    long_data: Optional[pd.DataFrame] = None,
) -> Tuple[List[str], List[str]]:
    """
    Build AE TRAIN and VALIDATION patient lists with logic harmonized to filtering_main.

    Harmonized steps (applied symmetrically):
      1) Determine base pools:
         - If explicit paths were given (path:), TRAIN = discovery file, VALID = validation file.
         - Else, start both from the same modality-intersection pool.
      2) Apply PD type filter to each pool.
      3) Apply variable/year filter to each pool.
      4) Apply PD duration filter to each pool.
      5) If dataset selectors were provided (and NOT using explicit paths):
         - TRAIN := subset by discovery selectors
         - VALID := subset by validation selectors
         - If one side is not provided, we do NOT infer; it will equal the fully-filtered pool.
      6) Sort, deduplicate, and return (train_ids, val_ids).

    Notes:
      • When using explicit paths, we DO NOT try to infer or union; we strictly use the given files
        and apply the same filters to each.
      • We do not forcibly make train/val disjoint (explicit files may overlap by design).
    """
    np.random.seed(getattr(args, "set_seed", 43))
    random.seed(getattr(args, "set_seed", 43))

    long_path = clin_path or getattr(args, "longitudinal_data", None)

    if cs_data is None or getattr(cs_data, "empty", False):
        cs_path = getattr(args, "cross_sectional_data", None)
        if not cs_path:
            raise ValueError(
                "--cross_sectional_data is required. "
                "Pass the path to your cross-sectional CSV as a CLI argument."
            )
        cs_df = pd.read_csv(cs_path, low_memory=False)
    else:
        cs_df = cs_data.copy()
    cs_df["PATNO"] = cs_df["PATNO"].astype(str)

    # Parse discovery/validation spec
    path_mode, discovery_sets, validation_sets = _parse_discovery_validation(args)

    # 1) Base pools (train_pool/raw, val_pool/raw)
    if path_mode is not None:
        _, disc_path, val_path = path_mode
        print(f"[AE] Using explicit split files.\n  discovery: {disc_path}\n  validation: {val_path}")
        train_pool = _read_patnos_file(disc_path)
        val_pool   = _read_patnos_file(val_path)
    else:
        # same starting pool; subsetting will happen at step 5 if selectors were provided
        base_pool = _load_patnos_from_modalities(args)
        train_pool = base_pool.copy()
        val_pool   = base_pool.copy()

    # 2) PD type
    pd_types = getattr(args, "PD_type", ["all"])
    train_pool = _filter_by_pd_type(np.asarray(train_pool, dtype=str), cs_df, pd_types)
    val_pool   = _filter_by_pd_type(np.asarray(val_pool,   dtype=str), cs_df, pd_types)

    # 3) variable/year
    filter_year, filter_var = _normalize_filter_args(args)
    train_pool = _filter_by_variables(
        patnos=train_pool,
        filter_year=filter_year,
        filter_var=filter_var,
        long_df=long_data,
        long_path=long_path,
    )
    val_pool = _filter_by_variables(
        patnos=val_pool,
        filter_year=filter_year,
        filter_var=filter_var,
        long_df=long_data,
        long_path=long_path,
    )

    # 4) PD duration
    train_pool = _filter_by_pd_duration(
        patnos=train_pool,
        cs_df=cs_df,
        pd_duration=getattr(args, "filter_PD_duration", None),
    )
    val_pool = _filter_by_pd_duration(
        patnos=val_pool,
        cs_df=cs_df,
        pd_duration=getattr(args, "filter_PD_duration", None),
    )

    # 5) Dataset selectors (ONLY when not using explicit 'path:' files)
    if path_mode is None:
        # If selectors provided, subset accordingly; if not, we keep the filtered pools as-is
        if discovery_sets is not None:
            train_pool = _subset_by_dataset_choice(train_pool, cs_df, discovery_sets)
        if validation_sets is not None:
            val_pool   = _subset_by_dataset_choice(val_pool,   cs_df, validation_sets)

    # 6) Finalize
    train_ids = sorted(set(map(str, train_pool)))
    val_ids   = sorted(set(map(str, val_pool)))

    print(f"[AE SPLIT] TRAIN: {len(train_ids)} | VALID: {len(val_ids)}")
    _print_dataset_counts(np.array(val_ids, dtype=str), cs_df, prefix="[AE] Validation composition:")
    _print_dataset_counts(np.array(train_ids, dtype=str), cs_df, prefix="[AE] Training composition:")

    return list(train_ids), list(val_ids)
