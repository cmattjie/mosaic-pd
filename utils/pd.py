import pandas as pd
import numpy as np
import os

os.environ["TQDM_DISABLE"] = "1"

from tqdm import tqdm
import warnings
from statsmodels.tools.sm_exceptions import ValueWarning

warnings.filterwarnings("ignore", category=ValueWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore")

import pingouin as pg
import logging
import scipy.stats as stats


# -----------------------------
# Timepoint-column cache
# -----------------------------
def build_timepoint_cache(df: pd.DataFrame):
    """
    Pre-index columns by timepoint so filter_timepoint can select/rename fast.
    Assumes columns are like '<SCALE>_<TP>_<FEATURE>' (same as current code).
    Returns: { TP: {"cols": [original_cols], "names": [renamed_cols]} }
    """
    cache = {}
    for col in df.columns:
        parts = col.split("_")
        if len(parts) >= 3:
            tp = parts[1]   # we currently match f"_{timepoint}_"
            feat = parts[2] # current code uses [2] as renamed col
            bucket = cache.setdefault(tp, {"cols": [], "names": []})
            bucket["cols"].append(col)
            bucket["names"].append(feat)
    return cache


def filter_timepoint(data_df, timepoint, tp_cache=None):
    """
    Fast path uses a precomputed tp_cache; fallback keeps original behavior.
    """
    # save PATNO list
    patno = data_df["PATNO"]
    has_cluster = "Cluster" in data_df.columns
    if has_cluster:
        cluster = data_df["Cluster"]

    if tp_cache is not None and timepoint in tp_cache:
        cols  = tp_cache[timepoint]["cols"]
        names = tp_cache[timepoint]["names"]
        if len(cols) == 0:
            print(f"No columns contain timepoint {timepoint}")
            return None
        data_df_tp = data_df.loc[:, cols].copy()
        data_df_tp.columns = names
    else:
        # Original behavior (substring match + rename via split)
        data_df_tp = data_df.filter(like=f"_{timepoint}_", axis=1)
        if len(data_df_tp) == 0:
            print(f"No columns contain timepoint {timepoint}")
            return None
        new_columns = [x.split("_")[2] for x in data_df_tp.columns]
        data_df_tp = data_df_tp.copy()
        data_df_tp.columns = new_columns

    # add PATNO back to df as first column
    data_df_tp.insert(0, "PATNO", patno)
    # if necessary, add cluster back
    if has_cluster:
        data_df_tp.insert(1, "Cluster", cluster)

    return data_df_tp


# -----------------------------
# Stats helpers
# -----------------------------
def mean_std_missing_analysis(data_df, timepoints, n_patno_cluster, data_type="clinical", post_hoc=["all"]):
    """
    Returns
      tp_dict: {(column, TP): (mean, std, missing_fraction)}
    """
    base_df = data_df.copy()
    if "Cluster" in base_df.columns:
        base_df = base_df.drop(columns=["Cluster"])

    # cache timepoint columns once (used only when we call filter_timepoint)
    tp_cache = build_timepoint_cache(base_df)

    tp_dict = {}

    for TP in timepoints:
        # ---------- Select dataframe & columns ----------
        if data_type == "datscan":
            df_tp = base_df[base_df["EVENT_ID"] == TP]
            columns_analysis = [
                "MEAN_CAUDATE", "MEAN_PUTAMEN", "MEAN_STRIATUM",
                "CAUD_PUTA_RATIO", "STRIATUM_L", "STRIATUM_R", "ASYMMETRY_INDEX",
            ]
            columns_analysis = [c for c in columns_analysis if c in df_tp.columns]

        elif data_type == "socio_demo_saa":
            df_tp = base_df
            columns_analysis = [
                "AGE_BL", "SEX", "EDUCYRS", "SAA-classification",
                "FAM_HIST-ANYFAMPD", "COMPUTE-PD_DURATION_BL",
                "CONSENSUS_LRRK2", "CONSENSUS_GBA", "CONSENSUS_SNCA",
            ]
            columns_analysis += [c for c in df_tp.columns if c.startswith("PRS_")]
            columns_analysis = [c for c in columns_analysis if c in df_tp.columns]

        elif data_type == "speech":
            df_tp = base_df
            columns_analysis = list(df_tp.columns)

        elif data_type == "speech_socio_demo":
            df_tp = base_df
            columns_analysis = [c for c in ["AGE_BL", "SEX", "tempo_de_doença_anos"] if c in df_tp.columns]

        else:
            df_tp = filter_timepoint(base_df, TP, tp_cache=tp_cache)
            if df_tp is None or df_tp.empty:
                continue
            columns_analysis = [c for c in df_tp.columns if c not in ["PATNO", "DATASET"] and "dataset" not in c]
            if "milestones" in post_hoc:
                columns_analysis = [c for c in columns_analysis if "Start" not in c]
            if "bin" in post_hoc:
                columns_analysis = [c for c in columns_analysis if "-bin" in c]

        if df_tp is None or len(columns_analysis) == 0:
            continue

        sub = df_tp[columns_analysis]

        # vectorized stats
        means = sub.mean(skipna=True)
        stds  = sub.std(skipna=True)
        if n_patno_cluster > 0:
            missing = 1.0 - (sub.notna().sum() / float(n_patno_cluster))
        else:
            missing = pd.Series(1.0, index=sub.columns, dtype=float)

        for col in columns_analysis:
            tp_dict[(col, TP)] = (
                float(means[col]) if pd.notna(means[col]) else np.nan,
                float(stds[col])  if pd.notna(stds[col])  else np.nan,
                float(missing[col]) if pd.notna(missing[col]) else 1.0,
            )

    return tp_dict


def integrated_analysis(data_df, timepoints, data_type="clinical", post_hoc=["all"], loaded_df=None, covariates=None):
    """
    Returns
      analysis_dict: {(column, TP, 'All' or '<i><j>'): (p_anova, p_kruskal, p_ancova, eta_sq)}
    Optimizations:
      - Per-timepoint: precompute NumPy arrays (Cluster, covariates).
      - Per-variable: boolean mask once; ANOVA/Kruskal on arrays (no df slicing).
      - Only build small DataFrames for ANCOVA (Pingouin).
    """
    covar_base = list(covariates) if covariates else ["AGE_BL", "SEX"]
    # Load covariates once
    if data_type == "speech":
        if loaded_df is None:
            raise ValueError(
                "Cross-sectional data (socio_demo_saa) must be pre-loaded and passed to "
                "analyze_clusters() via the socio_demo_saa argument."
            )
        correction_df = loaded_df.copy()
        correction_df["PATNO"] = correction_df["PATNO"].astype(str)
        correction_df = correction_df[["PATNO"] + [c for c in covar_base if c in correction_df.columns]]
        covar_all = covar_base
    else:
        if loaded_df is None:
            raise ValueError(
                "Cross-sectional data (socio_demo_saa) must be pre-loaded and passed to "
                "analyze_clusters() via the socio_demo_saa argument."
            )
        correction_df = loaded_df.copy()
        correction_df = correction_df[["PATNO"] + [c for c in covar_base if c in correction_df.columns]]
        covar_all = covar_base

    analysis_dict = {}
    clusters = np.sort(data_df["Cluster"].unique())
    run_cc = ("no_cc" not in post_hoc) and (len(clusters) > 2)

    # cache for clinical path (others don't use filter_timepoint)
    tp_cache = None
    if data_type not in ("socio_demo_saa", "datscan", "neuro"):
        tp_cache = build_timepoint_cache(data_df)

    anova_fn = stats.f_oneway
    kruskal_fn = stats.kruskal

    for TP in timepoints:
        # -------- assemble df_tp + candidate columns ----------
        if data_type == "socio_demo_saa":
            df_tp = data_df.copy()
            columns_analysis = [
                "AGE_BL", "SEX", "EDUCYRS", "SAA-classification",
                "FAM_HIST-ANYFAMPD", "COMPUTE-PD_DURATION_BL",
                "CONSENSUS_LRRK2", "CONSENSUS_GBA", "CONSENSUS_SNCA",
            ]
            columns_analysis += [c for c in df_tp.columns if c.startswith("PRS_")]
            columns_analysis += [c for c in df_tp.columns if c.startswith("CONSENSUS_")]
            columns_analysis = [c for c in columns_analysis if c in df_tp.columns]

        elif data_type == "datscan":
            df_tp = data_df[data_df["EVENT_ID"] == TP].copy()
            columns_analysis = [
                "MEAN_CAUDATE", "MEAN_PUTAMEN", "MEAN_STRIATUM",
                "CAUD_PUTA_RATIO", "STRIATUM_L", "STRIATUM_R", "ASYMMETRY_INDEX",
            ]
            columns_analysis = [c for c in columns_analysis if c in df_tp.columns]

        elif data_type == "neuro":
            df_tp = data_df.copy()
            columns_analysis = [c for c in df_tp.columns if c not in ["PATNO", "Cluster"]]

        else:
            df_tp = filter_timepoint(data_df, TP, tp_cache=tp_cache)
            if df_tp is None or df_tp.empty:
                continue
            columns_analysis = [c for c in df_tp.columns if c not in ["PATNO", "Cluster", "dataset"]]
            if "milestones" in post_hoc:
                columns_analysis = [c for c in columns_analysis if "Start" not in c]
            elif "bin" in post_hoc:
                columns_analysis = [c for c in columns_analysis if "-bin" in c]

        if df_tp is None or len(columns_analysis) == 0:
            continue

        # Merge covariates (inner join — same as previous behavior)
        if data_type != "socio_demo_saa":
            df_tp = pd.merge(df_tp, correction_df, on="PATNO")

        # -------- Pre-extract arrays & masks once per timepoint ----------
        has_age  = "AGE_BL" in df_tp.columns
        has_sex  = "SEX" in df_tp.columns
        has_tmpo = "tempo_de_doença_anos" in df_tp.columns  # speech only

        cluster_arr = df_tp["Cluster"].to_numpy()
        cl_eq = {cl: (cluster_arr == cl) for cl in clusters}

        # Covariate arrays + notna masks
        if has_age:
            age_arr = df_tp["AGE_BL"].to_numpy()
            age_ok  = pd.notna(age_arr)   # <-- fixed: no .to_numpy()
        else:
            age_arr = None
            age_ok  = None

        if has_sex:
            sex_arr = df_tp["SEX"].to_numpy()
            sex_ok  = pd.notna(sex_arr)   # <-- fixed
        else:
            sex_arr = None
            sex_ok  = None

        if has_tmpo:
            tda_arr = df_tp["tempo_de_doença_anos"].to_numpy()
            tda_ok  = pd.notna(tda_arr)   # <-- fixed
        else:
            tda_arr = None
            tda_ok  = None

        # -------- Per-variable fast path ----------
        for column in columns_analysis:
            # Determine covariates to include for this variable
            if column in covar_base:
                covars_used = []
            else:
                covars_used = [cv for cv in covar_base if (cv in df_tp.columns)]
            if data_type == "speech" and "tempo_de_doença_anos" in df_tp.columns and "tempo_de_doença_anos" not in covars_used:
                covars_used.append("tempo_de_doença_anos")

            # Build validity mask once
            col_vals = df_tp[column].to_numpy()
            col_ok   = pd.notna(col_vals)  # <-- fixed

            valid_mask = col_ok
            if "AGE_BL" in covars_used and age_ok is not None:
                valid_mask = valid_mask & age_ok
            if "SEX" in covars_used and sex_ok is not None:
                valid_mask = valid_mask & sex_ok
            if "tempo_de_doença_anos" in covars_used and tda_ok is not None:
                valid_mask = valid_mask & tda_ok

            if not np.any(valid_mask):
                continue

            # Per-cluster values as arrays (numpy only)
            cluster_values = {cl: col_vals[valid_mask & cl_eq[cl]] for cl in clusters}

            # ------ ANOVA / Kruskal ------
            groups_for_tests = [v for v in cluster_values.values() if v.size > 1]
            if len(groups_for_tests) >= 2:
                try:
                    p_value_anova = anova_fn(*groups_for_tests).pvalue
                except Exception:
                    p_value_anova = 999
                try:
                    p_value_kruskal = kruskal_fn(*groups_for_tests).pvalue
                except Exception:
                    p_value_kruskal = 999
            else:
                p_value_anova = 999
                p_value_kruskal = 999

            # ------ ANCOVA for "All" ------
            if "no_ancova" not in post_hoc:
                if column not in covar_base:
                    try:
                        df_small = {
                            "dv": col_vals[valid_mask],
                            "Cluster": cluster_arr[valid_mask],
                        }
                        if "AGE_BL" in covars_used:
                            df_small["AGE_BL"] = age_arr[valid_mask]
                        if "SEX" in covars_used:
                            df_small["SEX"] = sex_arr[valid_mask]
                        if "tempo_de_doença_anos" in covars_used:
                            df_small["tempo_de_doença_anos"] = tda_arr[valid_mask]

                        anc_df = pd.DataFrame(df_small)
                        ancova_out = pg.ancova(
                            anc_df,
                            dv="dv",
                            covar=[c for c in covars_used if c in anc_df.columns],
                            between="Cluster",
                        )
                        p_value_ancova = float(ancova_out["p-unc"].iloc[0])
                        eta_sq         = float(ancova_out["np2"].iloc[0])
                    except Exception:
                        p_value_ancova = 999
                        eta_sq = np.nan
                else:
                    p_value_ancova = p_value_anova
                    eta_sq = np.nan
            else:
                p_value_ancova = np.nan
                eta_sq = np.nan

            analysis_dict[(column, TP, "All")] = (p_value_anova, p_value_kruskal, p_value_ancova, eta_sq)

            # ------ Pairwise cluster–cluster comparisons ------
            if run_cc:
                for i in range(len(clusters)):
                    for j in range(i + 1, len(clusters)):
                        ci, cj = clusters[i], clusters[j]
                        vi = cluster_values[ci]
                        vj = cluster_values[cj]

                        if vi.size > 1 and vj.size > 1:
                            try:
                                p_anova = anova_fn(vi, vj).pvalue
                            except Exception:
                                p_anova = 999
                            try:
                                p_kruskal = kruskal_fn(vi, vj).pvalue
                            except Exception:
                                p_kruskal = 999
                        else:
                            p_anova = 999
                            p_kruskal = 999

                        if "no_ancova" not in post_hoc and column not in covar_base:
                            try:
                                pair_mask = valid_mask & (cl_eq[ci] | cl_eq[cj])
                                df_pair = {
                                    "dv": col_vals[pair_mask],
                                    "Cluster": cluster_arr[pair_mask],
                                }
                                if "AGE_BL" in covars_used:
                                    df_pair["AGE_BL"] = age_arr[pair_mask]
                                if "SEX" in covars_used:
                                    df_pair["SEX"] = sex_arr[pair_mask]
                                if "tempo_de_doença_anos" in covars_used:
                                    df_pair["tempo_de_doença_anos"] = tda_arr[pair_mask]

                                anc_pair = pd.DataFrame(df_pair)
                                anc = pg.ancova(
                                    anc_pair,
                                    dv="dv",
                                    covar=[c for c in covars_used if c in anc_pair.columns],
                                    between="Cluster",
                                )
                                p_anc = float(anc["p-unc"].iloc[0])
                                eta2  = float(anc["np2"].iloc[0])
                            except Exception:
                                p_anc = 999
                                eta2  = np.nan
                        else:
                            p_anc = p_anova if column in covar_base else np.nan
                            eta2  = np.nan

                        analysis_dict[(column, TP, f"{ci}{cj}")] = (p_anova, p_kruskal, p_anc, eta2)

    return analysis_dict


# -----------------------------
# Output assembly
# -----------------------------
def process_significance_dict(cluster_stats, significance_dict):
    """
    Build the wide summary table without per-row .loc writes.

    Inputs:
      cluster_stats: {cluster_id: { (Var, Timepoint): (mean, std, missing) }}
      significance_dict: {(Var, Timepoint, comp): (ANOVA, KRUSKAL, ANCOVA, ETA2)}
    Output:
      sign_df: columns ["Var","Timepoint", C{c}_mean, C{c}_std, C{c}_missing, ANOVA_x, KRUSKAL_x, ANCOVA_x, ETA2_x, ...]
    """
    # ---------- Cluster means/std/missing → wide ----------
    cluster_frames = []
    for cl, inner in cluster_stats.items():
        if not inner:  # skip empty clusters defensively
            continue
        df = pd.DataFrame.from_dict(inner, orient="index", columns=["mean", "std", "missing"])
        # index is a tuple (Var, Timepoint)
        df.index = pd.MultiIndex.from_tuples(df.index, names=["Var", "Timepoint"])
        df = df.rename(columns={
            "mean":    f"C{cl}_mean",
            "std":     f"C{cl}_std",
            "missing": f"C{cl}_missing",
        })
        cluster_frames.append(df)

    if cluster_frames:
        cluster_wide = pd.concat(cluster_frames, axis=1)
    else:
        cluster_wide = pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=["Var", "Timepoint"]))

    # ---------- Significance metrics → wide ----------
    if significance_dict:
        sig_df = pd.DataFrame.from_dict(
            significance_dict,
            orient="index",
            columns=["ANOVA", "KRUSKAL", "ANCOVA", "ETA2"],
        )
        sig_df.index = pd.MultiIndex.from_tuples(sig_df.index, names=["Var", "Timepoint", "Comp"])

        metric_wides = []
        for metric in ["ANOVA", "KRUSKAL", "ANCOVA", "ETA2"]:
            # index: (Var, Timepoint), columns: Comp (e.g., "All", "01", "12", ...)
            wide = sig_df[metric].unstack("Comp")
            # Prefix columns to match previous output naming (e.g., "ANOVA_All")
            wide = wide.add_prefix(f"{metric}_")
            metric_wides.append(wide)

        sig_wide = pd.concat(metric_wides, axis=1)
    else:
        sig_wide = pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=["Var", "Timepoint"]))

    # ---------- Join and finalize ----------
    out = cluster_wide.join(sig_wide, how="outer").reset_index()

    # Drop ANCOVA_All when all values are NaN (e.g. covariates absent from data)
    if "ANCOVA_All" in out.columns and out["ANCOVA_All"].isna().all():
        out = out.drop(columns=["ANCOVA_All"])

    return out



# -----------------------------
# Top-level analysis driver
# -----------------------------
def analyze_clusters(patno_list, cluster_list, speech=False, post_hoc="all",
                     all_clin=None, socio_demo_saa=None, covariates=None):

    if all_clin is None:
        raise ValueError(
            "Longitudinal data (all_clin) must be pre-loaded and passed to "
            "analyze_clusters() via the all_clin argument."
        )
    if socio_demo_saa is None:
        raise ValueError(
            "Cross-sectional data (socio_demo_saa) must be pre-loaded and passed to "
            "analyze_clusters() via the socio_demo_saa argument."
        )

    if speech:
        time_points = ["BL", "V01", "diff"]
    else:
        if "blsc" in post_hoc:
            time_points = ["BLSC"]
        elif "milestones" in post_hoc:
            time_points = ["ANY3", "ANY5", "ANY"]
        elif "diff" in post_hoc:
            time_points = ["BLSC", "diffY03", "diffY05", "Y03", "Y05", "ANY3", "ANY5", "ANY"]
        elif "diff3" in post_hoc:
            time_points = ["BLSC", "diffY03", "Y03", "ANY3"]
        elif "diff5" in post_hoc:
            time_points = ["BLSC", "diffY05", "Y5", "ANY3", "ANY5"]
        else:
            time_points = ["ANY", "BLSC", "Y01", "Y02", "Y03", "Y04", "Y05", "diffY03", "diffY05"]

        socio_demo_saa["PATNO"] = socio_demo_saa["PATNO"].astype(str)

    # Ensure PATNO string dtype
    all_clin["PATNO"] = all_clin["PATNO"].astype(str)
    patno_list = [str(x) for x in patno_list]

    if speech:
        socio_demo_saa = all_clin[["PATNO", "SEX", "AGE_BL", "tempo_de_doença_anos"]].copy()
        keep_columns = [col for col in all_clin.columns
                        if "PATNO" in col or "UPDRS-" in col or "COMPUTE_" in col or "dosage_" in col]
    else:
        keep_columns = [col for col in all_clin.columns
                        if "PATNO" in col or "_CONCEPT-" in col or "-Score" in col
                        or "UPDRS-I-" in col or "_NHY" in col or "_MOCA-Score" in col]
    all_clin = all_clin[keep_columns]

    # Cluster mapping
    cluster_mapping = pd.DataFrame({"PATNO": patno_list, "Cluster": cluster_list})
    cluster_mapped_clinical = pd.merge(cluster_mapping, all_clin, on="PATNO")
    cluster_mapped_socio_demo_saa = pd.merge(cluster_mapping, socio_demo_saa, on="PATNO")

    # ---- Use sorted unique cluster labels (robust to gaps like {0,2}) ----
    clusters_sorted = sorted(set(cluster_list))

    # Prepare containers
    cluster_stats = {cl: {} for cl in clusters_sorted}
    n_per_cluster = {}  # {cluster_id: n_patients}

    # Per-cluster stats
    for cl in clusters_sorted:
        # Filter rows for this cluster (use post-merge data to respect availability)
        cluster_clin_data = cluster_mapped_clinical[cluster_mapped_clinical["Cluster"] == cl]
        cluster_socio_demo = cluster_mapped_socio_demo_saa[cluster_mapped_socio_demo_saa["Cluster"] == cl]

        n_patno_cluster = int(len(cluster_clin_data))
        n_per_cluster[cl] = n_patno_cluster

        # Longitudinal & cross-sectional analysis
        cluster_stats[cl].update(
            mean_std_missing_analysis(cluster_clin_data, time_points, n_patno_cluster, post_hoc=post_hoc)
        )
        if speech:
            cluster_stats[cl].update(
                mean_std_missing_analysis(cluster_socio_demo, ["BL"], n_patno_cluster,
                                          data_type="speech_socio_demo", post_hoc=post_hoc)
            )
        else:
            cluster_stats[cl].update(
                mean_std_missing_analysis(cluster_socio_demo, ["BLSC"], n_patno_cluster,
                                          data_type="socio_demo_saa", post_hoc=post_hoc)
            )

    # Integrated significance tests
    if speech:
        significance_dict = integrated_analysis(cluster_mapped_clinical, time_points,
                                                data_type="speech", post_hoc=post_hoc,
                                                covariates=covariates)
    else:
        significance_dict = integrated_analysis(cluster_mapped_clinical, time_points,
                                                post_hoc=post_hoc, loaded_df=socio_demo_saa,
                                                covariates=covariates)
        significance_dict.update(
            integrated_analysis(cluster_mapped_socio_demo_saa, ["BLSC"],
                                data_type="socio_demo_saa", post_hoc=post_hoc, loaded_df=socio_demo_saa,
                                covariates=covariates)
        )

    sign_df = process_significance_dict(cluster_stats, significance_dict)

    # ---- Robust renaming: annotate C{cl}_mean with actual per-cluster counts ----
    # Works even if labels are not consecutive (e.g., C0_*, C2_* only).
    for cl, n in n_per_cluster.items():
        col = f"C{cl}_mean"
        if col in sign_df.columns:
            sign_df = sign_df.rename(columns={col: f"{col}(n={n})"})

    return sign_df

