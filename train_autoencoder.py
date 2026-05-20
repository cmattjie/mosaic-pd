#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Train an autoencoder per modality on the discovery cohort.

Produces a checkpoint in models/autoencoder/all_instances/ and saves the
validation-cohort latent embeddings to models/latent_space/.  The checkpoint
is subsequently loaded by subtyping.py when --reduction autoencoder is used.
"""

import argparse
import random

import numpy as np

from utils.data import get_data, preprocess_data, correction
from utils.filtering import filtering_modality_ae as filtering

from utils.autoencoder import (
    Train_Autoencoder,
    canon_recon,
    reindex_to_patno_order,
    save_latent,
)

from utils.path_tags import (
    _discval_tag,
    build_filter_extras,
    _pd_types_tag,
)


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(
        description="Train an autoencoder per modality on the discovery cohort"
    )

    # core
    p.add_argument(
        "--reduction", type=str, default="autoencoder",
        choices=["autoencoder"], help="Model type (autoencoder only)"
    )
    p.add_argument(
        "--datasets", type=str, nargs="*", required=True,
        help="Dataset name(s) to train on (must be registered in data_config.yaml)"
    )
    p.add_argument("--n_dimensions", type=int, default=3, help="Latent dimensionality")
    p.add_argument("--epochs", type=int, default=200, help="Training epochs")
    p.add_argument("--set_seed", type=int, default=43, help="Random seed")
    p.add_argument(
        "--preprocess", type=str, default="none",
        help=(
            "Feature scaling applied before training: "
            "none, standardize, normalize, robust, quantile_uniform, "
            "l1_mad, l1_maf"
        )
    )
    p.add_argument(
        "--PD_type", type=str, nargs="*", default=["PD"],
        help=(
            "Patient phenotype filter (space-separated). "
            "Must match CONSENSUS_<type> columns in the cross-sectional CSV. "
            "Common values: PD, HC, sporadic, LRRK2, GBA"
        )
    )
    p.add_argument(
        "--correction", type=str, default="none",
        help="Pre-pipeline feature correction before training: none, age, sex, or both"
    )
    p.add_argument(
        "--models_root", type=str, default=None,
        help="Override the root directory where model checkpoints are saved"
    )

    # AE architecture (must match subtyping.py to resolve the same checkpoint)
    p.add_argument("--ae_divisor", type=float, default=3.0,
                   help="Network width scaling factor")
    p.add_argument("--ae_round", type=str, default="down", choices=["up", "down"],
                   help="Hidden-layer size rounding direction")
    p.add_argument("--ae_dropout", type=float, default=0.0,
                   help="Dropout rate")
    p.add_argument("--ae_device", type=int, default=0,
                   help="CUDA device index (0-based)")
    p.add_argument("--ae_recon_kind", type=str, default="binomial",
                   choices=["binomial", "betabinomial", "ordinal", "mae", "mse"],
                   help="Reconstruction loss")
    p.add_argument("--ae_force_retrain", action="store_true", default=False,
                   help="Re-train even if a checkpoint already exists")
    p.add_argument("--ae_batch_size", type=int, default=96,
                   help="Training batch size")

    # Patient filtering
    p.add_argument(
        "--filter_var", type=str, nargs="*", default=[None],
        help=(
            "Keep only patients with valid measurements for these longitudinal "
            "variable(s) at the timepoints given by --filter_year"
        )
    )
    p.add_argument(
        "--filter_year", type=str, nargs="*", default=[None],
        help="Timepoints for --filter_var: BLSC, Y01-Y05, diffY01-diffY05"
    )
    p.add_argument(
        "--filter_PD_duration", type=int, default=None,
        help="Keep only patients with PD duration ≤ N years at baseline"
    )
    p.add_argument("--scaler_path", type=str, default=None,
                   help="Explicit scaler path override (optional)")

    # TensorBoard
    p.add_argument("--tb_log_dir", type=str, default="tensorboard",
                   help="TensorBoard log directory")
    p.add_argument("--tb_run_name", type=str, default=None,
                   help="TensorBoard run name (auto-generated if not set)")
    p.add_argument("--tb_hist_every", type=int, default=1,
                   help="Log weight histograms every N epochs")
    p.add_argument("--tb_disable", action="store_true", default=False,
                   help="Disable TensorBoard logging")

    # Discovery/validation selectors
    p.add_argument(
        "--discovery", type=str, default=None,
        help=(
            "Training cohort selector: a dataset label (e.g. 'ppmi') or "
            "'path:/path/to/ids.txt' for an explicit patient-ID file"
        )
    )
    p.add_argument(
        "--validation", type=str, default=None,
        help=(
            "Validation cohort selector: a dataset label (e.g. 'pdbp') or "
            "'path:/path/to/ids.txt' for an explicit patient-ID file"
        )
    )

    # Data paths
    p.add_argument(
        "--data_config", type=str, default="data_config.yaml",
        help="YAML file mapping dataset names to file paths"
    )
    p.add_argument(
        "--cross_sectional_data", type=str, default=None,
        help="Path to cross-sectional CSV (required for --correction or PD-type filtering)"
    )
    p.add_argument(
        "--longitudinal_data", type=str, default=None,
        help="Path to longitudinal clinical CSV (required when using --filter_var)"
    )
    return p.parse_args()


# =============================================================================
# Main
# =============================================================================

def main():
    """Entry point: parse args, filter patients, train AE per modality."""
    args = parse_args()
    np.random.seed(args.set_seed)
    random.seed(args.set_seed)

    args.datasets = [d.lower() for d in args.datasets]
    if args.correction is not None:
        args.correction = args.correction.lower()
    args.reduction = args.reduction.lower()
    args.ae_recon_kind = canon_recon(getattr(args, "ae_recon_kind", "binomial"))
    # Normalise 3.0 → 3 so checkpoint filenames match those from subtyping.py
    args.ae_divisor = int(round(float(args.ae_divisor)))

    print("Modalities:", args.datasets)
    print(f"[model={args.reduction}] d={args.n_dimensions} epochs={args.epochs}")

    PATNO_train, PATNO_val = filtering(args)
    PATNO_train = np.array(sorted(map(str, PATNO_train)))
    PATNO_val   = np.array(sorted(map(str, PATNO_val)))
    PATNO_union = np.array(sorted(set(PATNO_train) | set(PATNO_val)))

    print(f"Number of patients in training set: {len(PATNO_train)}")
    print(f"Number of patients in validation set: {len(PATNO_val)}")
    print(f"Total unique patients (union): {len(PATNO_union)}")

    for mod in args.datasets:
        print(f"\nProcessing modality: {mod}")
        data, ids, _ = get_data(dataset=mod, args=args)
        ids = ids.astype(str)

        mask = np.isin(ids, PATNO_union)
        data = data[mask]
        ids  = ids[mask]
        data = reindex_to_patno_order(data, ids, PATNO_union)
        ids  = PATNO_union

        if args.correction in ["age", "sex", "both"]:
            print(f"Correcting data for {args.correction}...")
            data = correction(data, ids, args)

        if args.reduction == "autoencoder" and args.preprocess != "none":
            print("Preprocessing data...")
            data = preprocess_data(data, method=args.preprocess, args=args, modality=mod)

        assert len(data) == len(PATNO_union), "Data and PATNO length mismatch after alignment"

        _, Z_val = Train_Autoencoder(
            data=data,
            args=args,
            labels=ids,
            modality=mod,
            all_instances=True,
            train_labels=PATNO_train,
            val_labels=PATNO_val,
            save_validation_only=True,
        )

        pd_tag    = _pd_types_tag(getattr(args, "PD_type", ["PD"]))
        recon_tag = f"_recon-{canon_recon(getattr(args, 'ae_recon_kind', 'binomial'))}"
        split_tag = _discval_tag(args)
        filt      = build_filter_extras(args)

        base = (
            f"{mod}"
            f"_{args.n_dimensions}"
            f"_{args.preprocess}"
            f"_{args.correction}"
            f"_{args.set_seed}"
            f"_{args.ae_divisor}"
            f"_{args.ae_round}"
            f"_{args.ae_dropout}"
            f"_{pd_tag}"
            f"{recon_tag}"
            f"{filt}"
            f"{split_tag}"
        )
        save_latent(base, Z_val, PATNO_val)

    print("#" * 40 + f" Finished training {args.reduction.upper()} " + "#" * 40)


if __name__ == "__main__":
    main()
