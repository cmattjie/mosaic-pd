#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# MOSAIC-PD — End-to-end example
#
# Demonstrates the full discovery → validation subtyping workflow.
# Edit the variables in the "Configuration" section to match your data paths.
#
# Usage:
#   chmod +x examples/example_run.sh
#   ./examples/example_run.sh
#
# Run from the clean_code/ directory.
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# ─────────────────────────────────────────────────────────────────────────────
# Configuration — edit these paths to match your data
# ─────────────────────────────────────────────────────────────────────────────

DATA_CONFIG="data_config.yaml"                 # YAML mapping dataset names to file paths
LONG_DATA="data/longitudinal.csv"              # Longitudinal clinical CSV
CS_DATA="data/cross_sectional.csv"             # Cross-sectional demographics CSV

# Modality to use (must be registered in data_config.yaml)
DATASET="ppmi_neuro"

# Discovery and validation cohort selectors.
# Use dataset labels (ppmi, pdbp, steady) or
# 'path:/path/to/ids.txt' for an explicit patient-ID file.
DISCOVERY="ppmi"
VALIDATION="pdbp"

# ─────────────────────────────────────────────────────────────────────────────
# Example A: PCA + GMM (no autoencoder, quickest to run)
# ─────────────────────────────────────────────────────────────────────────────

echo "=== Example A: PCA + GMM subtyping ==="

python subtyping.py \
  --datasets "$DATASET" \
  --reduction pca \
  --cluster gmm \
  --n_dimensions 3 \
  --correction none \
  --PD_type PD \
  --data_config "$DATA_CONFIG" \
  --longitudinal_data "$LONG_DATA" \
  --cross_sectional_data "$CS_DATA" \
  --discovery "$DISCOVERY" \
  --validation "$VALIDATION" \
  --replicate \
  --set_seed 43

echo "Results written to: results_${DATASET}_pca_43/"

# ─────────────────────────────────────────────────────────────────────────────
# Example B: UMAP + GMM
# ─────────────────────────────────────────────────────────────────────────────

echo ""
echo "=== Example B: UMAP + GMM subtyping ==="

python subtyping.py \
  --datasets "$DATASET" \
  --reduction umap \
  --cluster gmm \
  --n_dimensions 3 \
  --umap_neighbors 15 \
  --umap_mindist 0.1 \
  --correction none \
  --PD_type PD \
  --data_config "$DATA_CONFIG" \
  --longitudinal_data "$LONG_DATA" \
  --cross_sectional_data "$CS_DATA" \
  --discovery "$DISCOVERY" \
  --validation "$VALIDATION" \
  --replicate \
  --set_seed 43

echo "Results written to: results_${DATASET}_umap_43/"

# ─────────────────────────────────────────────────────────────────────────────
# Example C: Autoencoder + GMM (requires Step 1 first)
# ─────────────────────────────────────────────────────────────────────────────

echo ""
echo "=== Example C: Autoencoder training + GMM subtyping ==="

# Step 1 — Train autoencoder on the discovery cohort
echo "--- Step 1: Training autoencoder ---"
python train_autoencoder.py \
  --datasets "$DATASET" \
  --reduction autoencoder \
  --n_dimensions 3 \
  --epochs 500 \
  --ae_divisor 3 \
  --ae_recon_kind binomial \
  --ae_dropout 0.0 \
  --correction none \
  --preprocess none \
  --PD_type PD \
  --data_config "$DATA_CONFIG" \
  --cross_sectional_data "$CS_DATA" \
  --discovery "$DISCOVERY" \
  --validation "$VALIDATION" \
  --set_seed 43

echo "Model saved to: models/autoencoder/all_instances/"

# Step 2 — Run subtyping using the trained model
echo "--- Step 2: Subtyping with autoencoder ---"
python subtyping.py \
  --datasets "$DATASET" \
  --reduction autoencoder \
  --cluster gmm \
  --n_dimensions 3 \
  --ae_divisor 3 \
  --ae_recon_kind binomial \
  --ae_dropout 0.0 \
  --correction none \
  --preprocess none \
  --PD_type PD \
  --data_config "$DATA_CONFIG" \
  --longitudinal_data "$LONG_DATA" \
  --cross_sectional_data "$CS_DATA" \
  --discovery "$DISCOVERY" \
  --validation "$VALIDATION" \
  --replicate \
  --set_seed 43

echo "Results written to: results_${DATASET}_autoencoder_43/"

# ─────────────────────────────────────────────────────────────────────────────
# Example D: Multi-modal fusion (neuroimaging + transcriptomics)
# ─────────────────────────────────────────────────────────────────────────────

echo ""
echo "=== Example D: Multi-modal PCA + GMM ==="

python subtyping.py \
  --datasets ppmi_neuro ppmi_trans1 \
  --reduction pca \
  --cluster gmm \
  --n_dimensions 3 \
  --correction none \
  --PD_type PD \
  --data_config "$DATA_CONFIG" \
  --longitudinal_data "$LONG_DATA" \
  --cross_sectional_data "$CS_DATA" \
  --discovery "$DISCOVERY" \
  --validation "$VALIDATION" \
  --replicate \
  --set_seed 43

echo ""
echo "All examples completed."
