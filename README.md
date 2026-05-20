# MOSAIC-PD — Multi-modal disease Subtyping framework

MOSAIC-PD is an unsupervised machine-learning framework for identifying and characterising disease subtypes from multi-modal biological data (neuroimaging, genomics, transcriptomics, speech, and clinical measures). The pipeline discovers subtypes on a **discovery cohort** and automatically replicates the result to a **validation cohort**.

---

## Table of contents

1. [Installation](#installation)
2. [Data format](#data-format)
3. [Configuration (`data_config.yaml`)](#configuration)
4. [Step-by-step usage](#usage)
5. [Discovery → Validation workflow](#discovery--validation-workflow)
6. [CLI reference](#cli-reference)
7. [Output structure](#output-structure)
8. [Extending the pipeline](#extending-the-pipeline)
9. [Citation](#citation)

---

## Installation

```bash
pip install -r requirements.txt
```

**Python ≥ 3.9** is recommended.  GPU support (for the autoencoder) requires a CUDA-compatible PyTorch installation — see [pytorch.org](https://pytorch.org/get-started/locally/) for instructions.

---

## Data format

The pipeline expects three types of input files:

### 1. Modality data files (one per biological modality)

A CSV or TSV file where:
- Each **row** is one patient
- The first (or a named) column is the **patient ID** (`PATNO`)
- All remaining columns are numeric features (brain region volumes, gene expression values, etc.)

```
PATNO,region_1,region_2,...,region_N
3001,1.23,4.56,...
3002,2.34,5.67,...
```

For genomics / transcriptomics files that ship as **features × patients** (genes as rows, patients as columns), set `transpose: true` in `data_config.yaml` — the loader will transpose them automatically.

### 2. Longitudinal clinical CSV (`--longitudinal_data`)

A wide-format CSV with one row per patient and columns following the naming convention:

```
PATNO_<Timepoint>_<VariableName>
```

Example column names: `PATNO_BLSC_UPDRS-III-Score`, `PATNO_Y01_MOCA-Score`, `PATNO_diffY03_NP3PSTBL`

Required columns: `PATNO`, `dataset`.

### 3. Cross-sectional / demographics CSV (`--cross_sectional_data`)

One row per patient. Required columns:

| Column | Description |
|--------|-------------|
| `PATNO` | Patient identifier |
| `dataset` | Cohort label: `PPMI`, `PDBP`, or `Steady` |
| `PART_STAT-ENROLL_STATUS` | Enrolment status |
| `PART_STAT-COHORT` | Cohort code (1=PD, 2=HC) |
| `AGE_BL` | Age at baseline |
| `SEX` | Sex (0/1) |
| `CONSENSUS_PD`, `CONSENSUS_LRRK2`, `CONSENSUS_GBA`, ... | PD subtype flags |
| `COMPUTE-PD_DURATION_BL` | PD duration at baseline (years) |

---

## Configuration

Copy `data_config.yaml` to your working directory and edit the `path:` fields to point to your data files.

```yaml
datasets:
  ppmi_neuro:
    path: data/ppmi_neuroimaging.csv   # <-- change this
    id_column: PATNO
    sep: ","
    transpose: false

  pdbp_geno:
    path: data/genomics_merged.txt     # <-- change this
    sep: "\t"
    transpose: true
    id_column: null                    # first column after transpose is the patient ID
```

**Supported fields per dataset entry:**

| Field | Default | Description |
|-------|---------|-------------|
| `path` | — (required) | Path to the data file |
| `sep` | `","` | Column separator (`","` or `"\t"`) |
| `id_column` | first column | Name of the patient ID column; `null` = first column after optional transpose |
| `transpose` | `false` | Transpose the matrix before loading (features × patients files) |
| `drop_last_column` | `false` | Drop the last column (e.g. a group label appended by an upstream tool) |

**ANCOVA covariates** — post-clustering cluster-comparison statistics always run ANCOVA. Configure the covariates in `data_config.yaml`:

```yaml
ancova:
  covariates:
    - AGE_BL   # baseline age column in the cross-sectional CSV
    - SEX      # sex column in the cross-sectional CSV
```

If the `ancova:` section is absent, the pipeline falls back to `[AGE_BL, SEX]`.

**GMM sweep grid** — when `--cluster gmm` is used, `subtyping.py` sweeps over covariance types and tolerances. You can override the grid:

```yaml
gmm:
  covariance_types:
    - full
    - tied
    - diag
  tolerances:
    - 1.0e-3
    - 1.0e-4
  n_components:
    - 2
    - 3
    - 4
```

**Dataset aliases** (use in `--datasets`):

| Alias | Canonical name |
|-------|---------------|
| `ppmi_neuro` | `ppmi_neuro` |
| `ppmi_trans1` | `new_ppmi_delseg_rld` |
| `ppmi_trans2` | `new_ppmi_RNAseq_rld` |
| `ppmi_trans3` | `new_ppmi_GSVA_TNA` |
| `pdbp_geno` | `pdbp_terra` |
| `pdbp_trans1` | `new_pdbp_delseg_rld` |
| `pdbp_trans2` | `new_pdbp_RNAseq_rld` |
| `pdbp_trans3` | `new_pdbp_gsva_tna` |
| `both_trans1/2/3` | PPMI+PDBP combined transcriptomics |

---

## Usage

### Option A — PCA or UMAP reduction (no pre-training)

```bash
python subtyping.py \
  --datasets ppmi_neuro \
  --reduction pca \
  --cluster gmm \
  --n_dimensions 3 \
  --preprocess standardize \
  --PD_type PD \
  --data_config data_config.yaml \
  --longitudinal_data data/longitudinal.csv \
  --cross_sectional_data data/cross_sectional.csv \
  --discovery ppmi \
  --validation pdbp \
  --replicate \
  --set_seed 43
```

Replace `--reduction pca` with `--reduction umap` to use UMAP. Optional UMAP knobs: `--umap_neighbors 15 --umap_mindist 0.1 --umap_metric euclidean`.

### Option B — Autoencoder reduction (two steps)

**Step 1 — Train the autoencoder** on the discovery cohort (done once; the checkpoint is reused by `subtyping.py`):

```bash
python train_autoencoder.py \
  --datasets ppmi_neuro \
  --n_dimensions 3 \
  --epochs 500 \
  --ae_divisor 3 \
  --ae_recon_kind binomial \
  --ae_dropout 0.0 \
  --correction none \
  --preprocess none \
  --PD_type PD \
  --data_config data_config.yaml \
  --cross_sectional_data data/cross_sectional.csv \
  --discovery ppmi \
  --validation pdbp \
  --set_seed 43
```

The trained model is saved to `models/autoencoder/all_instances/`.

**Step 2 — Run subtyping** using the trained model. The `--ae_*` arguments must exactly match those used in Step 1 so `subtyping.py` resolves the same checkpoint:

```bash
python subtyping.py \
  --datasets ppmi_neuro \
  --reduction autoencoder \
  --cluster gmm \
  --n_dimensions 3 \
  --ae_divisor 3 \
  --ae_recon_kind binomial \
  --ae_dropout 0.0 \
  --correction none \
  --preprocess none \
  --PD_type PD \
  --data_config data_config.yaml \
  --longitudinal_data data/longitudinal.csv \
  --cross_sectional_data data/cross_sectional.csv \
  --discovery ppmi \
  --validation pdbp \
  --replicate \
  --set_seed 43
```

### Option C — Multi-modal fusion

Pass multiple dataset names to `--datasets`. The pipeline reduces each modality independently and concatenates the latent representations before clustering:

```bash
python subtyping.py \
  --datasets ppmi_neuro ppmi_trans1 \
  --reduction pca \
  --cluster gmm \
  --n_dimensions 3 \
  --data_config data_config.yaml \
  --longitudinal_data data/longitudinal.csv \
  --cross_sectional_data data/cross_sectional.csv \
  --discovery ppmi \
  --validation pdbp \
  --replicate
```

---

## Discovery → Validation workflow

Use `--discovery` and `--validation` to split your cohort.

**Option A — by dataset label** (must match the `dataset` column in the cross-sectional CSV):
```bash
--discovery ppmi --validation pdbp
```

**Option B — by explicit patient-ID files**:
```bash
--discovery path:/path/to/discovery_patnos.txt \
--validation path:/path/to/validation_patnos.txt
```

Each file should be a single-column text file (or CSV with a `PATNO` column) listing patient IDs, one per line.

Add `--replicate` to `subtyping.py` to automatically apply each discovered clustering solution to the validation cohort and save its cluster assignments and clinical statistics.

**Filtering flags** — restrict the patient population before clustering:

| Flag | Description |
|------|-------------|
| `--filter_var VAR1 VAR2` | Keep only patients with data for these longitudinal variables |
| `--filter_year Y01 diffY03` | Timepoints at which `--filter_var` is required |
| `--filter_PD_duration 2` | Keep only patients with PD duration ≤ N years at baseline |
| `--PD_type PD` | Patient phenotype: `PD`, `sporadic`, `LRRK2`, `GBA`, `HC`, etc. |

---

## CLI reference

### `subtyping.py`

| Argument | Default | Description |
|----------|---------|-------------|
| `--datasets` | required | Dataset name(s) (space-separated); see aliases table above |
| `--reduction` | `pca` | Dimensionality reduction: `pca`, `umap`, `autoencoder`, `none` |
| `--cluster` | `gmm` | Clustering algorithm: `gmm`, `kmeans`, `spectral`, `hierarchical`, `dbscan`, `hdbscan`, `laplace` |
| `--n_dimensions` | `3` | Latent dimensionality |
| `--n_clusters` | `3` | Number of clusters (non-GMM only; GMM sweeps the grid from `data_config.yaml`) |
| `--preprocess` | `none` | Feature scaling before reduction: `none`, `standardize`, `normalize`, `robust`, `quantile_uniform` |
| `--correction` | `none` | Pre-pipeline feature regression: `none`, `age`, `sex`, `both`. Post-clustering ANCOVA always runs; configure its covariates in `data_config.yaml`. |
| `--PD_type` | `PD` | Patient phenotype filter (space-separated list) |
| `--discovery` | `None` | Discovery cohort selector (dataset label or `path:/path/to/ids.txt`) |
| `--validation` | `None` | Validation cohort selector |
| `--replicate` | `False` | Replicate clustering to the validation cohort |
| `--no_sweep` | `False` | Disable GMM sweep; train a single model with `--n_clusters` |
| `--post_hoc` | `all` | Post-hoc analysis flags (space-separated): `all`, `diff3`, `no_ancova`, etc. |
| `--data_config` | `data_config.yaml` | Path to dataset YAML config |
| `--longitudinal_data` | required | Path to longitudinal clinical CSV |
| `--cross_sectional_data` | required | Path to cross-sectional demographics CSV |
| `--models_root` | `None` | Override root directory for AE checkpoints (default: `models`) |
| `--set_seed` | `43` | Random seed |
| `--filter_var` | `None` | Longitudinal variable(s) to filter on |
| `--filter_year` | `None` | Timepoint(s) for `--filter_var` |
| `--filter_PD_duration` | `None` | Max PD duration at baseline (years) |
| `--umap_neighbors` | `15` | UMAP: number of neighbours |
| `--umap_mindist` | `0.1` | UMAP: minimum distance |
| `--umap_metric` | `euclidean` | UMAP: distance metric |
| `--ae_divisor` | `3` | AE: network width scaling factor (must match trained model) |
| `--ae_recon_kind` | `binomial` | AE: reconstruction loss (must match trained model): `binomial`, `betabinomial`, `ordinal`, `mae`, `mse` |
| `--ae_dropout` | `0.0` | AE: dropout rate (must match trained model) |
| `--ae_round` | `down` | AE: hidden-layer rounding: `up`, `down` |
| `--ae_device` | `0` | AE: CUDA device index |

### `train_autoencoder.py`

| Argument | Default | Description |
|----------|---------|-------------|
| `--datasets` | required | Dataset name(s) (space-separated) |
| `--reduction` | `autoencoder` | Model type (`autoencoder` only) |
| `--n_dimensions` | `3` | Latent dimensionality |
| `--epochs` | `200` | Training epochs |
| `--ae_divisor` | `3` | Network width scaling factor |
| `--ae_recon_kind` | `binomial` | Reconstruction loss: `binomial`, `betabinomial`, `ordinal`, `mae`, `mse` |
| `--ae_dropout` | `0.0` | Dropout rate |
| `--ae_round` | `down` | Hidden-layer rounding: `up`, `down` |
| `--ae_device` | `0` | CUDA device index |
| `--ae_batch_size` | `96` | Training batch size |
| `--ae_force_retrain` | `False` | Re-train even if a checkpoint already exists |
| `--preprocess` | `none` | Feature scaling before training |
| `--correction` | `none` | Pre-pipeline feature regression: `none`, `age`, `sex`, `both` |
| `--PD_type` | `PD` | Patient phenotype filter |
| `--discovery` | `None` | Training set selector |
| `--validation` | `None` | Validation set selector (used for filtering; embeddings saved for this set) |
| `--data_config` | `data_config.yaml` | Path to dataset YAML config |
| `--cross_sectional_data` | `None` | Required for PD-type filtering or covariate correction |
| `--longitudinal_data` | `None` | Required for variable-based patient filtering |
| `--set_seed` | `43` | Random seed |
| `--filter_var` | `None` | Longitudinal variable(s) to filter on |
| `--filter_year` | `None` | Timepoint(s) for `--filter_var` |
| `--filter_PD_duration` | `None` | Max PD duration at baseline (years) |
| `--models_root` | `None` | Override root directory for saved checkpoints |

---

## Output structure

Results are written to `results_<datasets>_<reduction>_<seed>/`:

```
results_ppmi_neuro_pca_43/
├── cluster_assignment/       # PATNO → Cluster ID per parameter combination
├── cluster_stats/            # Clinical statistics per cluster (ANOVA / ANCOVA)
├── metrics/                  # Silhouette score, Davies-Bouldin index, etc.
├── probabilities/            # Soft cluster responsibilities (GMM only, CSV)
├── plots/                    # 2D/3D scatter plots (when n_dimensions ∈ {2, 3})
│   └── probabilities/        # Visual probability plots
└── replicated/               # Replication cohort outputs (when --replicate)
    ├── cluster_assignment/
    └── cluster_stats/
```

Autoencoder checkpoints are saved to `models/autoencoder/all_instances/`.

Latent-space embeddings produced by `train_autoencoder.py` are saved to `models/latent_space/`.

**Filename convention** — every output file embeds the full parameter set, e.g.:

```
ppmi_neuro_3_none_none_43_3_down_0.0_PD_recon-binomial_fv-UPDRS-II-Score+UPDRS-III-Score_fy-diffY03_fpd-2Y_disc-ppmi_val-pdbp_gmm_full_1e-3_2
```

Fields (in order): dataset · dimensions · preprocess · correction · seed · ae_divisor · ae_round · ae_dropout · PD_type · recon_kind · filter_var · filter_year · filter_PD_duration · discovery · validation · cluster · covariance · tolerance · n_clusters.

---

## Extending the pipeline

### Adding a new modality dataset

Register the dataset in `data_config.yaml` under the `datasets:` key, then pass its name to `--datasets`:

```yaml
datasets:
  my_proteomics:
    path: data/proteomics.csv   # rows = patients, columns = features
    id_column: PATNO
    sep: ","
    transpose: false
```

```bash
python subtyping.py --datasets my_proteomics ...
```

For a file where features are rows and patients are columns (e.g. a standard expression matrix), set `transpose: true`. The first column after transposition becomes the patient ID unless you specify `id_column`.

---

### Adding a new clinical outcome variable

All longitudinal columns in `--longitudinal_data` are automatically included in the post-clustering statistical comparison — no code change is needed. Simply add the new variable to your longitudinal CSV following the naming convention:

```
PATNO_<Timepoint>_<VariableName>
```

Valid timepoints are `BLSC`, `Y01`, `Y02`, `Y03`, `Y04`, `Y05`, and difference timepoints `diffY01` … `diffY05`. For example:

```
PATNO_Y02_UPSIT-Score
PATNO_diffY03_UPDRS-III-Score
```

The pipeline will automatically:
1. Run ANOVA across clusters at each timepoint.
2. Run ANCOVA controlling for the covariates configured in `data_config.yaml`.
3. Run post-hoc pairwise tests (`--post_hoc diff3` or `all`).

---

### Adding or changing ANCOVA covariates

Edit the `ancova:` section of `data_config.yaml`. The names must match column names in your cross-sectional CSV:

```yaml
ancova:
  covariates:
    - AGE_BL       # baseline age
    - SEX          # sex
    - EDUCYRS      # years of education — add any extra covariate here
```

Covariates that are missing for a given patient are handled gracefully (that patient is excluded from ANCOVA for the affected comparison but included in the ANOVA).

---

### Adding a new patient-filtering variable

Use `--filter_var` and `--filter_year` at runtime — no code or config change is required. The variable must exist in the longitudinal CSV:

```bash
python subtyping.py \
  --filter_var UPDRS-III-Score MoCA-Score \
  --filter_year diffY03 \
  ...
```

This retains only patients who have valid measurements for **all** listed variables at the specified timepoint(s). Multiple timepoints are supported:

```bash
--filter_var UPDRS-III-Score --filter_year Y01 Y03
```

---

### Adding a new PD subtype filter

The `--PD_type` argument filters the cohort by columns in the cross-sectional CSV whose names start with `CONSENSUS_`. To add a new subtype (e.g. `SNCA`), add a boolean column `CONSENSUS_SNCA` to the cross-sectional CSV and then pass `--PD_type SNCA`.

```bash
python subtyping.py --PD_type SNCA ...
```

Multiple types can be combined (the union of matching patients is used):

```bash
python subtyping.py --PD_type LRRK2 GBA ...
```

---

### Adding a new clustering algorithm

Clustering is dispatched in `utils/reduction_cluster.py:apply_clustering()`. To add a new algorithm, add an `elif args.cluster == "my_algo":` branch that returns an integer array of cluster labels. Then add the name to the `choices` list of `--cluster` in `subtyping.py:parse_args()`.

---

### Adding a new dimensionality reduction method

Reduction is dispatched in `utils/reduction_cluster.py:preprocess_dimensionality_reduction()`. Add an `elif args.reduction == "my_method":` branch that returns `(fitted_model, reduced_data)`. Register the name in the `--reduction` `choices` list in `subtyping.py`. For replication to work, also add a corresponding branch in `replicate_dimensionality_reduction()` in the same file.