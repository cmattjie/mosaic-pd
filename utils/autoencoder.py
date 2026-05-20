# autoencoder.py

import os
import shutil
import warnings
import random
from typing import Optional, Set, Sequence, List, Iterator, Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset, Dataset, Sampler
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from torch.utils.tensorboard import SummaryWriter
from contextlib import nullcontext

from utils.path_tags import (
    _base_root,
    ae_build_candidate_ckpt_paths,
    ae_training_paths,
    tb_logdir as _tb_logdir,
)

# =============================================================================
# Utility helpers
# =============================================================================

# Canonicalize recon kinds
def canon_recon(s: str) -> str:
    s = (s or "binomial").strip().lower()
    if s in {"beta-binomial", "beta_binomial", "beta-binom", "beta_binom"}:
        return "betabinomial"
    if s in {"l1", "manhattan"}:
        return "mae"
    if s in {"bern", "bernoulli", "bce", "bin"}:
        return "binomial"
    if s in {"l2", "euclidean", "mse"}:
        return "mse"
    return s

# Decide output activation for MAE/MSE on normalized inputs
def decide_out_activation(recon_kind: str, preprocess: str) -> str:
    normed = (preprocess or "none").lower() in ("normalize", "quantile_uniform")
    return "sigmoid" if (recon_kind in {"mae", "mse"} and normed) else "identity"

def reindex_to_patno_order(X: np.ndarray, ids: np.ndarray, patno_order: np.ndarray) -> np.ndarray:
    ids = np.asarray(ids, dtype=str)
    patno_order = np.asarray(patno_order, dtype=str)
    if set(ids) != set(patno_order):
        raise AssertionError("PATNO mismatch between data and requested order.")
    pos = {pid: i for i, pid in enumerate(ids)}
    order_idx = np.fromiter((pos[pid] for pid in patno_order), dtype=np.int64, count=len(patno_order))
    return X[order_idx]

def save_latent(base: str, Z: np.ndarray, labels: Sequence[str], out_dir: str = "models/latent_space"):
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, f"{base}.npy"), Z)
    np.savetxt(os.path.join(out_dir, f"{base}_labels.txt"), np.asarray(labels, dtype=str), fmt="%s")

def _safe_minmax(series: pd.Series, lo=0.05, hi=0.95):
    s = series.astype(float).copy()
    qhi = s.quantile(hi); qlo = s.quantile(lo)
    s = s.clip(lower=qlo, upper=qhi)
    denom = (qhi - qlo)
    if denom == 0:
        return pd.Series(np.zeros_like(s), index=s.index, dtype=float)
    return (s - qlo) / denom

def build_hidden_sizes(input_size: int, n_features: int, ae_divisor: float, ae_round: str) -> List[int]:
    hidden = []
    aux = int(input_size)
    for _ in range(10):
        nxt = aux / ae_divisor
        nxt = np.ceil(nxt) if ae_round == "up" else np.floor(nxt)
        nxt = max(int(nxt), 1)
        if hidden and nxt >= hidden[-1]:
            nxt = max(hidden[-1] - 1, 1)
        hidden.append(nxt)
        aux = nxt
        if hidden[-1] <= ae_divisor * n_features or hidden[-1] <= 1:
            break
    return [int(h) for h in hidden if h > 0]

# =============================================================================
# Inference helper (used by main pipeline and replicate paths)
# =============================================================================
def load_ae_and_transform(
    modality: str,
    PATNO_list: np.ndarray,
    args,
    preloaded_model: "Autoencoder" = None,
    scaler_args=None,
    scaler_modality: Optional[str] = None,
    return_path: bool = False,
    all_instances: bool = True,
) -> Tuple["Autoencoder", np.ndarray]:
    """
    Unified AE inference path.

    Uses centralized path builders:
      - ae_build_candidate_ckpt_paths(modality, args, all_instances)
    IMPORTANT: If `all_instances=True`, ONLY search the all_instances root.
    """
    from utils.data import get_data, correction, replicate_preprocess  # local import avoids circulars

    # 1) Load & filter
    X, ids, _ = get_data(dataset=modality, args=args)
    ids = ids.astype(str)
    patnos = np.asarray(PATNO_list, dtype=str)
    mask = np.isin(ids, patnos)
    X = X[mask]
    ids = ids[mask]

    # 2) Reindex to exact order
    X = reindex_to_patno_order(X, ids, patnos)
    ids = patnos

    # 3) Correction
    if getattr(args, "correction", "none") in ["age", "sex", "both"]:
        X = correction(X, ids, args)

    # 4) Use trained scaler
    if getattr(args, "preprocess", "none") != "none":
        X = replicate_preprocess(X, args=(scaler_args or args), modality=(scaler_modality or modality))

    X = np.asarray(X, dtype=np.float32, order="C")
    input_size = X.shape[1]
    n_features = int(getattr(args, "n_dimensions", 2))
    recon_kind = canon_recon(getattr(args, "ae_recon_kind", "binomial"))
    out_act = decide_out_activation(recon_kind, getattr(args, "preprocess", "none"))

    AE = preloaded_model
    chosen_path = None
    if AE is None:
        hidden = build_hidden_sizes(input_size, n_features, args.ae_divisor, args.ae_round)
        AE = Autoencoder(
            input_size=input_size,
            hidden_sizes=hidden,
            n_features=n_features,
            seed=getattr(args, "set_seed", None),
            dropout=getattr(args, "ae_dropout", 0.0),
            device=getattr(args, "ae_device", 0),
            out_activation=out_act,
            recon_kind=recon_kind,
        )

        tried: List[str] = []
        candidates = ae_build_candidate_ckpt_paths(
            modality,
            args,
            all_instances=all_instances,
            models_root=getattr(args, "models_root", None),
        )
        for path in candidates:
            if path in tried:
                continue
            tried.append(path)
            if os.path.isfile(path):
                AE.load_state_dict(torch.load(path, map_location=AE.device), strict=False)
                chosen_path = path
                print(f"[AE checkpoint loaded]\n  modality: {modality}\n  path: {path}")
                break

        if chosen_path is None:
            root = _base_root(all_instances, getattr(args, "models_root", None))
            raise FileNotFoundError(
                f"[AE checkpoint NOT found]\n  modality: {modality}\n"
                f"  looked under root: '{root}'\n"
                f"  searched paths:\n    " + "\n    ".join(tried) + "\n"
                f"  Train first with train_autoencoder.py using the SAME arguments "
                f"(including --ae_recon_kind, variable filters, and all_instances={all_instances})."
            )

    AE.eval()

    # Encode
    tensor = torch.tensor(X, dtype=torch.float32)
    loader = DataLoader(
        TensorDataset(tensor),
        batch_size=150,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
    )
    Z = AE.latent_space(loader)
    if return_path:
        return AE, Z, chosen_path
    return AE, Z

# =============================================================================
# Class-balanced sampler
# =============================================================================
class MPerClassSampler(Sampler[List[int]]):
    def __init__(self, labels: Sequence[int], batch_size: int, m_per_class: int = 2,
                 drop_last: bool = True, seed: Optional[int] = None):
        if m_per_class < 2:
            raise ValueError("m_per_class must be >= 2.")
        self.labels = np.asarray(labels, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.m = int(m_per_class)
        self.drop_last = bool(drop_last)
        self.rng = random.Random(seed)
        cls_to_idx: Dict[int, List[int]] = {}
        for idx, y in enumerate(self.labels):
            if y >= 0:
                cls_to_idx.setdefault(int(y), []).append(idx)
        self.cls_to_idx = {c: idxs for c, idxs in cls_to_idx.items() if len(set(idxs)) >= self.m}
        self.classes = sorted(self.cls_to_idx.keys())
        if len(self.classes) == 0:
            raise ValueError("No classes with at least m_per_class samples found.")
        if self.batch_size % self.m != 0:
            raise ValueError(f"batch_size={self.batch_size} must be divisible by m_per_class={self.m}")
        self.p = self.batch_size // self.m
        if len(self.classes) < self.p:
            raise ValueError(f"Not enough classes ({len(self.classes)}) for P={self.p}.")
        self._reset_per_class_iters()
        n = sum(len(v) for v in self.cls_to_idx.values())
        self.num_batches = n // self.batch_size if drop_last else int(np.ceil(n / self.batch_size))

    def _reset_per_class_iters(self):
        self.per_class_lists = {}
        self.pos = {}
        for c, idxs in self.cls_to_idx.items():
            lst = list(idxs); self.rng.shuffle(lst)
            self.per_class_lists[c] = lst; self.pos[c] = 0

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        classes = self.classes[:]; self.rng.shuffle(classes)
        made = 0; i = 0
        while made < self.num_batches:
            if i + self.p > len(classes):
                self.rng.shuffle(classes); i = 0
            batch_classes = classes[i:i + self.p]; i += self.p
            batch_idx: List[int] = []
            for c in batch_classes:
                start = self.pos[c]; end = start + self.m; lst = self.per_class_lists[c]
                if end > len(lst):
                    random.shuffle(lst); self.per_class_lists[c] = lst; start = 0; end = self.m
                chosen = lst[start:end]
                if len(set(chosen)) < self.m and len(set(lst)) >= self.m:
                    chosen = random.sample(list(set(lst)), self.m)
                batch_idx.extend(chosen); self.pos[c] = end
            yield batch_idx; made += 1
        self._reset_per_class_iters()

def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

# =============================================================================
# Reconstruction losses
# =============================================================================
def _to_counts(y_norm: torch.Tensor) -> torch.Tensor:
    # Converts {0, 0.5, 1} to {0,1,2}
    return torch.clamp((2.0 * y_norm).round(), 0, 2).long()

def binomial_nll_from_logits(
    logits: torch.Tensor,
    y_counts: torch.Tensor,
    total_count: int = 2,
    mask: Optional[torch.Tensor] = None,
    reduction: str = "mean",
):
    """
    Stable Binomial NLL with optional mask. We sanitize y where mask==0 to avoid NaNs propagating.
    """
    y = y_counts.float()
    if mask is not None:
        y = torch.where(mask > 0, y, torch.zeros_like(y))

    dist = torch.distributions.Binomial(total_count=total_count, logits=logits)
    nll = -dist.log_prob(y)  # [B,S]

    if mask is not None:
        nll = nll * mask
        denom = mask.sum().clamp_min(1.0)
        return nll.sum() / denom if reduction == "mean" else nll.sum()
    return nll.mean() if reduction == "mean" else nll.sum()

def betabinom_nll(
    y_counts: torch.Tensor,
    p_logits: torch.Tensor,
    conc_logits: torch.Tensor,
    n: int = 2,
    mask: Optional[torch.Tensor] = None,
    reduction: str = "mean",
    eps: float = 1e-6,
):
    """
    Beta-Binomial NLL:
      y ~ BetaBinomial(n, a=p*c, b=(1-p)*c), with p = sigmoid(p_logits), c = softplus(conc_logits)
    Works with broadcasting, masks out NaNs safely, and accepts integer n.
    """
    # force all math to float32 (even if caller is in fp16/bf16 autocast)
    y = y_counts.float()
    p_logits = p_logits.float()
    conc_logits = conc_logits.float()
    mask = mask.float() if mask is not None else None
    if mask is not None:
        y = torch.where(mask > 0, y, torch.zeros_like(y))

    p = torch.sigmoid(p_logits).clamp(eps, 1.0 - eps)
    c = F.softplus(conc_logits) + eps
    if c.dim() < p.dim():
        c = c.view(1, -1).expand_as(p)
    a = p * c
    b = (1.0 - p) * c

    n_t = torch.as_tensor(n, dtype=y.dtype, device=y.device)
    n_b = n_t.expand_as(y)

    ll = (
        torch.lgamma(n_b + 1.0) - torch.lgamma(y + 1.0) - torch.lgamma(n_b - y + 1.0)
        + torch.lgamma(y + a) + torch.lgamma(n_b - y + b) + torch.lgamma(a + b)
        - torch.lgamma(n_b + a + b) - torch.lgamma(a) - torch.lgamma(b)
    )
    nll = -ll

    if mask is not None:
        nll = nll * mask
        denom = mask.sum().clamp_min(1.0)
        return nll.sum() / denom if reduction == "mean" else nll.sum()
    return nll.mean() if reduction == "mean" else nll.sum()

class OrdinalHead(nn.Module):
    # Proportional odds with 3 ordered categories: 0 < 1 < 2
    def __init__(self, S: int):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor([[-1.0, 1.0]]).repeat(S, 1))  # [S,2]

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        theta = torch.sort(self.theta, dim=1).values
        t1, t2 = theta[:, 0], theta[:, 1]
        P_ge1 = torch.sigmoid(s - t1)
        P_ge2 = torch.sigmoid(s - t2)
        P0 = 1.0 - P_ge1
        P2 = P_ge2
        P1 = P_ge1 - P_ge2
        P = torch.stack([P0, P1, P2], dim=-1).clamp(1e-6, 1 - 1e-6)
        return P

def ordinal_ce(P: torch.Tensor, y: torch.Tensor, mask: Optional[torch.Tensor] = None, reduction="mean"):
    logp = torch.log(P.gather(-1, y.long().unsqueeze(-1)).squeeze(-1))
    if mask is not None:
        logp = logp * mask
        denom = mask.sum().clamp_min(1.0)
        return -(logp.sum() / denom) if reduction == "mean" else -logp.sum()
    return -logp.mean() if reduction == "mean" else -logp.sum()

# =============================================================================
# Autoencoder
# =============================================================================

class Autoencoder(nn.Module):
    TOL = 1e-5  # tolerance for value checks

    def __init__(
        self,
        input_size,
        hidden_sizes,
        n_features=2,
        seed=None,
        dropout=0.0,
        device=0,
        out_activation: str = "identity",
        recon_kind: str = "binomial",   # {"binomial","betabinomial","ordinal","mae","mse"}
    ):
        super().__init__()

        # Robust device selection with bounds check
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            try:
                req = int(device)
            except Exception:
                req = 0
            idx = req if 0 <= req < n else 0
            if idx != req:
                warnings.warn(f"Requested CUDA device {device} not available (found {n}); using cuda:{idx}.")
            self.device = torch.device(f"cuda:{idx}")
        else:
            self.device = torch.device("cpu")

        self.recon_kind = str(recon_kind).lower()
        if self.recon_kind == "l2":
            self.recon_kind = "mse"

        _valid = {"binomial", "betabinomial", "ordinal", "mae", "mse"}
        if self.recon_kind not in _valid:
            raise ValueError(f"Unknown ae_recon_kind='{self.recon_kind}'. Valid: {sorted(_valid)}")

        # Seeds
        if seed is not None:
            set_seed(seed)

        self._pref_normalized = (out_activation == "sigmoid")
        self._default_impute_norm = 0.5
        self._default_impute_counts = 1.0

        # Encoder
        encoder_layers = []
        aux_size = input_size
        for h_size in hidden_sizes:
            encoder_layers += [nn.Linear(aux_size, h_size), nn.BatchNorm1d(h_size), nn.LeakyReLU()]
            if dropout > 0.0:
                encoder_layers.append(nn.Dropout(dropout))
            aux_size = h_size
        encoder_layers.append(nn.Linear(hidden_sizes[-1], n_features))
        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder core
        decoder_layers = []
        aux_size = n_features
        for h_size in reversed(hidden_sizes):
            decoder_layers += [nn.Linear(aux_size, h_size), nn.LeakyReLU()]
            if dropout > 0.0:
                decoder_layers.append(nn.Dropout(dropout))
            aux_size = h_size
        self.decoder_core = nn.Sequential(*decoder_layers)

        # Output heads depend on recon_kind
        if self.recon_kind in {"binomial", "betabinomial"}:
            self.logits_head = nn.Linear(hidden_sizes[0], input_size)
            if self.recon_kind == "betabinomial":
                self.conc_logits = nn.Parameter(torch.zeros(input_size))
        elif self.recon_kind == "ordinal":
            self.score_head = nn.Linear(hidden_sizes[0], input_size)
            self.ordinal_head = OrdinalHead(input_size)
        elif self.recon_kind in {"mae", "mse"}:
            if self.recon_kind == "mae":
                self.mae_head = nn.Linear(hidden_sizes[0], input_size)
            else:
                self.mse_head = nn.Linear(hidden_sizes[0], input_size)
            if out_activation == "sigmoid":
                self.final_act = nn.Sigmoid()
            elif out_activation == "tanh":
                self.final_act = nn.Tanh()
            else:
                self.final_act = nn.Identity()
        else:
            raise AssertionError("Should not get here.")

        self.apply(self._init_weights)

    # -------------------- Scale detection / validation / imputation --------------------

    @staticmethod
    def _unique_finite(x: torch.Tensor) -> torch.Tensor:
        finite = torch.isfinite(x)
        if not finite.any():
            return torch.empty(0, device=x.device, dtype=x.dtype)
        vals = torch.unique(x[finite])
        return vals

    def _values_match_set(self, vals: torch.Tensor, allowed: List[float]) -> bool:
        if vals.numel() == 0:
            return True
        allowed_t = torch.tensor(allowed, device=vals.device, dtype=vals.dtype)
        diffs = (vals.view(-1, 1) - allowed_t.view(1, -1)).abs()
        return bool((diffs.min(dim=1).values <= self.TOL).all().item())

    def _detect_scale_and_validate(self, x: torch.Tensor) -> str:
        # Continuous mode for MAE/MSE
        if self.recon_kind in {"mse", "mae"}:
            return "continuous"

        # Otherwise, enforce genotype alphabets
        vals = self._unique_finite(x)
        has_half = (vals.numel() > 0) and bool((vals - 0.5).abs().min().item() <= self.TOL)
        has_two  = (vals.numel() > 0) and bool((vals - 2.0).abs().min().item() <= self.TOL)

        ok_norm   = self._values_match_set(vals, [0.0, 0.5, 1.0])
        ok_counts = self._values_match_set(vals, [0.0, 1.0, 2.0])

        if ok_norm and ok_counts:
            if has_half:
                return "normalized"
            if has_two:
                return "counts"
            return "normalized" if self._pref_normalized else "counts"

        if ok_norm:
            return "normalized"
        if ok_counts:
            return "counts"

        with torch.no_grad():
            v = vals.detach().cpu().numpy()
        raise ValueError(
            "Input contains values outside the allowed SNP alphabets. "
            f"Expected finite values ⊆ {{0,0.5,1}} or ⊆ {{0,1,2}}, got: {np.sort(v)[:10]}{'...' if len(v)>10 else ''}"
        )

    def _impute_missing(self, x: torch.Tensor, scale: str) -> torch.Tensor:
        finite = torch.isfinite(x)
        if scale == "continuous":
            fill_val = 0.0
        else:
            fill_val = self._default_impute_norm if scale == "normalized" else self._default_impute_counts
        return torch.where(finite, x, torch.full_like(x, fill_val))

    # -------------------- Core module plumbing --------------------

    def _to_device(self, obj):
        if torch.is_tensor(obj): return obj.to(self.device)
        if isinstance(obj, (list, tuple)): return type(obj)(self._to_device(o) for o in obj)
        if isinstance(obj, dict): return {k: self._to_device(v) for k, v in obj.items()}
        return obj

    @staticmethod
    def _weighted_mean(per_sample: torch.Tensor, w: Optional[torch.Tensor], eps: float = 1e-8) -> torch.Tensor:
        if w is None: return per_sample.mean()
        w = torch.clamp(w, min=0.0).to(per_sample)
        return (w * per_sample).sum() / torch.clamp(w.sum(), min=eps)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    # -------------------- Forward & reconstruction loss --------------------

    def forward(self, x):
        scale = self._detect_scale_and_validate(x)
        x_in = self._impute_missing(x, scale)

        latent = self.encoder(x_in)
        h = self.decoder_core(latent)
        if self.recon_kind in {"binomial", "betabinomial"}:
            out = self.logits_head(h)
        elif self.recon_kind == "ordinal":
            out = self.score_head(h)
        elif self.recon_kind == "mae":
            out = self.final_act(self.mae_head(h))
        elif self.recon_kind == "mse":
            out = self.final_act(self.mse_head(h))
        else:
            raise AssertionError
        return out, latent

    def reconstruction_loss(self, dec_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        finite_mask_bool = torch.isfinite(x)
        mask = finite_mask_bool.float()

        scale = self._detect_scale_and_validate(x)

        if self.recon_kind == "binomial":
            if scale == "normalized":
                y = _to_counts(x).to(dec_out.dtype)
            else:
                y = torch.clamp(torch.round(x), 0, 2).to(dec_out.dtype)
            y = torch.where(finite_mask_bool, y, torch.zeros_like(y))
            return binomial_nll_from_logits(dec_out, y, total_count=2, mask=mask, reduction="mean")

        if self.recon_kind == "betabinomial":
            if scale == "normalized":
                y = _to_counts(x).to(dec_out.dtype)
            else:
                y = torch.clamp(torch.round(x), 0, 2).to(dec_out.dtype)
            y = torch.where(finite_mask_bool, y, torch.zeros_like(y))
            return betabinom_nll(y, dec_out, self.conc_logits, n=2, mask=mask, reduction="mean")

        if self.recon_kind == "ordinal":
            if scale == "normalized":
                y = _to_counts(x)
            else:
                y = torch.clamp(torch.round(x), 0, 2)
            y = torch.where(finite_mask_bool, y, torch.zeros_like(y))
            y_long = torch.clamp(y, 0, 2).long()
            P = self.ordinal_head(dec_out)
            return ordinal_ce(P, y_long, mask=mask, reduction="mean")

        if self.recon_kind == "mae":
            x_sane = torch.where(finite_mask_bool, x, dec_out.detach())
            per = torch.abs(dec_out - x_sane)
            per = per * mask
            denom = mask.sum().clamp_min(1.0)
            return per.sum() / denom

        if self.recon_kind == "mse":
            x_sane = torch.where(finite_mask_bool, x, dec_out.detach())
            per = (dec_out - x_sane) ** 2
            per = per * mask
            denom = mask.sum().clamp_min(1.0)
            return per.sum() / denom

        raise AssertionError(f"Unknown recon_kind: {self.recon_kind}")

    # ------------------------------- Train -----------------------------------
    def fit(
        self,
        train_loader,
        val_loader,
        epochs=20,
        lr=1e-3,
        weight_decay=1e-5,
        reduce_lr_patience=10,
        factor=0.5,
        patience=45,
        alpha=0.2,               # target alpha for auxiliary loss
        args=None,
        modality=None,
        all_instances=False,
    ):
        import math

        print("Training Autoencoder...")

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # Paths
        recon_kind = canon_recon(str(getattr(args, "ae_recon_kind", self.recon_kind)).lower())

        save_path, temp_save_path = ae_training_paths(
            modality=modality or "unknown",
            args=args,
            all_instances=all_instances,
            models_root=getattr(args, "models_root", None),
        )

        # Try to reuse checkpoint
        force = bool(getattr(args, "ae_force_retrain", False))
        if not force:
            candidates = ae_build_candidate_ckpt_paths(
                modality=modality or "unknown",
                args=args,
                all_instances=all_instances,
                models_root=getattr(args, "models_root", None),
            )
            for path in candidates:
                if os.path.isfile(path):
                    try:
                        print(f"Trying to load model from {path}...")
                        state_dict = torch.load(path, map_location=self.device)
                        for k in ["regression_head.weight", "regression_head.bias",
                                  "regression_head.0.weight", "regression_head.0.bias"]:
                            state_dict.pop(k, None)
                        self.load_state_dict(state_dict, strict=False)
                        print(f"Model already exists at {path}\nLoading model...")
                        return
                    except Exception as e:
                        warnings.warn(f"Failed to load '{path}': {e}")

            if all_instances:
                print("No existing checkpoint found for all_instances. Training new model...")

        # ------------------------- Optimization setup -------------------------
        optimizer = optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=reduce_lr_patience, factor=factor)
        best_val_loss = float("inf")
        best_val_pack = {"total": float("inf"), "recon": float("inf")}
        early_stop_counter = 0

        self.to(self.device)

        amp_enabled = (self.device.type == "cuda")
        amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
        scaler = torch.amp.GradScaler(enabled=amp_enabled and amp_dtype is torch.float16)

        # --------------------------- Alpha warm-up -----------------------------
        alpha_target = float(alpha)
        warmup_epochs_cfg = int(getattr(args, "ae_alpha_warmup_epochs", 0))
        warmup_frac       = float(getattr(args, "ae_alpha_warmup_frac", 0.1))
        warmup_kind       = (getattr(args, "ae_alpha_schedule", "linear") or "linear").lower()
        warmup_epochs = warmup_epochs_cfg if warmup_epochs_cfg > 0 else int(np.ceil(max(0.0, warmup_frac) * epochs))
        use_warmup = (warmup_kind != "none") and (warmup_epochs > 0) and (alpha_target > 0.0)

        def alpha_at_epoch(ep: int) -> float:
            if not use_warmup:
                return alpha_target
            t = min(max((ep + 1) / float(warmup_epochs), 0.0), 1.0)
            ramp = 0.5 * (1.0 - math.cos(math.pi * t)) if warmup_kind == "cosine" else t
            return alpha_target * ramp

        # --------------------------- TensorBoard ------------------------------
        tb_logdir = _tb_logdir(
            "ae",
            args,
            modality=(modality or "unknown"),
        )
        os.makedirs(tb_logdir, exist_ok=True)
        if getattr(args, "tb_disable", False):
            class _DummyWriter:
                def add_scalar(self,*a,**k): pass
                def add_text(self,*a,**k): pass
                def add_histogram(self,*a,**k): pass
                def add_hparams(self,*a,**k): pass
                def flush(self): pass
                def close(self): pass
            writer = _DummyWriter()
        else:
            writer = SummaryWriter(log_dir=tb_logdir)
        print(f"[TensorBoard] Logging to: {tb_logdir}")

        writer.add_text("config/recon_kind", recon_kind, 0)
        writer.add_scalar("config/lr_init", float(1e-3), 0)
        writer.add_scalar("config/weight_decay", float(1e-5), 0)
        writer.add_scalar("config/n_features", getattr(args, "n_dimensions", 0), 0)
        writer.add_scalar("config/dropout", getattr(args, "ae_dropout", 0.0), 0)
        writer.add_scalar("config/divisor", getattr(args, "ae_divisor", 0.0), 0)
        writer.add_scalar("config/round_down_is_1", 1.0 if getattr(args, "ae_round", "down") == "down" else 0.0, 0)
        writer.add_scalar("config/device", getattr(args, "ae_device", 0), 0)

        hist_every = int(getattr(args, "tb_hist_every", 0))

        def _mean_l2_per_sample(g):
            if g is None:
                return 0.0
            if isinstance(g, (tuple, list)):
                vals = []
                for gi in g:
                    if gi is None:
                        continue
                    gi = gi.detach()
                    if gi.dim() == 1:
                        vals.append(gi.abs().mean().item())
                    else:
                        vals.append(gi.norm(dim=1).mean().item())
                return float(np.mean(vals)) if vals else 0.0
            g = g.detach()
            if g.dim() == 1:
                return float(g.abs().mean().item())
            return float(g.norm(dim=1).mean().item())

        # ------------------------------ Epoch loop ----------------------------
        with tqdm(total=epochs, desc="Training Progress", unit="epoch") as pbar:
            for epoch in range(epochs):

                alpha_eff = alpha_at_epoch(epoch)

                # ---------------------------- Train -----------------------------
                self.train()
                train_total_list, train_recon_list, train_aux_list = [], [], []
                train_grad_norm_list = []
                cov_train = {"sum_pos": 0.0, "valid": 0.0, "total": 0.0}

                grad_epoch_measured = False
                grad_lat_recon_epoch = 0.0
                grad_lat_aux_epoch   = 0.0
                grad_lat_total_epoch = 0.0

                for batch in train_loader:
                    optimizer.zero_grad(set_to_none=True)

                    if isinstance(batch, (list, tuple)):
                        data   = batch[0].to(self.device, non_blocking=True)
                        target = self._to_device(batch[1]) if len(batch) > 1 else None
                    else:
                        data = batch.to(self.device, non_blocking=True)
                        target = None

                    with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=amp_enabled):
                        dec_out, latent = self.forward(data)
                        loss_recon = self.reconstruction_loss(dec_out, data)

                    total_loss = loss_recon + alpha_eff

                    if not grad_epoch_measured:
                        g_lat_recon = torch.autograd.grad(loss_recon, latent,
                                                            retain_graph=True, allow_unused=True)[0]
                        g_lat_total = torch.autograd.grad(total_loss, latent,
                                                            retain_graph=True, allow_unused=True)[0]
                        grad_lat_recon_epoch = _mean_l2_per_sample(g_lat_recon)
                        grad_lat_total_epoch = _mean_l2_per_sample(g_lat_total)
                        grad_epoch_measured = True

                    if scaler.is_enabled():
                        scaler.scale(total_loss).backward()
                        scaler.unscale_(optimizer)
                        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0))
                        train_grad_norm_list.append(grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        total_loss.backward()
                        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0))
                        train_grad_norm_list.append(grad_norm)
                        optimizer.step()

                    train_total_list.append(float(total_loss.detach().float().item()))
                    train_recon_list.append(float(loss_recon.detach().float().item()))
                    # train_aux_list.append(float(loss_aux.detach().float().item()))

                # --------------------------- Validate ---------------------------
                self.eval()
                val_total_list, val_recon_list, val_aux_list = [], [], []
                cov_val = {"sum_pos": 0.0, "valid": 0.0, "total": 0.0}

                with torch.no_grad():
                    for val_batch in val_loader:

                        if isinstance(val_batch, (list, tuple)):
                            data_val   = val_batch[0].to(self.device, non_blocking=True)
                            target_val = self._to_device(val_batch[1]) if len(val_batch) > 1 else None
                        else:
                            data_val = val_batch.to(self.device, non_blocking=True)
                            target_val = None
                        with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=amp_enabled):
                            dec_out_val, latent_val = self.forward(data_val)
                            loss_recon_val = self.reconstruction_loss(dec_out_val, data_val)

                        val_recon_list.append(float(loss_recon_val.float().item()))
                        val_total_list.append(float((loss_recon_val).float().item()))

                # ----------------------- Bookkeeping / ES -----------------------
                avg_train_total = float(np.mean(train_total_list)) if train_total_list else float("inf")
                avg_train_recon = float(np.mean(train_recon_list)) if train_recon_list else float("inf")
                avg_grad_norm   = float(np.mean(train_grad_norm_list)) if train_grad_norm_list else 0.0

                avg_val_total = float(np.mean(val_total_list)) if val_total_list else float("inf")
                avg_val_recon = float(np.mean(val_recon_list)) if val_recon_list else float("inf")

                scheduler.step(avg_val_total)

                # if post_warmup:
                if avg_val_total < best_val_loss:
                    best_val_loss = avg_val_total
                    best_val_pack = {"total": avg_val_total, "recon": avg_val_recon}
                    early_stop_counter = 0
                    os.makedirs(os.path.dirname(temp_save_path), exist_ok=True)
                    torch.save(self.state_dict(), temp_save_path)
                else:
                    early_stop_counter += 1
                    if early_stop_counter >= patience:
                        print(f"Early stopping triggered at epoch {epoch + 1}.")
                        break

                current_lr = optimizer.param_groups[0]["lr"]

                # --------------------------- TensorBoard logs -------------------
                writer.add_scalar("opt/alpha_effective", alpha_eff, epoch + 1)
                writer.add_scalar("opt/lr", current_lr, epoch + 1)
                writer.add_scalar("opt/grad_norm", avg_grad_norm, epoch + 1)

                writer.add_scalar("grad/param_total",  avg_grad_norm,        epoch + 1)
                writer.add_scalar("grad/latent_recon", grad_lat_recon_epoch, epoch + 1)
                writer.add_scalar("grad/latent_total", grad_lat_total_epoch, epoch + 1)

                writer.add_scalar("train/total", avg_train_total, epoch + 1)
                writer.add_scalar("train/reconstruction", avg_train_recon, epoch + 1)

                writer.add_scalar("val/total", avg_val_total, epoch + 1)
                writer.add_scalar("val/reconstruction", avg_val_recon, epoch + 1)

                pbar.set_postfix(
                    train_ls=avg_train_total,
                    val_ls=avg_val_total,
                    best_val_ls=best_val_loss,
                    rec_ls=avg_val_recon,
                    # aux_ls=avg_val_aux,
                    lr=f"{current_lr:.2e}",
                )
                pbar.update(1)

        # ------------------------ End of training --------------------------
        hparams_dict = {
            "mod": modality or "unknown",
            "recon_kind": recon_kind,
            "seed": int(getattr(args, "set_seed", 0)),
            "n_features": int(getattr(args, "n_dimensions", 0)),
            "dropout": float(getattr(args, "ae_dropout", 0.0)),
            "divisor": float(getattr(args, "ae_divisor", 0.0)),
            "round": str(getattr(args, "ae_round", "down")),
            "pre": str(getattr(args, "preprocess", "none")),
            "corr": str(getattr(args, "correction", "none")),
            "batch_size": int(getattr(args, "ae_batch_size", 75)),
            "m_per_class": int(getattr(args, "ae_m_per_class", 0)),
        }
        metrics_dict = {
            "metric/val_total": float(best_val_pack["total"]),
            "metric/val_recon": float(best_val_pack["recon"]),
        }
        writer.add_hparams(hparams_dict, metrics_dict, run_name=".")
        writer.flush()
        writer.close()

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        if os.path.exists(temp_save_path):
            shutil.move(temp_save_path, save_path)
        self.load_state_dict(torch.load(save_path, map_location=self.device))
        print(f"Best model loaded from {save_path} with Validation Loss: {best_val_loss:.4f}")

    # -------------------------- Latent extraction ----------------------------
    def latent_space(self, data_loader):
        print("Getting latent space from trained autoencoder...")
        self.to(self.device).eval()
        latents = []
        with torch.no_grad():
            for batch in data_loader:
                X = batch[0] if isinstance(batch, (list, tuple)) else batch
                X = X.to(self.device, non_blocking=True)
                _, Z = self.forward(X)
                latents.append(Z.cpu().numpy())
        if len(latents) == 0:
            try:
                latent_dim = self.encoder[-1].out_features
            except Exception:
                latent_dim = 0
            return np.empty((0, latent_dim), dtype=np.float32)
        reduced_features = np.concatenate(latents, axis=0).astype(np.float32, copy=False)
        return reduced_features

# =============================================================================
# High-level trainer
# =============================================================================

def Train_Autoencoder(
    data: np.ndarray,
    args,
    labels: Sequence[str],
    modality: str,
    all_instances: bool = False,
    train_labels: Optional[Sequence[str]] = None,
    val_labels: Optional[Sequence[str]] = None,
    save_validation_only: bool = False,
):
    """
    Unified AE trainer.

    - If train_labels/val_labels are provided, they are honored.
    - Otherwise, performs stratified split (dataset x sex) from 7_cross_sectional.csv.
    - Uses canon_recon + decide_out_activation (single canonicalization).
    - Returns (AE, Z) where Z is validation embeddings if save_validation_only=True,
      else embeddings for all `data`.
    """
    print(
        f"Training Autoencoder with factor {args.ae_divisor} and round {args.ae_round}. "
        f"Dropout = {args.ae_dropout}, device = {args.ae_device}"
    )

    data = np.array(data, dtype=np.float32)
    n_features = int(getattr(args, "n_dimensions", 2))
    epochs = int(getattr(args, "epochs", 200))
    recon_kind = canon_recon(getattr(args, "ae_recon_kind", "binomial"))

    labels = np.array([str(x) for x in labels])

    # Build splits
    if train_labels is not None and val_labels is not None:
        train_ids = np.array([str(x) for x in train_labels])
        val_ids   = np.array([str(x) for x in val_labels])
        mask_train = np.isin(labels, train_ids)
        mask_val   = np.isin(labels, val_ids)
    else:
        cs_path = getattr(args, "cross_sectional_data", None)
        if not cs_path:
            raise ValueError(
                "--cross_sectional_data is required when train_labels/val_labels are not "
                "provided, so that a stratified split can be generated automatically."
            )
        cs_data = pd.read_csv(cs_path, low_memory=False)
        cs_data = cs_data[["PATNO", "dataset", "SEX"]]
        cs_data["PATNO"] = cs_data["PATNO"].astype(str)

        cs_data["dataset"] = cs_data["dataset"].astype(str)
        cs_data["SEX"] = cs_data["SEX"].astype(str)
        cs_data["DATASET_SEX"] = cs_data["dataset"] + "_" + cs_data["SEX"]
        cs_data = cs_data[cs_data["PATNO"].isin(labels)]
        assert len(set(cs_data["PATNO"]).intersection(set(labels))) == len(set(labels))

        stratify_var = cs_data["DATASET_SEX"]
        train_df, val_df = train_test_split(cs_data, test_size=0.2, stratify=stratify_var, random_state=int(getattr(args, "set_seed", 43)))
        train_ids = train_df["PATNO"].astype(str).values
        val_ids   = val_df["PATNO"].astype(str).values

        mask_train = np.isin(labels, train_ids)
        mask_val   = np.isin(labels, val_ids)

    cs_path = getattr(args, "cross_sectional_data", None)
    if not cs_path:
        raise ValueError("--cross_sectional_data is required for AE training metadata.")
    meta_all = pd.read_csv(cs_path, low_memory=False)
    meta_all["PATNO"] = meta_all["PATNO"].astype(str)
    meta_all = meta_all[meta_all["PATNO"].isin(labels)]

    train_data = data[mask_train]
    val_data   = data[mask_val]

    train_dataset = TensorDataset(torch.tensor(train_data))
    val_dataset = TensorDataset(torch.tensor(val_data))

    cuda = torch.cuda.is_available()
    num_workers = 4 if cuda else 0
    persist = (num_workers > 0)

    train_loader = DataLoader(train_dataset, batch_size=75, shuffle=True,  pin_memory=cuda,
                                num_workers=num_workers, persistent_workers=persist)
    val_loader   = DataLoader(val_dataset,   batch_size=75, shuffle=False, pin_memory=cuda,
                                num_workers=num_workers, persistent_workers=persist)

    input_size = data.shape[1]
    hidden_sizes = build_hidden_sizes(input_size, n_features, float(getattr(args, "ae_divisor", 3.0)), str(getattr(args, "ae_round", "down")))

    out_act = decide_out_activation(recon_kind, getattr(args, "preprocess", "none"))

    AE = Autoencoder(
        n_features=n_features,
        input_size=input_size,
        hidden_sizes=hidden_sizes,
        seed=int(getattr(args, "set_seed", 43)),
        dropout=float(getattr(args, "ae_dropout", 0.0)),
        device=int(getattr(args, "ae_device", 0)),
        out_activation=out_act,
        recon_kind=recon_kind,
    )

    AE.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        lr=1e-3,
        weight_decay=1e-5,
        args=args,
        modality=modality,
        all_instances=all_instances,
    )

    if save_validation_only:
        data_loader = DataLoader(
            TensorDataset(torch.tensor(val_data, dtype=torch.float32)),
            batch_size=150,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False,
        )
        Z = AE.latent_space(data_loader=data_loader)
        return AE, Z

    data_loader = DataLoader(
        TensorDataset(torch.tensor(data, dtype=torch.float32)),
        batch_size=150,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
    )
    Z_all = AE.latent_space(data_loader=data_loader)
    return AE, Z_all
