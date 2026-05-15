"""Ridge encoding from feature families to BOLD, with variance partitioning.

The headline number per (ROI, family) is the *unique* held-out R^2 from
that family after controlling for the union of all other families plus
nuisance regressors. We compute it as

    unique_R2(family) = R2(full) - R2(full \ family)

where R2 values are cross-validated voxel-mean R^2, then averaged across
participants. We also fit the LRM hidden-state encoding model as an upper
bound and report the residual after subtracting the union-of-families
contribution.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold


def _r2_per_voxel(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-12
    return 1.0 - ss_res / ss_tot


def _zscore(x, axis=0, eps=1e-6):
    return (x - x.mean(axis=axis, keepdims=True)) / (x.std(axis=axis, keepdims=True) + eps)


def fit_encoder(
    X: np.ndarray,
    Y: np.ndarray,
    alpha_grid=(0.1, 1.0, 10.0, 100.0, 1000.0),
    n_folds: int = 5,
) -> float:
    """Cross-validated voxel-mean R^2 for ridge encoding X -> Y."""
    if X.shape[1] == 0:
        return 0.0
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=0)
    r2_folds = []
    for train, test in kf.split(X):
        model = RidgeCV(alphas=list(alpha_grid))
        model.fit(_zscore(X[train]), Y[train])
        pred = model.predict(_zscore(X[test]))
        r2_folds.append(np.clip(_r2_per_voxel(Y[test], pred).mean(), -0.5, 1.0))
    return float(np.mean(r2_folds))


def _concat(features: Dict[str, np.ndarray], names) -> np.ndarray:
    if not names:
        return np.zeros((next(iter(features.values())).shape[0], 0), dtype=np.float32)
    return np.concatenate([features[n] for n in names], axis=1)


def variance_partition(
    family_features: Dict[str, np.ndarray],
    nuisance: np.ndarray,
    bold: np.ndarray,
    lrm_full: np.ndarray | None = None,
    alpha_grid=(0.1, 1.0, 10.0, 100.0, 1000.0),
    n_folds: int = 5,
) -> Dict[str, float]:
    """
    Variance partitioning by leave-one-family-out.

    Args:
        family_features: family -> (T, n_features). These should be the
                         *probe-predicted* features.
        nuisance:        (T, n_nuisance) always included.
        bold:            (T, n_voxels)
        lrm_full:        optional (T, n_features) full LRM hidden state for
                         upper-bound encoding.

    Returns:
        dict with keys:
          - unique_<family>
          - full_families
          - full_lrm                  (if lrm_full provided)
          - lrm_residual              (R^2(lrm) - R^2(full_families))
    """
    families = list(family_features.keys())
    all_names = families
    full_X = np.concatenate([_concat(family_features, all_names), nuisance], axis=1)
    r2_full = fit_encoder(full_X, bold, alpha_grid, n_folds)

    out: Dict[str, float] = {"full_families": r2_full}
    for fam in families:
        without = [n for n in all_names if n != fam]
        X_minus = np.concatenate([_concat(family_features, without), nuisance], axis=1)
        r2_minus = fit_encoder(X_minus, bold, alpha_grid, n_folds)
        out[f"unique_{fam}"] = max(0.0, r2_full - r2_minus)

    if lrm_full is not None:
        X_lrm = np.concatenate([lrm_full, nuisance], axis=1)
        r2_lrm = fit_encoder(X_lrm, bold, alpha_grid, n_folds)
        out["full_lrm"] = r2_lrm
        out["lrm_residual"] = max(0.0, r2_lrm - r2_full)

    return out
