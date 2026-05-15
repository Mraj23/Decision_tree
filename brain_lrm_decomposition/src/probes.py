"""Probing LRM hidden states for game-state variables.

For every sampled layer and every feature family, fit a ridge probe from the
layer activations to the family features. Returns:

* `probe_scores[layer][family]` -- held-out R^2
* `probed_features[layer][family]` -- (T, n_features) predicted features
   reconstructed across the whole dataset via cross-validated predictions

These predicted features feed downstream into the brain encoding models, so
that the encoder is asking: "how much fMRI variance is explained by what the
LRM actually represents about this family?"
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean(axis=0)) ** 2) + 1e-12
    return float(1.0 - ss_res / ss_tot)


def cross_val_probe(
    X: np.ndarray, Y: np.ndarray, alpha: float = 1.0, n_folds: int = 5
) -> Tuple[float, np.ndarray]:
    """Fit a ridge probe with KFold; return mean R^2 and held-out predictions."""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=0)
    preds = np.zeros_like(Y)
    r2s = []
    for train, test in kf.split(X):
        model = Ridge(alpha=alpha)
        model.fit(X[train], Y[train])
        p = model.predict(X[test])
        preds[test] = p
        r2s.append(_r2(Y[test], p))
    return float(np.mean(r2s)), preds


def run_probes(
    lrm_hidden: np.ndarray,
    features_by_family: Dict[str, np.ndarray],
    alpha: float = 1.0,
    layer_stride: int = 1,
    n_folds: int = 5,
) -> Tuple[Dict[int, Dict[str, float]], Dict[int, Dict[str, np.ndarray]]]:
    """
    Args:
        lrm_hidden: (T, n_layers, hidden_dim)
        features_by_family: family -> (T, n_features)

    Returns:
        scores[layer][family] = R^2
        preds[layer][family]  = (T, n_features)
    """
    T, n_layers, _ = lrm_hidden.shape
    layers = list(range(0, n_layers, layer_stride))
    scores: Dict[int, Dict[str, float]] = {}
    preds: Dict[int, Dict[str, np.ndarray]] = {}
    for layer in layers:
        X = lrm_hidden[:, layer, :]
        scores[layer] = {}
        preds[layer] = {}
        for fam, Y in features_by_family.items():
            r2, p = cross_val_probe(X, Y, alpha=alpha, n_folds=n_folds)
            scores[layer][fam] = r2
            preds[layer][fam] = p
    return scores, preds


def best_layer_per_family(
    scores: Dict[int, Dict[str, float]]
) -> Dict[str, int]:
    families = next(iter(scores.values())).keys()
    out = {}
    for fam in families:
        out[fam] = max(scores.keys(), key=lambda L: scores[L][fam])
    return out
