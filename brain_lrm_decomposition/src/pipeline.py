"""End-to-end orchestration: features -> probes -> encoding -> variance partition.

The pipeline concatenates runs within a participant, runs probes on the LRM
hidden states to predict each game-state family, then fits encoding models
from the *probe-predicted* family features to BOLD per ROI, with leave-one-
family-out variance partitioning.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .data import RunBundle
from .encoding import variance_partition
from .features import extract_all
from .probes import best_layer_per_family, run_probes
from .rois import ROIS


def _stack_runs(bundles: List[RunBundle], families):
    """Stack runs along time; return features, lrm hidden states, bold, nuisance."""
    feats_by_family = {fam: [] for fam in families}
    lrm = []
    bold_by_roi = {roi: [] for roi in ROIS}
    nuisance_cols = []
    for b in bundles:
        f = extract_all(b.trajectory, families)
        for fam in families:
            feats_by_family[fam].append(f[fam])
        lrm.append(b.lrm_hidden)
        for roi in ROIS:
            bold_by_roi[roi].append(b.bold[roi])
        T = b.lrm_hidden.shape[0]
        nuisance_cols.append(
            np.stack(
                [
                    b.button_press,
                    np.full(T, b.game_id, dtype=np.float32),
                    np.full(T, b.level_id, dtype=np.float32),
                    np.arange(T, dtype=np.float32) / T,
                ],
                axis=1,
            )
        )
    feats_by_family = {fam: np.concatenate(v, axis=0) for fam, v in feats_by_family.items()}
    lrm = np.concatenate(lrm, axis=0)
    bold_by_roi = {roi: np.concatenate(v, axis=0) for roi, v in bold_by_roi.items()}
    nuisance = np.concatenate(nuisance_cols, axis=0)
    return feats_by_family, lrm, bold_by_roi, nuisance


@dataclass
class PipelineResult:
    probe_scores: Dict[int, Dict[str, float]]
    best_layers: Dict[str, int]
    variance_partition: Dict[str, Dict[str, float]]  # roi -> {unique_*, full_*, ...}


def run_for_participant(
    bundles: List[RunBundle], cfg: dict
) -> PipelineResult:
    families = cfg["features"]["families"]
    probe_cfg = cfg["probes"]
    enc_cfg = cfg["encoding"]

    feats, lrm, bold_by_roi, nuisance = _stack_runs(bundles, families)

    scores, preds = run_probes(
        lrm_hidden=lrm,
        features_by_family=feats,
        alpha=probe_cfg["alpha"],
        layer_stride=probe_cfg["layer_stride"],
    )
    best_layers = best_layer_per_family(scores)

    # use probe-predicted family features from the best layer per family
    probed_family_features = {
        fam: preds[best_layers[fam]][fam] for fam in families
    }

    # collapse LRM hidden states to a single (T, hidden) by mean across sampled layers,
    # so it can serve as the upper-bound encoder input
    lrm_full = lrm.mean(axis=1)

    vp = {}
    for roi, bold in bold_by_roi.items():
        vp[roi] = variance_partition(
            family_features=probed_family_features,
            nuisance=nuisance,
            bold=bold,
            lrm_full=lrm_full,
            alpha_grid=tuple(enc_cfg["alpha_grid"]),
            n_folds=enc_cfg["n_folds"],
        )

    return PipelineResult(
        probe_scores=scores,
        best_layers=best_layers,
        variance_partition=vp,
    )


def aggregate_across_participants(
    per_participant: List[PipelineResult],
) -> Dict[str, Dict[str, float]]:
    """Mean variance-partition values across participants."""
    rois = per_participant[0].variance_partition.keys()
    keys = per_participant[0].variance_partition[next(iter(rois))].keys()
    agg = {roi: {k: 0.0 for k in keys} for roi in rois}
    for res in per_participant:
        for roi, vals in res.variance_partition.items():
            for k, v in vals.items():
                agg[roi][k] += v / len(per_participant)
    return agg
