"""Data loading and synthetic data generation.

Three real-data hooks (`load_trajectories`, `load_lrm_hidden_states`,
`load_bold`) raise `NotImplementedError` and document the expected return
shapes. The synthetic generator produces matching shapes so the rest of the
pipeline runs end-to-end.

The synthetic generator deliberately constructs BOLD as a known linear
combination of game-state features per ROI, so we can sanity-check that
variance partitioning recovers the right pattern.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .features import TrajectorySample, extract_all
from .rois import default_roi_specs


@dataclass
class RunBundle:
    participant_id: int
    run_id: int
    game_id: int
    level_id: int
    trajectory: TrajectorySample
    # (T, n_layers_sampled, hidden_dim)
    lrm_hidden: np.ndarray
    # dict roi_name -> (T, n_voxels)
    bold: Dict[str, np.ndarray]
    # (T,) {0,1} button press regressor for nuisance modeling
    button_press: np.ndarray


def load_trajectories(path):
    """Real VGDL loader. Plug in `mat73`/HDF5 reader here.

    Expected return: list[TrajectorySample], one per (participant, run).
    """
    raise NotImplementedError("Wire up real VGDL trajectory loader.")


def load_lrm_hidden_states(path):
    """Real LRM replay loader.

    Expected return: list of arrays (T, n_layers_sampled, hidden_dim),
    matching `load_trajectories` order.
    """
    raise NotImplementedError("Wire up real LRM hidden-state extractor.")


def load_bold(path):
    """Real fMRI BOLD loader.

    Expected return: list of dicts roi_name -> (T, n_voxels), matching the
    trajectory order, already preprocessed (HRF-convolved, detrended,
    z-scored within run).
    """
    raise NotImplementedError("Wire up real fMRI BOLD loader.")


def _make_trajectory(rng, T, grid, n_obj, n_actions, n_rules) -> TrajectorySample:
    avatar = rng.integers(0, grid, size=(T, 2)).astype(np.float32)
    object_positions = rng.integers(0, grid, size=(T, n_obj, 2)).astype(np.float32)
    present = rng.integers(0, 2, size=(T, n_obj)).astype(np.float32)
    object_positions = np.where(present[..., None] > 0, object_positions, np.nan)
    inventory = rng.integers(0, 3, size=(T, n_obj)).astype(np.float32)
    walls = rng.integers(0, 2, size=(grid, grid)).astype(np.float32)
    active_rules = rng.integers(0, 2, size=(T, n_rules)).astype(np.float32)
    win = rng.integers(0, 2, size=T).astype(np.float32)
    loss = rng.integers(0, 2, size=T).astype(np.float32)
    q = rng.normal(size=(T, n_actions)).astype(np.float32)
    v = q.mean(axis=1).astype(np.float32)
    next_action = rng.integers(0, n_actions, size=T)
    legal = rng.integers(0, 2, size=(T, n_actions)).astype(np.float32)

    return TrajectorySample(
        avatar_xy=avatar,
        object_positions=object_positions,
        object_present=present,
        inventory=inventory,
        walls=walls,
        active_rules=active_rules,
        win_available=win,
        loss_imminent=loss,
        q_values=q,
        state_value=v,
        next_action=next_action,
        legal_actions=legal,
    )


def _zscore(x, axis=0, eps=1e-6):
    return (x - x.mean(axis=axis, keepdims=True)) / (x.std(axis=axis, keepdims=True) + eps)


def _project(feat: np.ndarray, n_out: int, rng) -> np.ndarray:
    W = rng.normal(scale=1.0 / np.sqrt(feat.shape[1]), size=(feat.shape[1], n_out))
    return feat @ W


def make_synthetic_dataset(cfg: dict, families) -> List[RunBundle]:
    """Build a synthetic dataset where BOLD per ROI is a known mix of families."""
    syn = cfg["synthetic"]
    rng = np.random.default_rng(cfg.get("seed", 0))

    rois = default_roi_specs()
    bundles: List[RunBundle] = []
    for pid in range(syn["n_participants"]):
        for run in range(syn["n_runs"]):
            T = syn["n_timesteps_per_run"]
            traj = _make_trajectory(
                rng,
                T=T,
                grid=syn["grid_size"],
                n_obj=syn["n_object_types"],
                n_actions=syn["n_actions"],
                n_rules=syn["n_rules"],
            )

            feats = extract_all(traj, families)

            bold = {}
            for roi in rois:
                drivers = syn["driver_strengths"][roi.name]
                signal = np.zeros((T, roi.n_voxels), dtype=np.float32)
                for fam, strength in drivers.items():
                    if strength == 0.0 or fam not in feats:
                        continue
                    proj = _project(_zscore(feats[fam]), roi.n_voxels, rng)
                    signal += strength * proj.astype(np.float32)
                noise = rng.normal(scale=syn["fmri_noise"], size=signal.shape).astype(
                    np.float32
                )
                bold[roi.name] = _zscore(signal + noise)

            # LRM hidden states are also a mix of families plus noise, so that
            # probes can recover families and the encoder is non-trivial.
            n_layers = syn["lrm_n_layers_sampled"]
            hidden_dim = syn["lrm_hidden_dim"]
            lrm = np.zeros((T, n_layers, hidden_dim), dtype=np.float32)
            for layer in range(n_layers):
                acc = np.zeros((T, hidden_dim), dtype=np.float32)
                for fam, feat in feats.items():
                    # different families peak at different layers
                    layer_weight = float(np.exp(-((layer - hash(fam) % n_layers) ** 2) / 4.0))
                    acc += layer_weight * _project(_zscore(feat), hidden_dim, rng)
                acc += rng.normal(scale=0.3, size=acc.shape).astype(np.float32)
                lrm[:, layer, :] = _zscore(acc)

            buttons = (traj.next_action != 0).astype(np.float32)

            bundles.append(
                RunBundle(
                    participant_id=pid,
                    run_id=run,
                    game_id=run % 3,
                    level_id=run,
                    trajectory=traj,
                    lrm_hidden=lrm,
                    bold=bold,
                    button_press=buttons,
                )
            )
    return bundles
