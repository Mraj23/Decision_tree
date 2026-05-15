"""Game-state feature extraction.

Each feature family returns a 2D array of shape (n_timesteps, n_features) for
a single trajectory. A `TrajectorySample` bundles the raw state needed by
every extractor so that the call site does not have to know which family
needs which fields.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class TrajectorySample:
    """Per-timestep state for one participant on one run.

    All arrays have a leading time axis of length T.
    """

    avatar_xy: np.ndarray              # (T, 2)
    object_positions: np.ndarray       # (T, n_object_types, 2), NaN if absent
    object_present: np.ndarray         # (T, n_object_types), {0,1}
    inventory: np.ndarray              # (T, n_object_types)
    walls: np.ndarray                  # (G, G) constant per run
    active_rules: np.ndarray           # (T, n_rules), {0,1}
    win_available: np.ndarray          # (T,), {0,1}
    loss_imminent: np.ndarray          # (T,), {0,1}
    q_values: np.ndarray               # (T, n_actions)
    state_value: np.ndarray            # (T,)
    next_action: np.ndarray            # (T,) int in [0, n_actions)
    legal_actions: np.ndarray          # (T, n_actions), {0,1}


def _flatten_object_positions(positions: np.ndarray) -> np.ndarray:
    """(T, n_obj, 2) -> (T, 2*n_obj), NaNs -> 0 with present-mask handled separately."""
    T, n_obj, _ = positions.shape
    flat = positions.reshape(T, 2 * n_obj).copy()
    flat[np.isnan(flat)] = 0.0
    return flat


def spatial_features(sample: TrajectorySample) -> np.ndarray:
    T = sample.avatar_xy.shape[0]
    avatar = sample.avatar_xy.astype(np.float32)
    obj_flat = _flatten_object_positions(sample.object_positions).astype(np.float32)

    # distance from avatar to each object type (NaN positions -> distance = -1 sentinel)
    obj = sample.object_positions
    diffs = obj - avatar[:, None, :]
    dists = np.linalg.norm(diffs, axis=-1)
    dists = np.where(np.isnan(dists), -1.0, dists).astype(np.float32)

    walls_flat = np.broadcast_to(
        sample.walls.reshape(1, -1), (T, sample.walls.size)
    ).astype(np.float32)

    return np.concatenate([avatar, obj_flat, dists, walls_flat], axis=1)


def object_features(sample: TrajectorySample) -> np.ndarray:
    present = sample.object_present.astype(np.float32)
    counts = present.cumsum(axis=0).astype(np.float32)
    inv = sample.inventory.astype(np.float32)
    return np.concatenate([present, counts, inv], axis=1)


def rule_features(sample: TrajectorySample) -> np.ndarray:
    rules = sample.active_rules.astype(np.float32)
    win = sample.win_available.astype(np.float32)[:, None]
    loss = sample.loss_imminent.astype(np.float32)[:, None]
    # rule-update events: rule changes between t-1 and t
    diffs = np.zeros_like(rules)
    diffs[1:] = (rules[1:] != rules[:-1]).astype(np.float32)
    return np.concatenate([rules, diffs, win, loss], axis=1)


def value_features(sample: TrajectorySample) -> np.ndarray:
    q = sample.q_values.astype(np.float32)
    v = sample.state_value.astype(np.float32)[:, None]
    adv = q - v
    return np.concatenate([q, v, adv], axis=1)


def policy_features(sample: TrajectorySample) -> np.ndarray:
    T, n_actions = sample.q_values.shape
    one_hot = np.zeros((T, n_actions), dtype=np.float32)
    one_hot[np.arange(T), sample.next_action] = 1.0
    legal = sample.legal_actions.astype(np.float32)
    return np.concatenate([one_hot, legal], axis=1)


FAMILY_EXTRACTORS = {
    "spatial": spatial_features,
    "object": object_features,
    "rule": rule_features,
    "value": value_features,
    "policy": policy_features,
}


def extract_all(sample: TrajectorySample, families) -> Dict[str, np.ndarray]:
    return {f: FAMILY_EXTRACTORS[f](sample) for f in families}
