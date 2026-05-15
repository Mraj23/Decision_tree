"""End-to-end run of the decomposition pipeline.

Usage:
    python scripts/run_pipeline.py --config configs/default.yaml --synthetic

Writes per-participant probe scores and the across-participant variance-
partitioning table to `results/`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import make_synthetic_dataset
from src.pipeline import (
    PipelineResult,
    aggregate_across_participants,
    run_for_participant,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=str(ROOT / "configs/default.yaml"))
    p.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic data generator (real loaders are NotImplementedError stubs).",
    )
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    results_dir = ROOT / cfg["output"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    if not args.synthetic:
        raise SystemExit(
            "Real-data path requires implementing the loaders in src/data.py. "
            "Re-run with --synthetic to exercise the pipeline."
        )

    print("[1/4] generating synthetic dataset...")
    bundles = make_synthetic_dataset(cfg, families=cfg["features"]["families"])
    by_pid = defaultdict(list)
    for b in bundles:
        by_pid[b.participant_id].append(b)

    print(f"[2/4] running per-participant pipeline ({len(by_pid)} participants)...")
    per_participant = []
    for pid, runs in sorted(by_pid.items()):
        print(f"  participant {pid} ({len(runs)} runs)")
        per_participant.append(run_for_participant(runs, cfg))

    print("[3/4] aggregating across participants...")
    agg = aggregate_across_participants(per_participant)

    print("[4/4] writing results...")
    # write probe scores from participant 0 as representative
    p0_scores = {
        str(layer): {fam: float(score) for fam, score in fams.items()}
        for layer, fams in per_participant[0].probe_scores.items()
    }
    (results_dir / "probe_scores_p0.json").write_text(json.dumps(p0_scores, indent=2))

    # write across-participant variance partition
    out = {roi: {k: float(v) for k, v in vals.items()} for roi, vals in agg.items()}
    (results_dir / "variance_partition.json").write_text(json.dumps(out, indent=2))

    print(f"done. results in {results_dir}/")
    for roi, vals in out.items():
        ufams = {k.replace("unique_", ""): v for k, v in vals.items() if k.startswith("unique_")}
        order = sorted(ufams, key=ufams.get, reverse=True)
        head = ", ".join(f"{k}={ufams[k]:.3f}" for k in order)
        print(f"  {roi:>10s}  unique R^2: {head}  | full_lrm={vals.get('full_lrm', float('nan')):.3f}")


if __name__ == "__main__":
    main()
