# Decomposing Brain-Aligned LRM Representations During Game Learning

First pass at the experiment:

> Is LRM--fMRI alignment during human game learning driven by causal-rule
> representations beyond spatial layout and action-value features?

The pipeline runs end-to-end on synthetic stand-in data so the methodology
is reviewable before real VGDL trajectories, DeepSeek hidden states, and
fMRI BOLD are wired in.

## Pipeline

```
trajectories ──> game-state features (spatial, object, rule, value, policy)
              \
               > LRM hidden states ──> probes ──> probed features
              /
fMRI BOLD <───── encoding models (ridge) ──> variance partitioning by ROI
```

Five feature families are computed from VGDL state for every timestep
and probed from every Nth LRM layer:

| Family          | Example variables                                  |
|-----------------|----------------------------------------------------|
| `spatial`       | avatar x/y, object positions, distances, walls     |
| `object`        | object identities, counts, inventory               |
| `rule`          | active interaction rules, win/loss conditions      |
| `value`         | per-action Q-values, state value                   |
| `policy`        | next action, action affordances                    |

Each family is fit to BOLD by ROI with ridge regression. Variance is
partitioned so each family's *unique* contribution is reported alongside
the full-LRM hidden-state encoding model (the upper bound) and the
unexplained LRM residual.

## Directory layout

```
brain_lrm_decomposition/
  configs/
    default.yaml          experiment hyperparameters
  src/
    data.py               loaders + synthetic data generators
    features.py           game-state feature extraction
    probes.py             linear / ridge probes
    encoding.py           ridge BOLD encoding + variance partitioning
    rois.py               ROI groupings (visual/parietal/motor/frontal/striatum)
    pipeline.py           orchestration
  scripts/
    run_pipeline.py       end-to-end run on synthetic data
    make_figure.py        stacked variance-partitioning figure
  results/                figures + tables written here
  data/                   real data goes here (gitignored)
```

## Run it

```
pip install -r requirements.txt
python scripts/run_pipeline.py --config configs/default.yaml --synthetic
python scripts/make_figure.py --results results/
```

## Plugging in real data

Replace the three loaders in `src/data.py`:

* `load_trajectories` -- VGDL state sequences per participant
* `load_lrm_hidden_states` -- DeepSeek/Qwen replay activations
* `load_bold` -- preprocessed fMRI BOLD per ROI

Everything downstream is data-agnostic.

## Main figure target

Stacked-bar variance partitioning by ROI:

```
ROI            spatial  object  rule   value  policy  LRM residual
visual         ███████  ██      .      .      .       ███
parietal       ████     ███     █      .      ██      ████
motor          .        .       .      ██     ██████  ███
striatum       .        .       █      █████  ██      ████
frontal/IFG    ██       ██      █████  ██     ██      ███
```

The headline result is the *unique* rule-feature contribution to frontal
ROIs after controlling for spatial layout, object identity, action policy,
value, button presses, game id, level id, and time.
