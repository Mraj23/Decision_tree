# Decomposing Brain-Aligned LRM Representations During Game Learning

> **Research question.** What game-state variables inside an LRM's internal
> representation explain its alignment with human fMRI during game learning?
> More specifically: is the LRM--brain alignment driven by abstract causal-rule
> representations, or mostly by lower-level spatial layout, object identity,
> action policy, and value features?

This builds directly on the *Reason to Play* replay-encoding setup. That work
already shows DeepSeek/LRM hidden states predict human BOLD better than DDQN,
EfficientZero, and EMPA, but explicitly leaves *functional decomposition* of
those representations to future work. We do that decomposition.

## Dataset

Single dataset: **Tomov et al. 2023 VGDL fMRI + behavior** -- 32 healthy adults
learning grid-world VGDL games while in the scanner. Six games per participant
across six runs, nine levels per game, 60s per level.

- Raw BIDS BOLD + events + anatomicals: **OpenNeuro `ds004323`**
  ([openneuro.org/datasets/ds004323](https://openneuro.org/datasets/ds004323))
- Paper: Tomov et al. 2023, *The neural architecture of theory-based reinforcement
  learning*, **Neuron**
  ([PDF](https://gershmanlab.com/pubs/Tomov23.pdf),
   [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10200004/))
- Preprocessing, GLMs, ROI masks, RSA: **`tomov/VGDL-fMRI-Data-Analysis`**
  ([github.com/tomov/VGDL-fMRI-Data-Analysis](https://github.com/tomov/VGDL-fMRI-Data-Analysis))
- VGDL engine + theory-based RL agent (trajectory replay, Q-values, state values):
  **`tomov/RC_RL`** branch `fmri`
  ([github.com/tomov/RC_RL/tree/fmri](https://github.com/tomov/RC_RL/tree/fmri))

Download:

```bash
pip install openneuro-py
openneuro-py download --dataset ds004323 --target-dir data/vgdl_fmri
```

LRM hidden states are not downloadable -- generate them by running the
replay harness on DeepSeek/Qwen weights from HuggingFace.

## Pipeline

```
human trajectories ──> game-state features ───────────┐
                                                       │
human trajectories ──> LRM replay ──> hidden states ──> probes ──> probed features
                                                       │
fMRI BOLD per ROI <─────────────────── encoding models <┘
                                       (variance-partitioned by family)
```

### Replay (Step 1)

Mirror the *Reason to Play* harness: at each human timestep, feed the LRM the
current game state plus prior observation/action history; capture hidden
states at the final input token, every Nth layer; discard generations. Replay
ensures the model sees exactly the state the human saw.

### Feature families (Steps 2--3)

For every timestep we derive game-state variables from the VGDL environment,
then train ridge probes from each sampled LRM layer to each family. Probe
R² across layers gives an interpretable map of where the LRM encodes what.

| Family    | Variables                                              |
|-----------|--------------------------------------------------------|
| `spatial` | avatar xy, object positions, distances, walls          |
| `object`  | visible object types, counts, inventory                |
| `rule`    | active interaction rules, rule-change events, win/loss |
| `value`   | per-action Q-values, state value, advantage            |
| `policy`  | next action, legal action mask                         |

Goal/termination variables (`win_available`, `loss_imminent`) and learning-update
events (rule-change deltas) live inside `rule`, matching the *minimal* version
of the design: causal + goal rules merged into one family. Splitting them is a
one-line config change in `src/features.py::rule_features`.

### Encoding + variance partitioning (Step 4)

Per ROI, fit ridge encoders from the probe-predicted features to BOLD. Compute
unique held-out R² per family by leave-one-family-out, with the full LRM
hidden state fit as upper bound and the difference reported as
`lrm_residual`. Always-on nuisance regressors: button press, game id, level
id, time.

ROI families match Tomov 2023 / *Reason to Play*: visual, parietal, motor,
striatum, frontal.

## Hypotheses

| ROI           | Predicted top unique family |
|---------------|-----------------------------|
| visual        | spatial / object            |
| parietal      | spatial + policy            |
| motor         | policy                      |
| striatum      | value                       |
| frontal / IFG | rule                        |

**Strong positive result.** Causal-rule probes explain unique frontal-ROI
variance after controlling for spatial, object, value, policy, button press,
game id, level id, and time. Interpretation: LRM--brain alignment reflects
abstract game-rule representations, not just visual or action-value similarity.

**Strong negative result.** Spatial and value/policy explain most of the
LRM--fMRI alignment; rule features add little unique variance. Interpretation:
the LRM alignment from the prior paper may not primarily reflect abstract
causal game understanding.

Either outcome is publishable.

## Directory layout

```
brain_lrm_decomposition/
  configs/default.yaml        hyperparameters
  src/
    data.py                   loaders (real = stubs) + synthetic generator
    features.py               5 game-state feature extractors
    probes.py                 ridge probes, layer-stride sweep
    encoding.py               ridge BOLD encoding + variance partitioning
    rois.py                   ROI groupings
    pipeline.py               orchestration per participant + aggregation
  scripts/
    run_pipeline.py           end-to-end
    make_figure.py            stacked-bar variance-partitioning figure
  data/                       real data (gitignored)
  results/                    figures + tables
```

## Real-data wiring

Three functions in `src/data.py` raise `NotImplementedError` and document
expected shapes. They are the only thing that needs real implementations:

| Function                  | Source                              |
|---------------------------|-------------------------------------|
| `load_trajectories`       | `tomov/RC_RL` replay of human runs  |
| `load_lrm_hidden_states`  | your DeepSeek/Qwen replay outputs   |
| `load_bold`               | `tomov/VGDL-fMRI-Data-Analysis` ROI extraction over ds004323 |

Everything downstream is data-agnostic.

## Run it

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py --config configs/default.yaml --synthetic
python scripts/make_figure.py --results results/
```

The synthetic generator plants known ROI→family drivers (rule→frontal,
value→striatum, policy→motor) so the pipeline's recovery acts as a
methodology sanity check before real data lands.

## Title for the writeup

*What Does the Brain-Aligned LRM Represent? Decomposing Neural Alignment
During Human Game Learning.*
