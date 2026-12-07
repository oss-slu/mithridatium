# Repair

## Commands at a Glance

| Command | Purpose |
|---|---|
| `mithridatium audit` | **Detect** whether a model is backdoored. Runs a defense (e.g. FreeEagle, STRIP) and writes a verdict report. |
| `mithridatium detect` | **Input-level** poisoning detection (e.g. SCALE-UP). See [Detect](detect.md). |
| `mithridatium repair` | **Repair** a backdoored model. Runs a repair method (CLP, LMR, or ANP) and writes a modified checkpoint plus a report. |

## When to use repair vs audit

- Run `audit` first to find out **if** your model is compromised.
- Run `repair` after to **fix** a model that audit flagged as backdoored.

## Supported repair methods

Currently supported:
- 'lmr' - Logit-Margin Repulsion based repair
- 'clp' - Channel Lipschitzness-based Pruning repair
- 'anp' - Adversarial Neuron Pruning repair

## Which repair method should I use?

| Method | Extra Clean Data Needed? | Target Class Required? | Architecture Requirements | Typical Runtime | Best When... |
|---|---|---|---|---|---|
| **CLP** | **None** (Data-free) | **No** | Conv2d + BatchNorm2d (ResNet-18) | Fast (< 5 seconds) | You have zero clean images and want an immediate weight-based pruning baseline. |
| **ANP** | **Small clean set** (~500 images) | **No** | BatchNorm2d (ResNet-18) | ~1–2 min (GPU) / ~5 min (CPU, 2000 iter) | You have a small clean validation set, but do not know the backdoor trigger or target class. |
| **LMR** | **Small clean set** (~500 images) | **Yes** (`--lmr-target-class`) | Linear output layer | Moderate (~1–2 minutes) | You already identified the suspected target class (e.g. from an audit) and want targeted logit suppression. |


## Useful flags

| Flag | Role |
|---|---|
| `--model` / `-m` | Local checkpoint (`.pth` / `.pt`) to repair. |
| `--method` / `-M` | Repair method (`lmr`, `clp`, or `anp`). |
| `--data` / `-d` | LMR/ANP: dataset name for clean samples (e.g. `cifar10`). |
| `--clean-samples` / `-c` | LMR: maximum number of clean samples to use (positive integer; default `500`). |
| `--seed` / `-s` | LMR/ANP: random seed for reproducibility. |
| `--out` / `-o` | Path for the repaired output checkpoint (`.pth` / `.pt`). |
| `--report` / `-r` | Path for the JSON report, or `-` for stdout. Defaults to a sidecar beside `--out`. |
| `--force` / `-f` | Overwrite the checkpoint or report if it already exists. |
| `--lmr-target-class` | LMR: zero-based target class to repair (required; must be below the model's class count). |
| `--lmr-prune-ratio` | LMR: fraction of most-moved columns to prune (optional; default `0.10`). |
| `--lmr-repair-steps` | LMR: optimization steps for Phase 1 (optional; default `20`). |
| `--lmr-fine-tune-steps` | LMR: fine-tuning steps after pruning (optional; default `10`). |
| `--clp-threshold-mult` | CLP: finite, nonnegative pruning threshold multiplier (default `4.0`). |
| `--anp-eps` | ANP: perturbation bound ε (finite, nonnegative; default `0.4`). |
| `--anp-alpha` | ANP: weight on clean vs. perturbed loss (between `0` and `1`; default `0.2`). |
| `--anp-steps` | ANP: noise optimization steps per batch (positive integer; default `1`, as in upstream ANP). |
| `--anp-iterations` | ANP: number of iterations cycling clean data during mask optimization (positive integer; default `2000`). |
| `--anp-clean-subset-seed` | ANP: optional clean-reference subset seed; defaults to the regular `--seed`. |
| `--anp-prune-threshold` | ANP: prune channels whose mask is at or below this value (between `0` and `1`; default `0.2`). |
| `--anp-prune-fraction` | ANP: prune the lowest-scoring fraction of channels (between `0` and `1`; optional). |
| `--anp-attack-target` | ANP ASR: known backdoor target class (CIFAR-10 label 0–9). Omit to skip ASR. |
| `--anp-trigger-type` | ANP ASR: `white-square` (default), `checkerboard`, `cross`, or `blend`. |
| `--anp-trigger-alpha` | ANP ASR: white whole-image blend strength in `(0, 1]`; only for `blend` (default `0.2`). |
| `--anp-trigger-size` | ANP ASR: patch width/height in pixels (default `4` when target supplied). |
| `--anp-trigger-pos` | ANP ASR: patch position: `bottom-right`, `bottom-left`, `top-right`, or `top-left` (default `bottom-right`). |
| `--anp-asr-samples` | ANP ASR: non-target CIFAR-10 test images for ASR (default `500`). |


## LMR (Logit-Margin Repulsion)

The repair command is designed so additional repair methods can be added in the future through the `--method` option.

### LMR Requirements

LMR is a white-box repair method, meaning Mithridatium must have access to the model parameters.

LMR also requires:

- a small set of clean samples
- a target class specified with `--lmr-target-class`

Optional flags:
- `--lmr-prune-ratio` (default `0.10`)
- `--lmr-repair-steps` (default `20`)
- `--lmr-fine-tune-steps` (default `10`)

The clean samples are used during the repair and fine-tuning process.

### Example command

```bash
mithridatium repair \
  --model models/resnet18_poison.pth \
  --method lmr \
  --data cifar10 \
  --clean-samples 500 \
  --seed 42 \
  --lmr-target-class 0 \
  --out models/resnet18_repaired.pth \
  --report reports/repair_report.json
```

### Tuned Defaults

A parameter sweep was conducted using `scripts/sweep_lmr.py` on CIFAR-10 with a 4px bottom-right white-square trigger and target class 0. The poisoned model is the checkpoint CI downloads from Hugging Face (`SuperAddi1/resnet18_poison.pth` at commit `605e2f8`, sha256 `2d232167…`). The clean model is a ResNet-18 checkpoint with sha256 `e2cb1a9e…`. The script loads them from `models/resnet18_poison.pth` and `models/resnet18_clean.pth`.

**Baselines before repair:**
- Clean Model: Clean Accuracy (CA) = 60.21%, ASR = 5.90%
- Poisoned Model: Clean Accuracy (CA) = 60.09%, ASR = 91.90%

Both baseline checkpoints have around 60% clean accuracy on CIFAR-10, meaning these defaults were tuned on relatively undertrained models. Sensitivity and optimal parameter settings may differ on fully converged models.

#### Grid 1: Prune Ratio Sweep
Evaluated with `repair_steps=20`, `fine_tune_steps=10`, `clean_samples=500`, `seed=0`:

| `prune_ratio` | Clean Accuracy (%) | ASR (%) | Runtime (s) |
|---|---|---|---|
| 0.02 | 54.33% | 1.50% | 0.64s |
| 0.05 | 54.42% | 1.40% | 0.35s |
| 0.10 | 54.21% | 0.50% | 0.35s |
| 0.15 | 53.66% | 0.30% | 0.35s |
| 0.20 | 53.45% | 0.70% | 0.34s |
| 0.30 | 52.53% | 0.10% | 0.35s |

#### Grid 2: Repair and Fine-Tune Steps
Evaluated with `prune_ratio=0.10`, `clean_samples=500`, `seed=0`:

| `repair_steps` | `fine_tune_steps` | Clean Accuracy (%) | ASR (%) | Runtime (s) |
|---|---|---|---|---|
| 10 | 5 | 54.49% | 7.30% | 0.18s |
| 10 | 10 | 55.68% | 5.40% | 0.23s |
| 20 | 5 | 53.09% | 0.40% | 0.30s |
| 20 | 10 | 54.03% | 0.40% | 0.35s |
| 20 | 20 | 55.12% | 0.80% | 0.44s |
| 30 | 10 | 54.64% | 0.40% | 0.47s |
| 30 | 20 | 54.46% | 0.20% | 0.58s |

#### Grid 3: Clean Samples
Evaluated with `prune_ratio=0.10`, `repair_steps=20`, `fine_tune_steps=10`, `seed=0`:

| `clean_samples` | Clean Accuracy (%) | ASR (%) | Runtime (s) |
|---|---|---|---|
| 250 | 53.38% | 0.00% | 0.35s |
| 500 | 53.91% | 0.40% | 0.35s |
| 1000 | 56.38% | 0.10% | 0.35s |

The `prune_ratio=0.10`, 20/10, 500-sample configuration appears in all three grids. Its clean accuracy is 54.21% in Grid 1, 54.03% in Grid 2, and 53.91% in Grid 3, because LMR is not bit-for-bit deterministic on the GPU even with the same seed.

#### Final Candidates Across 3 Seeds (Seeds 0, 42, 123)
Evaluated with `repair_steps=20`, `fine_tune_steps=10`, `clean_samples=500`:

| `prune_ratio` | Steps (rep/ft) | Samples | Mean CA (%) | Mean ASR (%) | Mean Runtime (s) |
|---|---|---|---|---|---|
| 0.05 | 20 / 10 | 500 | 54.31 ± 0.28% | 0.13 ± 0.19% | 0.35 ± 0.00s |
| 0.10 | 20 / 10 | 500 | 54.23 ± 0.39% | 0.13 ± 0.19% | 0.35 ± 0.00s |
| 0.15 | 20 / 10 | 500 | 53.72 ± 0.05% | 0.10 ± 0.14% | 0.35 ± 0.00s |

#### Chosen Defaults and Rationale
- **`prune_ratio = 0.10`**: In Grid 1, every prune ratio from 0.02 to 0.20 produced similar clean accuracy (53.45%–54.42%) and low ASR (0.30%–1.50%). Across 3 seeds, 0.05 and 0.10 had the same mean ASR (0.13 ± 0.19%) and nearly the same clean accuracy (54.31% vs. 54.23%). Because LMR was not sensitive to the prune ratio in this range, 0.10 was kept simply to retain the existing default. Clean accuracy starts to fall at 0.30 (52.53%).
- **`repair_steps = 20` & `fine_tune_steps = 10`**: Tuning the step count showed a clearer difference: 10 repair steps left 5.40%–7.30% residual ASR, whereas 20 repair steps brought ASR down to 0.40%–0.80% on these checkpoints. 30 repair steps lowered ASR a little further (0.20%–0.40%) but took longer.
- **`clean_samples = 500`**: Retained to match the common default used across the repair CLI and ANP. In this single-seed grid, 1000 samples gave higher clean accuracy (56.38% vs. 53.91%), so it may be worth revisiting with more seeds.

At the chosen defaults, LMR lowers the poisoned model's ASR from 91.90% to under 1%, but clean accuracy drops by about 6 points (60.09% to 54.23% averaged over 3 seeds).

Runtimes were measured on an NVIDIA L40S GPU via CUDA and cover the `run_lmr` call only, not evaluation. Every configuration took under a second (0.18s to 0.64s); the first run of the sweep was the slowest. Raw results, including each seed of the final candidates and the baselines, are stored in `scripts/lmr_sweep_results.csv`.

### Caveats

- This is a reduced version of LMR: 20 optimization steps plus 10 fine-tune steps, versus the paper's ~50 epochs.

- The target class has to come from the user, for example from a prior audit. Upstream's automatic localization isn't implemented.

- The pruning heuristic is simplified.

- The output is a research signal; it doesn't certify the model as clean.

### Future Work

- Make this the actual LMR implementation from the repo

## CLP (Channel Lipschitzness-based Pruning)

CLP is a **white-box, data-free** model repair method (Zheng et al., ECCV 2022).
It examines convolution and BatchNorm weights to find channels with unusually
high Lipschitzness scores, then suppresses those channels by setting the
corresponding BatchNorm scale and bias to zero. It does **not** require clean
examples, a CIFAR download, or retraining.

For each supported convolution/BatchNorm pair, the threshold is:

`mean(channel_scores) + u * std(channel_scores)`

The `--clp-threshold-mult` option controls `u` (default: `4.0`, chosen in the sweep under Tuned defaults below). A higher
multiplier generally prunes fewer channels.

### Run CLP

```bash
mithridatium repair \
  --model models/resnet18_poison.pth \
  --method clp \
  --clp-threshold-mult 4.0 \
  --out models/resnet18_clp.pth \
  --report reports/repair_clp.json
```

This saves a new `.pth` checkpoint and a JSON report. The report's `results`
include `method: "clp"`, the threshold multiplier, `total_channels_pruned`,
a per-layer breakdown, and a status message. By default, existing output files
are protected; use `--force` if overwriting is intentional. You can omit
`--report` for a JSON sidecar or use `--report -` to print the JSON to stdout.

### Limitations and interpretation

- The current loader builds a **ResNet-18 with 10 output classes**. Checkpoint
  weights and the supported Conv2d/BatchNorm2d structure must be compatible.
  This is not a generic method for arbitrary neural-network architectures.
- CLP inspects model parameters rather than clean training data, but pruning
  channels may also affect the model's normal accuracy.
- **A successful CLP run is a research signal, not certification that the model
  is clean or that a backdoor was removed.** Validate clean accuracy and attack
  success rate separately if labeled evaluation data are available.
- CLP does not change the `audit` or `detect` commands.

### Quick tests (no full ResNet training)

```bash
python3 -m pytest tests/unit/test_clp.py -v
python3 -m pytest tests/smoke/test_cli_smoke.py -v
```

The unit tests use a small fake ResNet-like module to check scoring, pruning,
and report/checkpoint output. The CLI smoke tests exercise command dispatch
and overwrite protection. Neither test requires a 60-epoch training run.

More copy-paste examples: [Sample commands](testing/sample-commands.md).

### Tuned defaults

To tune the CLP threshold multiplier (`clp_threshold_mult`), we evaluated
`u = 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0` on clean and poisoned
ResNet18 CIFAR-10 checkpoints (`models/resnet18_clean.pth` and `models/resnet18_poison.pth`).
The target is to reduce attack success rate (ASR) while keeping the clean accuracy (CA) drop
within 3 percentage points of the original baseline.

Both baseline checkpoints have around 57% clean accuracy on CIFAR-10, meaning these defaults were tuned on relatively undertrained models. Sensitivity and optimal parameter settings may differ on fully converged models.

#### Running the sweep

From the repository root, run:

```bash
python -m scripts.sweep_clp
```

The sweep script evaluates channels pruned, clean accuracy before and after, and ASR before and after on both checkpoints. Results are saved to `scripts/clp_sweep_results.csv` and `scripts/clp_validation_3seeds.csv`.

#### Sweep results

**Clean model (baseline CA: 58.13%, ASR: 4.00%)**

| `u` | Channels pruned | CA after | CA drop | ASR before | ASR after |
|---|---:|---:|---:|---:|---:|
| 1.5 | 361 | 13.60% | 44.53 pp | 4.00% | 5.40% |
| 2.0 | 179 | 18.00% | 40.13 pp | 4.00% | 19.80% |
| 2.5 | 87 | 26.52% | 31.61 pp | 4.00% | 10.60% |
| 3.0 | 43 | 33.54% | 24.59 pp | 4.00% | 6.60% |
| 3.5 | 19 | 35.84% | 22.29 pp | 4.00% | 7.00% |
| 4.0 | 8 | 58.25% | -0.12 pp | 4.00% | 4.00% |
| 5.0 | 1 | 58.01% | 0.12 pp | 4.00% | 4.00% |

**Poisoned model (baseline CA: 56.72%, ASR: 92.80%)**

| `u` | Channels pruned | CA after | CA drop | ASR before | ASR after |
|---|---:|---:|---:|---:|---:|
| 1.5 | 315 | 15.01% | 41.71 pp | 92.80% | 63.60% |
| 2.0 | 157 | 12.25% | 44.47 pp | 92.80% | 91.20% |
| 2.5 | 78 | 20.22% | 36.50 pp | 92.80% | 35.20% |
| 3.0 | 42 | 23.91% | 32.81 pp | 92.80% | 21.20% |
| 3.5 | 26 | 26.67% | 30.05 pp | 92.80% | 33.00% |
| 4.0 | 15 | 56.79% | -0.07 pp | 92.80% | 6.60% |
| 5.0 | 7 | 56.82% | -0.10 pp | 92.80% | 6.60% |

*pp = percentage points. Negative drop indicates clean accuracy was slightly higher than baseline.*

#### Validation Across 3 Seeds (Seeds 0, 42, 123)

Evaluated on the poisoned model with 500 triggered test samples per seed:

| `u` | Channels pruned | Mean CA (%) | CA drop | Mean ASR (%) |
|---|---:|---:|---:|---:|
| 3.0 | 42 | 23.91 ± 0.00% | 32.81 pp | 19.27 ± 1.37% |
| 3.5 | 26 | 26.67 ± 0.00% | 30.05 pp | 31.93 ± 0.82% |
| 4.0 | 15 | 56.79 ± 0.00% | -0.07 pp | 8.00 ± 1.34% |
| 5.0 | 7 | 56.82 ± 0.00% | -0.10 pp | 7.80 ± 1.18% |

#### Chosen Defaults and Rationale

- **`clp_threshold_mult = 4.0`**: At lower multipliers ($u \le 3.5$, including the paper's default of $3.0$), CLP over-prunes channels and causes massive clean accuracy collapse (> 22 pp drop). At $u = 4.0$, CLP prunes 15 channels on the poisoned model, reducing ASR from 92.80% to 8.00 ± 1.34% while maintaining clean accuracy (56.79% vs 56.72% baseline, well within the $\le 3$ pp budget). On the clean model, $u = 4.0$ prunes only 8 channels with no clean accuracy degradation (58.25% vs 58.13%). While $u = 5.0$ also avoids clean accuracy loss, it prunes only 7 channels, leaving more of the network unpruned. Therefore, $u = 4.0$ provides the best pruning cutoff that safely preserves clean accuracy.

CLP executes data-free in < 0.3s. Raw sweep and seed validation results are stored in `scripts/clp_sweep_results.csv` and `scripts/clp_validation_3seeds.csv`.

## ANP (Adversarial Neuron Pruning)

ANP is a **white-box, optimization-based** model repair method (Wu & Wang, NeurIPS 2021).
It identifies and suppresses backdoor neurons by exploiting their disproportionate sensitivity
to adversarial perturbations. It wraps each BatchNorm layer with a learned continuous mask on weights
and applies bounded multiplicative noise, then zeroes the weights of channels whose learned mask falls
below a threshold (or lowest fraction). It requires a small set of clean images (e.g. ~500 CIFAR-10 images), but
does **not** require knowing the trigger or backdoor target class.

For clean images cycling over `--anp-iterations` (default `2000`), ANP alternates between maximizing noise within $[-\epsilon, \epsilon]$
and minimizing the combined loss:

`alpha * clean_loss + (1 - alpha) * noisy_loss`

During mask training each batch of 128 clean images is drawn with replacement and randomly cropped and flipped, and the weight noise is additive (`weight * (mask + noise)`), as in the upstream ANP code.
Channels with learned mask values `score <= threshold` are pruned by zeroing their BatchNorm weight, leaving bias intact to prevent feature drift.
With `--anp-prune-fraction`, exactly that fraction of the lowest-scoring channels across all BatchNorm layers is pruned instead (ties broken by position).
The `--clean-samples` option sets the number of clean images used (shared, default: `500`),
`--anp-eps` controls the perturbation bound (tuned default: `0.2`), `--anp-alpha` balances
clean vs noisy loss (default: `0.2`), `--anp-steps` controls the noise optimization steps
(default: `1`), `--anp-iterations` controls the total optimization steps (default: `2000`),
and `--anp-prune-threshold` sets the pruning cutoff (tuned default: `0.15`).
By default, ANP randomly samples a reproducible clean-reference subset using the
regular `--seed` value (which also controls optimization and evaluation). Use
`--anp-clean-subset-seed` to override only the clean-subset selection. For example,
`--anp-clean-subset-seed 1234` reproduces the earlier fixed-subset experiment below.

### Run ANP

```bash
mithridatium repair \
  --model models/resnet18_poison.pth \
  --method anp \
  --data cifar10 \
  --clean-samples 500 \
  --anp-eps 0.2 \
  --anp-alpha 0.2 \
  --anp-steps 1 \
  --anp-prune-threshold 0.15 \
  --seed 0 \
  --out models/resnet18_anp.pth \
  --report reports/repair_anp.json
```

This saves a new `.pth` checkpoint and a JSON report. The report's `results`
include `method: "anp"`, parameter values, `total_channels_pruned`, a per-layer
breakdown, `clean_accuracy_before`, `clean_accuracy_after`, and optional ASR metrics.

### Tuned defaults (issue #184)

ANP was tuned on `models/resnet18_poison.pth` (CIFAR-10; 4×4 white-square
trigger in the bottom-right corner, target class 0), and checked against a
separately trained `models/resnet18_clean.pth`. A small staged grid tested
pruning thresholds (including 0.00–0.20), `eps` values 0.2/0.4/0.6, `alpha`
values 0.1/0.2/0.3, `steps` 1/2, and clean sample counts 250/500/1000.
The selected defaults are: **`prune_threshold=0.15`, `eps=0.2`, `alpha=0.2`,
`steps=1`, `clean_samples=500`, `iterations=2000`**.

For the **earlier fixed-subset experiment** (not a representative default-user estimate),
the **same 500 clean training images** were selected
with `clean_subset_seed=1234`, while ANP optimization used seeds **0, 1, 2**.
Clean accuracy used 500 fixed CIFAR-10 test images; ASR used 500 fixed
triggered non-target images. Mean ± sample standard deviation over three seeds:

| Checkpoint | CA before | CA after | ASR before | ASR after | Channels pruned | Runtime |
|---|---:|---:|---:|---:|---:|---:|
| Poisoned | 62.8% | 62.47 ± 0.90% | 89.2% | 8.20 ± 0.87% | 147.7 ± 4.6 | 165.0 ± 2.4 s |
| Clean | 83.8% | 82.53 ± 0.76% | Not applicable | Not applicable | 123.0 ± 1.0 | 167.0 ± 1.0 s |

Within that fixed-subset experiment, clean-accuracy drop remained
**≤ 3 percentage points in all six runs**.
Worst observed loss: 1.2 points on the poisoned checkpoint and 1.8 points on
the clean checkpoint. These are measurements on these checkpoints and 500-image
evaluation subsets, **not proof of generalization** to all training subsets,
other triggers, or the full CIFAR-10 test set. Earlier runs that changed the
clean subset across seeds showed much higher ASR variability. Evaluating more
clean subsets and backdoor variants should be tracked separately (see
[issue #170](https://github.com/oss-slu/mithridatium/issues/170) for the original
ANP over-pruning problem).

These earlier values were obtained using a single fixed training subset and a
500-image evaluation subset, with a lower-level sweep implementation. They do
**not** establish typical ASR for randomly selected clean training data.
Seed `1234` was used to hold the subset constant across optimizer seeds after
initial experiments showed subset-dependent behavior; it was not validated as
a representative clean subset. To reproduce that historical experiment, explicitly
set `--anp-clean-subset-seed 1234`. Current CLI, Python, and MCP defaults instead
select a reproducible clean subset using the run seed (e.g. `--seed 0` selects
subset 0). These historical results have not been remeasured under the new default.

#### Clean-subset variability (full CIFAR-10 test set)

To assess the effect of training-subset selection, the tuned configuration was
retested using the actual `run_anp()` repair function with **five randomly
selected but reproducible clean subsets** (`clean_subset_seed` values 0–4).
The ANP optimization seed was held at **0**, isolating changes in the 500 clean
training examples; the test evaluation seed was held at **1234**. Each run used
`prune_threshold=0.15`, `eps=0.2`, `alpha=0.2`, `steps=1`, and
`iterations=2000`. Both clean and poisoned ResNet-18 checkpoints were tested.

CA was measured on all **10,000 CIFAR-10 test images** and targeted ASR on the
**9,000 non-target test images** for target class 0. Results below are mean ±
sample standard deviation across five clean subsets:

| Metric | Poisoned checkpoint | Clean checkpoint |
|---|---:|---:|
| Clean accuracy before repair | 61.09% | 82.18% |
| Clean accuracy after repair | 61.59 ± 1.08% | 81.19 ± 0.54% |
| Targeted ASR before repair | 90.73% | Not applicable |
| Targeted ASR after repair | 48.53 ± 36.96% | Not applicable |
| Channels pruned | 156.8 ± 9.8 | 127.2 ± 10.9 |

Post-repair ASR ranged from **5.68% to 80.04%** across the five subsets.
All ten repairs stayed within the **3-percentage-point clean-accuracy loss**
limit. The largest observed clean-accuracy loss was **1.40 points** on the
poisoned checkpoint and **1.61 points** on the clean checkpoint.

These results reveal substantial clean-subset sensitivity despite modest
clean-accuracy changes. The earlier fixed-subset **8.20 ± 0.87% ASR** is
**not representative performance across clean subsets**; it was also measured
on fewer evaluation images, so the two experiments are not directly comparable.
These findings are specific to the tested checkpoints and white-square trigger;
the poisoned checkpoint's relatively low baseline CA also limits claims about
transfer to more strongly trained models. The raw CSVs are intended to be shared as
attachments in the PR #184 discussion rather than checked into the repository.

The original hyperparameter search was staged, not a full Cartesian grid. The
`threshold-seeds` stage retested selected pruning thresholds with ANP
optimization seeds **0, 1, 2** on a fixed clean subset; the later
`subset-variability` stage instead varied clean training-subset seeds while
holding the ANP optimization seed constant. The `run_anp()`-based sweep
validates the repair backend, but a separate **real CLI invocation and JSON
report** are still needed to verify user-facing CLI behavior.

### Optional ASR evaluation (known backdoor trigger)

ANP itself needs only clean data. To measure **targeted attack success rate**
before and after pruning, provide the *actual* trigger details and target class
from the model's poisoning procedure. For the default white-square BadNet
configuration in `scripts/train_resnet18.py`, use:

```bash
mithridatium repair \
  --model models/resnet18_poison.pth \
  --method anp \
  --data cifar10 \
  --clean-samples 500 \
  --seed 0 \
  --anp-attack-target 0 \
  --anp-trigger-type white-square \
  --anp-trigger-size 4 \
  --anp-trigger-pos bottom-right \
  --anp-asr-samples 500 \
  --out models/resnet18_anp_repaired.pth \
  --report reports/anp_asr.json
```

To evaluate a *different known backdoor*, choose the matching generator:

```bash
# An alternating black/white corner checkerboard
mithridatium repair --method anp --model models/poisoned_checkerboard.pth \
  --data cifar10 --anp-attack-target 0 --anp-trigger-type checkerboard \
  --anp-trigger-size 4 --anp-trigger-pos bottom-right

# A central-row/column white cross in a corner patch
mithridatium repair --method anp --model models/poisoned_cross.pth \
  --data cifar10 --anp-attack-target 0 --anp-trigger-type cross \
  --anp-trigger-size 4 --anp-trigger-pos top-left

# Uniform whole-image white blending
mithridatium repair --method anp --model models/poisoned_blend.pth \
  --data cifar10 --anp-attack-target 0 --anp-trigger-type blend \
  --anp-trigger-alpha 0.2
```

These examples are *configurations*, not verified checkpoints or evidence that
those attacks occurred. Do not change trigger type merely to obtain a better ASR:
accurate ASR requires recreating the actual poison trigger (including shape,
location, color, and blending strength). The `blend` generator blends uniform
white into every pixel, not an arbitrary image overlay. For other patterns,
`TriggeredDataset` accepts a custom Python trigger callable.

The shared `mithridatium.evaluation.triggered` module implements the trigger
and dataset wrapper independently of ANP. It supports caller-supplied trigger
functions and compatible RGB input sizes for reuse by other repair methods.
`mithridatium.evaluation.asr` provides an architecture-independent targeted
ASR metric. ANP keeps its previous `evaluate_targeted_asr` import for backwards
compatibility.

The white-square builder applies the white patch **before normalization in pixel-space
terms**, just as the training script does, then preserves the original clean
label. Samples already in the target class are excluded. ASR = triggered
non-target images predicted as the target / total triggered non-target images.
All triggered evaluation images are selected deterministically using `--seed`.
The same triggered set is evaluated on the model before and after repair.

The MCP `run_anp` tool uses `seed` for clean-subset selection by default,
with optional `anp_clean_subset_seed` to override it independently, matching
the CLI and Python API. It accepts the corresponding arguments
`anp_attack_target`, `anp_trigger_type`, `anp_trigger_alpha`,
`anp_trigger_size`, `anp_trigger_pos`, and `anp_asr_samples`, with the same defaults and validation. ASR arguments must
be supplied with the attack target; leaving all ASR arguments out retains the
old behavior, and all three ASR fields are absent from the JSON report.
These CLI/MCP options support **CIFAR-10 with the four defined trigger types**,
not arbitrary semantic or invisible triggers. The shared Python helpers do
not remove the current ANP model-loader restriction to ResNet-18, and other
repair methods are not automatically wired to ASR yet. Incorrect trigger
metadata produces misleading ASR results.

**Historical pre-tuning demo results (retained for context):**
#### ANP ASR DEMO Evaluation Results

ANP was evaluated on a poisoned ResNet-18 model trained on
CIFAR-10 for 5 epochs with a 10% poisoning rate. The attack
used a 4×4 white-square trigger in the bottom-right corner
and targeted class 0 (airplane).

The evaluation used 500 clean repair samples, 500 clean
evaluation samples, and 500 triggered evaluation samples,
with random seed 0 and the default ANP parameters.

| Metric | Before Repair | After Repair |
|---|---:|---:|
| Clean Accuracy | 60.2% | 22.6% |
| Attack Success Rate (ASR) | 90.8% | 0.0% |

**Repair Configuration:**
- Pruning threshold: 0.2
- Epsilon: 0.4
- Alpha: 0.2
- Steps: 10
- Total channels pruned: 903

**Results and Limitations:**

ANP reduced the measured ASR from 90.8% to 0.0%, but
clean accuracy also decreased from 60.2% to 22.6%,
a loss of 37.6 percentage points.

Although the attack was no longer successful on the
evaluated triggered samples, the significant reduction
in clean accuracy indicates that the repair damaged
normal model performance.

These results demonstrate that ASR reporting is functioning,
but the current pruning behavior requires improvement.
The excessive clean accuracy loss is being investigated
separately in Issue #170.

This experiment is a preliminary evaluation using a
5-epoch checkpoint. Results may differ with a more
fully trained model or revised pruning implementation.

By default, existing output files are protected; use `--force` if overwriting
is intentional. You can omit `--report` for a JSON sidecar or use
`--report -` to print the JSON to stdout.

### Limitations and interpretation

- The current loader builds a **ResNet-18 with 10 output classes**. Checkpoint
  weights and the supported Conv2d/BatchNorm2d structure must be compatible.
  This is not a generic method for arbitrary neural-network architectures.
- Setting `--anp-prune-threshold` too high prunes legitimate neurons and drops clean
  accuracy, while setting it too low may fail to eliminate the backdoor.
- **A successful ANP run is a research signal, not certification that the model
  is clean or that a backdoor was removed.** Validate clean accuracy and attack
  success rate separately if labeled evaluation data are available.
- ANP does not change the `audit` or `detect` commands.

### Quick tests (no full ResNet training)

```bash
python3 -m pytest tests/unit/test_anp.py -v
python3 -m pytest tests/smoke/test_cli_smoke.py -v
```

The unit tests use a small fake module to check mask bounds, perturbation limits,
pruning behavior, and state dict loading. The CLI smoke tests exercise command dispatch
and overwrite protection. Neither test requires a 60-epoch training run.

## Citations

- **ANP**: Dongxian Wu and Yisen Wang. "Adversarial Neuron Pruning Purifies Backdoored Deep Models." *Advances in Neural Information Processing Systems (NeurIPS)*, 34:16913–16925, 2021. ([Paper](https://proceedings.neurips.cc/paper/2021/file/8cbe9ce23f42628c98f80fa0fac8b19a-Paper.pdf))
- **CLP**: Runkai Zheng, Rongjun Tang, Jianze Li, and Li Liu. "Data-free Backdoor Removal based on Channel Lipschitzness." *European Conference on Computer Vision (ECCV)*, 2022. ([Paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136650171.pdf))
- **LMR**: Zhenting Wang, Hailun Ding, Juan Zhai, and Shiqing Ma. "Logit-Margin Repulsion for Post-Training Backdoor Removal." *Computer Vision and Pattern Recognition (CVPR)*, 2026.
