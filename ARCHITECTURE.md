# Architecture

How the code is put together and why. For what the project is about, start with the [README](README.md).

```
new scenario ──► features for each (scenario, past run) pair ──► predictor ──► gate (λ, α) ──► warm start | fresh
library runs ──┘      tiers a, b, c (and d for the probe)       utility, harm   │
                                                                                 ▼
                                   DE/rand/1/bin on EPANET 2.2, the same budget B for every method
```

Only the predictor and the gate are learned. The simulator, the optimiser and the transfer action are fixed, so any
difference we see between methods comes from the decision and not from a changed search.

## Design choices that matter

* **One simulator, called directly.** WNTR's own simulator needs about 0.1 s per run on Net3, which would make the
  campaign too slow. We call the EPANET toolkit through `ctypes` and run the 24-hour loop in a compiled numba kernel
  (about 3.6 ms per run on Net3). The two give the same pressures to within 1e-5 m, and a test checks that.
* **Every run uses exactly B evaluations.** The `Evaluator` counts calls and the code asserts the count at the end.
* **Common random numbers.** Each (target, repeat) gets one `SeedSequence` that is split into three streams: the random
  part of the initial population, the DE draws, and the noise used when injecting elites. Fresh and warm runs of the
  same repeat therefore differ only by the injected solutions. There is no global random state anywhere.
* **Runs are jobs.** Each library run, reference evaluation, (target, repeat) and baseline run is one job that writes one
  file atomically, so a campaign can be killed and resumed.
* **Four disjoint scenario sets** (library, train, calibration, test). Sources always come from the library. An
  automated audit checks the split, and a label-permutation test checks that features do not leak the answer. The test
  targets are read once.

## Package `src/tle`

| Module | What it does |
|---|---|
| `hydraulics/epanet.py` | `ctypes` binding to the EPANET 2.2 toolkit that ships with WNTR |
| `hydraulics/kernel.py` | numba-compiled 24-hour loop that calls the toolkit through function pointers |
| `hydraulics/network_prep.py` | builds `net3_prv.inp` (two PRV zones) and `ltown_prv.inp`; network constants |
| `hydraulics/scenario.py` | `Scenario`: leak node and area, demand, peak shape, tank level, layout edit, goal |
| `hydraulics/simulator.py` | applies a scenario, turns a decision vector into pump and valve controls, computes J and its terms |
| `hydraulics/weights.py` | rule that sets the weights of the four objective terms |
| `de/optimizer.py` | `Evaluator` (budget, archive, best-so-far) and DE/rand/1/bin |
| `de/ga.py` | real-coded genetic algorithm (SBX, polynomial mutation) for the optimiser-robustness check |
| `de/transfer.py` | picks distinct elites of a source run and injects them into the initial population |
| `de/jobs.py` | library, reference and paired-run jobs and the resumable job runner |
| `de/records.py` | hydraulic signature and run summary |
| `scenarios/` | scenario space, Sobol sampling, splits, source–target distance, pair manifest; goal and layout shifts |
| `analysis/labels.py` | utility, harm, anytime utility, evaluations to target, transfer gain |
| `analysis/tables.py` | job files to Parquet tables (runs, generations, curves, pairs) |
| `analysis/policies.py`, `stats.py` | per-target outcome of each policy; Wilcoxon with Holm, Friedman, effect sizes, bootstrap intervals |
| `analysis/quality.py`, `dictionary.py`, `bootstrap.py` | dataset quality report, data dictionary, bootstrap helpers |
| `features/` | feature tiers a–d (`tiers.py`), the assembled table (`build.py`), and tier e, the source elites evaluated in the target (`elite_eval.py`) |
| `models/predictors.py` | LightGBM and linear utility quantile models, calibrated harm classifier |
| `models/ablation.py` | the M0–M6 feature-tier comparison, grouped cross-validation, order test, leakage audit |
| `models/gate.py` | Learn-then-Test threshold, decision rule, offline evaluation, random re-splits |
| `models/policy.py`, `fit.py` | repeat-level outcomes and probe mode; fit-and-predict helper |
| `baselines/` | SEETO-style, BCKT-style and PMTO-style run-based baselines |
| `v2/monitor.py` | trajectory monitoring (continue or abort a warm run), evaluated exactly from logged runs |
| `v2/shift.py` | shift-aware gate: domain classifier, density-ratio weights, effective sample size |

## Scripts

`scripts/` has one script per step, all seeded and resumable. The order is `calibrate_weights`, `make_scenarios`,
`tune_de`, `pilot`, `run_campaign`, `build_tables`, `phase4_models`, `phase5_gate`, `phase6_baselines`, then the shift
and held-out experiments (`make_shift_scenarios`, `e4_prepare`, a campaign, `phase7_shift`, `phase7_e4`),
`sensitivity` and `phase8_report`. The extensions add `ga_check`, `v2_analysis`, `e4_extend`, `elite_features`,
`harm_diagnostics`, `ltown_gate` and `v2_report`. `reproduce.py` runs the main sequence. `paper_figures.py` redraws the
paper's figures from the result files.

## Data flow and storage

* `data/networks/` holds the edited `.inp` files with metadata (edits, zones, hashes). `data/scenarios/` holds scenario
  tables and split and pair manifests with SHA-256 hashes. Both are committed.
* `results/<experiment>/jobs/` holds the raw job files. They are not committed and the scripts regenerate them.
* `results/<experiment>/tables/*.parquet` holds runs, generations, curves, pairs, features and probe tables. Every row
  carries `git_commit`, `config_hash`, the seed spawn key and the WNTR and EPANET versions.
* `results/<experiment>/phase*/` holds the analysis outputs (CSV and JSON, committed). `figures/` holds generated
  figures and `RESULTS.md` is generated from the result files.

## Checks built in

* Every method's run is asserted to use exactly B evaluations.
* Fresh and warm runs share their random numbers, as described above.
* The split audit and the label-permutation audit run as part of the table build and the model phase.
* A re-run of 700 randomly chosen runs after later code changes reproduced every best-so-far curve exactly.
