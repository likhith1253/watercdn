# WaterDNA (TLE-WDN): Should this past run be reused?

**Risk-controlled transfer decisions for recurring leak and pressure management in water distribution networks**
(research track *Trajectory Learning Evolution*, TLE)

* Results: **[RESULTS.md](RESULTS.md)** (generated from the result files) · figures in `figures/`
* Paper draft for arXiv: [paper/arxiv/](paper/arxiv/) (LaTeX source, figures, references). The manuscript is prepared
  for conference submission; it has not been submitted or accepted anywhere.
* Plan and status: [PROJECT_PLAN.md](PROJECT_PLAN.md) · [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) ·
  [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) · [ARCHITECTURE.md](ARCHITECTURE.md)
* Frozen settings: [docs/preregistration.md](docs/preregistration.md) · decisions: [docs/decisions.md](docs/decisions.md)
* Baselines and how we adapted them: [docs/baselines.md](docs/baselines.md) · reading notes: `docs/reading/`
* Data dictionary: [docs/data_dictionary.md](docs/data_dictionary.md) · timing: [docs/timing.md](docs/timing.md)

## The project in plain words

A water network loses a lot of water through leaks, and the amount that leaks out depends on pressure: the higher the
pressure at the break, the more water escapes. Operators can bring the pressure down by slowing the pumps and by
turning down pressure-reducing valves (PRVs). They cannot turn it down too far, because customers still need enough
pressure at their taps, and pumps cost more to run at the expensive time of day.

So after a leak is found, someone has to pick pump speeds and valve settings for the next 24 hours. We do it with a
computer search. A hydraulic simulator (EPANET) answers "if I use these settings, how much water leaks, what does the
energy cost, does anyone lose pressure?", and an optimiser tries many settings and keeps the best one. Each try is one
simulation, and a good answer takes a few hundred to a few thousand tries.

Leaks keep happening on the same network, with different sizes and in different places. Every time one is solved, the
search leaves a record behind: the settings it tried and the best ones it found. The tempting shortcut is to start
the next search from the best settings of an old one. This is called a **warm start**.

It often works very well. Sometimes it does not: the old settings are good for the old leak, but they pull the new
search toward the wrong region and it ends up worse than if it had started from scratch. This is called **negative
transfer**, and the optimiser has no way of noticing it before the budget is spent.

The question this repository tries to answer is the one an operator would ask:

> Given a new leak and a library of past runs, should I warm-start from one specific past run, or start fresh?
> And can I be told, in advance, that the tool will make the wrong call less than, say, 20% of the time?

We build the pieces to answer it:

1. A **simulator and objective** for two networks (a small one, Net3, and a larger one, L-Town).
2. A **benchmark** that measures, for thousands of (new leak, old run) pairs, whether the warm start really helped. Each
   warm run is compared with a fresh run that has the same budget and the same random numbers, so the difference is
   not luck.
3. A **predictor** that guesses that outcome before any simulation of the new leak is spent.
4. A **gate** that says "warm-start from this run" or "start fresh". Its threshold is set on held-out cases with the
   Learn-then-Test method, which gives a statistical guarantee on the share of harmful warm starts it lets through.
5. **Baselines** from recent transfer-optimisation papers (SEETO, BCKT, PMTO, re-implemented by us), and tests of what
   happens when the leak goal, the pipe layout, the network or the optimiser changes.

### What we found

* The benefit of a named warm start can be predicted: rank correlation 0.58 with the measured benefit (0.67 if we
  spend eight simulations probing the old solutions first). The usual rule "pick the most similar past case" scores
  0.05, which is essentially nothing.
* On Net3, with the gate, 39 of 40 test leaks were warm-started, none of them harmfully, and the result captured 87.5%
  of what a perfect hindsight choice would have gained. The guarantee held in every one of 200 random re-splits for
  α ≥ 0.10. In honesty, warm starts almost always help on Net3, so a simple similarity rule does nearly as well there.
* On L-Town, about one warm start in six is harmful. The guarantee still holds, but with 70 calibration cases it
  makes the gate refuse most of the time, so most of the benefit is lost.
* If the layout changes (three closed pipes), the guarantee breaks: the frozen gate lets 23% harmful transfers through
  at a nominal 20%. A shift-aware version of the gate notices the change and refuses to transfer.
* Watching a warm run for a few generations and aborting it if it looks bad gave nothing. And swapping the optimiser
  for a genetic algorithm changes the picture a lot (harmful warm starts go from 1.7% to 13.3%), so every number here is
  specific to differential evolution.

[RESULTS.md](RESULTS.md) has the tables, and [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) lists what is solid
and what is not.

## How differential evolution is used here

Differential evolution (DE) is the optimiser. It is a short loop and needs no gradients, which suits a simulator we can
only call as a black box. It works like this.

**What it searches over.** A candidate answer is a list of 24 numbers: for each of six 4-hour windows of the day,
two pump speeds and two PRV settings (on L-Town, one pump and three PRVs). The simulator turns the list into a day of
operation and returns a single score J, where lower is better. J adds up leaked water, energy cost, a penalty for
customers below the required pressure, and a penalty for ending the day with less water in the tanks than at the start.

**The loop.** DE keeps a *population* of N = 20 candidate answers and improves them over generations:

1. Start with 20 random candidates and simulate all of them.
2. For each candidate *i* in turn, pick three other candidates *a*, *b*, *c* at random and build a **mutant**:
   `a + F · (b − c)`, with F = 0.4. The difference `b − c` is a step that already has a sensible size and direction,
   because it comes from the population itself. Components that leave the allowed range are reflected back inside.
3. **Cross** the mutant with candidate *i*: each of the 24 numbers is taken from the mutant with probability CR = 0.5
   (and at least one always is), otherwise from candidate *i*. The result is the **trial**.
4. Simulate the trial. If its score is no worse than candidate *i*'s, it takes candidate *i*'s place.
5. After all 20 candidates have had their turn, one generation has passed. Repeat.

This is the DE/rand/1/bin variant, written by us in [src/tle/de/optimizer.py](src/tle/de/optimizer.py). F = 0.4, CR = 0.5
and N = 20 came from a one-off tuning run on separate scenarios and were then frozen.

**The budget.** Every simulation is counted, and every run stops at exactly B simulations: 400 on Net3 (20
generations) and 1000 on L-Town. Equal budgets are what make comparisons fair. B was chosen by a rule fixed beforehand:
long enough that a run is close to what a much longer run would reach, short enough that a good start still matters.

**Where the warm start enters.** Only step 1 changes. Instead of 20 random candidates, 8 of them (40%) are replaced by
copies of the three best distinct solutions of the old run, lightly jittered by 3%; the remaining members stay
random. Everything after that is ordinary DE. The code is in [src/tle/de/transfer.py](src/tle/de/transfer.py).

**Why the comparison is fair.** For each new leak we run a fresh DE and a warm DE several times. Run number *r* of
both uses the same random numbers: the 12 random members that are kept are identical, and the mutation and crossover
draws are identical. The only difference is the injected solutions. The gap in the final score, divided by the usual
run-to-run spread of the fresh runs, is the **utility** of that warm start. Positive means it helped; below −0.5 we
call it **harmful**.

## Installation

Python 3.11 or newer (developed on 3.12, Windows 11). The dependencies are pure Python, and EPANET 2.2 ships inside
WNTR for Windows, Linux and macOS.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-lock.txt   # Linux/macOS: .venv/bin/python
.venv/Scripts/python -m pip install -e . --no-deps
.venv/Scripts/python -m pytest
```

`make env` and `make test` do the same where `make` exists. `requirements-lock.txt` pins every package (WNTR 1.5.0,
numba, LightGBM, scikit-learn and so on). Simulator versions change numerical results, so the lock file is part of
the experiment.

## Data

* **Net3** is the EPANET example network shipped with WNTR. `src/tle/hydraulics/network_prep.py` turns it into
  `data/networks/net3_prv.inp`: two PRV zones, controls removed, pressure-driven demand, SI units. The edited file and
  its metadata (edits, zones, hashes) are committed.
* **L-Town** (BattLeDIM, EUPL-1.2) is downloaded by `scripts/e4_prepare.py` from the BattLeDIM repository into
  `data/networks/downloads/` (not committed) and converted to `data/networks/ltown_prv.inp`.
* Scenario tables, split manifests and pair manifests (`data/scenarios/`) are generated from a recorded master seed
  and committed with their SHA-256 hashes.

## Running the study

```bash
.venv/Scripts/python scripts/reproduce.py              # everything (resumable; several hours on a laptop)
.venv/Scripts/python scripts/reproduce.py --only e1    # main benchmark and headline tables
.venv/Scripts/python scripts/reproduce.py --only report
```

Stage by stage (each script describes itself with `--help`):

| Step | Script | Output |
|---|---|---|
| objective weights (normalisation rule) | `calibrate_weights.py` | `configs/generated/*_weights.yaml` |
| scenarios, splits, pairs | `make_scenarios.py` | `data/scenarios/e1_*` |
| DE tuning and budget rule | `tune_de.py` | `configs/generated/de_tuning.yaml` |
| pilot map, k/ρ grid | `pilot.py` | `results/e1/pilot/`, `figures/f2_*` |
| library, reference and paired runs | `run_campaign.py` | `results/e1/jobs/` (not committed) |
| tables, labels, features, audit, dictionary | `build_tables.py` | `results/e1/tables/*.parquet`, `docs/data_dictionary.md` |
| tier ablation M0–M6 | `phase4_models.py` | `results/e1/phase4/`, `figures/f3_*` |
| gate, re-splits, probe mode, test evaluation | `phase5_gate.py` | `results/e1/phase5/`, `figures/f4–f6` |
| baselines B0–B7, oracle, statistics | `phase6_baselines.py` | `results/e1/phase6/`, `figures/f7_*` |
| goal and layout shift | `make_shift_scenarios.py`, `phase7_shift.py` | `results/e2/`, `results/e3/` |
| held-out network | `e4_prepare.py`, `phase7_shift.py`, `phase7_e4.py` | `results/e4/` |
| larger L-Town holdout (E4z) | `e4z_campaign.py`, `e4z_build_tables.py`, `phase7_shift.py`, `phase7_e4.py` | `configs/e4z.yaml`, `results/e4z/` |
| sensitivity, amortisation, report | `sensitivity.py`, `phase8_report.py` | `results/e1/sensitivity/`, `RESULTS.md` |
| GA check, extensions, L-Town gate | `ga_check.py`, `v2_analysis.py`, `ltown_gate.py` | `results/e1/ga_check/`, `results/v2/`, `results/e4y/gate/` |
| paper figures | `paper_figures.py` | `paper/arxiv/figures/` |

Set `TLE_JOBS` to limit the number of worker processes (default: CPUs − 1).

E4z keeps the E4y training and calibration splits and enlarges the L-Town test split from 20 to 35 targets with 15
new scenarios. To reproduce it, run `scripts/e4z_campaign.py --jobs 8`, then `scripts/e4z_build_tables.py`,
`scripts/phase7_shift.py --config configs/e4z.yaml` and `scripts/phase7_e4.py --config configs/e4z.yaml`. The campaign
resumes finished jobs if it is interrupted.

## The method in one paragraph

DE/rand/1/bin optimises the 24 decision variables of a penalised objective on a pressure-driven EPANET model with an
orifice-law leak. The transfer action injects the top-3 distinct elites of one past run, with 3% noise, into 40% of the
initial population. For every target scenario and candidate source, fresh and warm runs with common random numbers
give a signed, matched-budget utility. Gradient-boosted models trained on scenario facts, source-run trajectories and
hydraulic signatures estimate a utility lower bound and a harm probability. The gate picks the best-ranked source and
transfers only if its harm probability is below a threshold certified by Learn-then-Test on calibration targets.

## Extensions

The first round of experiments showed three failures of a decide-once, fixed-calibration gate: it cannot certify
where harm is common, it breaks under layout change, and it never reconsiders after the run starts. The extensions
([docs/v2_plan.md](docs/v2_plan.md)) respond to each:

* **trajectory monitoring** (`src/tle/v2/monitor.py`): continue or abort a warm start after a few generations. This did
  not help and is reported as a negative result;
* **shift-aware gate** (`src/tle/v2/shift.py`): density-ratio-weighted calibration whose effective sample size
  collapses, and the gate abstains, when new cases do not resemble the calibration cases;
* **pooled cross-network learning** (Net3 plus L-Town);
* an optimiser-robustness check with a genetic algorithm (`scripts/ga_check.py`), and 100 extra L-Town targets
  (`configs/e4x.yaml`, `configs/e4y.yaml`).

```bash
.venv/Scripts/python scripts/v2_analysis.py monitor --config configs/e4x.yaml
.venv/Scripts/python scripts/v2_analysis.py shift
.venv/Scripts/python scripts/v2_analysis.py pooled
```

## Repository layout

```
configs/            experiment configs (E1-E4) and generated frozen values
data/networks/      edited .inp files and metadata
data/scenarios/     scenario tables, split and pair manifests (with hashes)
docs/               pre-registration, decisions, baselines, reading notes, data dictionary, timing
src/tle/            the package: hydraulics, de, scenarios, features, models, baselines, analysis, v2
scripts/            one script per step; reproduce.py runs them all
results/            analysis outputs (CSV/JSON); raw job files and Parquet tables are regenerated
figures/            generated figures
paper/arxiv/        the paper draft (LaTeX), its figures and references
tests/              unit tests and sanity checks
```

## Limits

The full list is in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md). The ones to keep in mind: two benchmark
networks, one optimiser (DE), a guarantee that depends on new cases resembling the calibration cases, baselines that are
our re-implementations and not the original authors' code, and simulations so cheap (milliseconds) that savings are
counted in evaluations and not in hours.

## Calibrating the L-Town model on real measurements

L-Town is a real town, and BattLeDIM published its historical pressure and flow measurements. The plan for checking
our EPANET model of it against those measurements is in [docs/battledim_calibration.md](docs/battledim_calibration.md).
It keeps the source data out of Git, splits the data into a calibration period and a later validation period, checks
the nominal model before any tuning, and keeps model-based evaluation separate from real operation. Running
`python scripts/calibrate_battledim.py` downloads and checksums the public files, fits the nominal-model calibration,
and regenerates the held-out report and the calibrated EPANET input under `results/battledim_calibration/`.

## Licence

Code: MIT (see `LICENSE`). L-Town derived files: EUPL-1.2 (BattLeDIM). Net3: public domain (EPANET examples).
