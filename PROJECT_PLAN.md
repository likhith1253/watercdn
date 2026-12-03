# Project plan

The plan follows the project build guide (*TLE-WDN: risk-controlled transfer decisions, build guide v1.0*, 7 Nov 2026),
phases 0 to 9. The project is one research track and not several papers. The three base papers (SEETO, BCKT, PMTO)
give the competing answers to "how should a past run be reused", and they became baselines B2, B3 and B4. Reading notes
are in `docs/reading/`.

## Research questions and where the evidence comes from

| RQ | Question | Evidence |
|---|---|---|
| RQ1 | Can the signed utility of a named warm start be predicted, and do trajectory and hydraulic features beat scenario parameters and similarity? | `scripts/phase4_models.py` (table T3, figure F3) |
| RQ2 | Does the calibrated gate keep harm below α on new scenarios, and how far does that survive a layout change? | `phase5_gate.py` (F4, F5), `phase7_shift.py` (E2, E3, E4) |
| RQ3 | At equal budget, does predict-then-decide beat SEETO-, BCKT- and PMTO-style transfer once the cost of the library is counted? | `phase6_baselines.py` (T2, F7), `phase8_report.py` (F9) |
| RQ4 | How does the benefit change with leak location, size, demand and layout? | pilot map F2, the pair table, the E3 shift levels |

## Contributions

C1 a paired, matched-budget utility dataset · C2 a risk-controlled gate with a harm bound · C3 hydraulic signatures as
predictors · C4 zero-shot prediction versus a probe · C5 an open benchmark with a break-even analysis. What the data
support for each is written up in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

## Phases

| Phase | Deliverable | Status |
|---|---|---|
| P0 | repository layout, pinned environment, reading notes, pre-registration | done |
| P1 | simulator, objective, weight rule, DE, tuning, budget rule, tests | done |
| P2 | transfer action, library, paired runner, sanity tests T1–T6, pilot map, k/ρ grid | done (no clearly harmful pilot pair, D-008) |
| P3 | scenarios, splits, pairs, resumable engine, labels, features, data dictionary, quality report | done (harmful class too rare on E1, D-011) |
| P4 | predictors, tier ablation, order test, leakage audit, importance | done (D-012) |
| P5 | gate, re-splits, trade-off, operator check, probe mode, final test evaluation | done |
| P6 | baselines B0–B7 and the oracle, adaptation table | done |
| P7 | E2 goal change, E3 layout change, E4 L-Town (zero-shot, recalibrated, retrained), sensitivity | done (E4 lean design, D-013; E4z extends the L-Town test split to 35 targets) |
| P8 | statistics, figures, amortisation, cross-check | done; second-machine run and dataset DOI are still open |
| P9 | manuscript | arXiv draft in `paper/arxiv/`; authors, affiliation and acknowledgements are for the owner to fill in |
| Extensions | GA check, shift-aware gate, pooled learning, trajectory monitoring, larger L-Town sets | done (see `docs/v2_plan.md`, D-016 to D-021) |

## Compute

One Net3 evaluation takes about 3.6 ms on an idle machine (2 to 4 times longer with all 16 threads busy) and one L-Town
evaluation about 28 ms. The E1 campaign has 180 targets, R = 8 repeats (10 on test targets), 7 runs per repeat and
B = 400, about 4.3 million evaluations, plus 220 reference runs. It took 33 minutes on 15 workers. The L-Town runs are
the expensive part (B = 1000 and slower evaluations); the 90-target extension alone logged about 60 CPU-hours.

## Still open

1. Deposit `results/*/tables` and `data/` on Zenodo for a DOI, and run `scripts/reproduce.py --only e1` on a second
   machine (steps in `docs/release.md`).
2. Fill in authors, affiliation and acknowledgements in `paper/arxiv/main.tex`, then submit the preprint.
3. The official BCKT MATLAB code was not run (the batch run failed in this environment, D-017), so B3 stays a
   re-implementation.
4. A network with much more data than 70 calibration cases, or an expensive simulator, would be the natural next test
   of the gate.
