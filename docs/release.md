# Release checklist (steps that need the owner)

Three things are left that the code cannot do for you.

## 1. Dataset DOI (Zenodo)

1. Run `scripts/reproduce.py --only report` so `RESULTS.md` and the figures are current.
2. Make an archive of the release data: `results/*/tables/*.parquet` (leave out `generations.parquet` if it is too
   large), `data/scenarios/`, `data/networks/*.inp` and `*.meta.json`, `configs/`, `docs/data_dictionary.md` and
   `docs/preregistration.md`.
3. On zenodo.org, create a new upload and attach the archive. Use CC-BY-4.0 for the data (the files derived from L-Town
   stay under EUPL-1.2). Add the GitHub release `v2.0` as a related identifier and publish.
4. Put the DOI in `README.md` and in the "Code and data availability" section of `paper/arxiv/main.tex`.

## 2. Reproduction on a second machine

On another computer:

```bash
git clone https://github.com/likhith1253/watercdn && cd watercdn
python -m venv .venv && .venv/Scripts/python -m pip install -r requirements-lock.txt && .venv/Scripts/python -m pip install -e . --no-deps
.venv/Scripts/python -m pytest
.venv/Scripts/python scripts/reproduce.py --only e1
```

Compare the regenerated `results/e1/phase6/t2_main_results.csv` with the committed one. On the same operating system
the results should be identical. Floating-point differences across operating systems or CPUs are possible, and if you
see any they should be reported.

## 3. Preprint

The paper is in `paper/arxiv/`. Before uploading, put the authors, affiliation and acknowledgements into `main.tex`
(including how AI tools were used, if at all), check the references marked `% UNVERIFIED` in `references.bib`, and
follow the steps in `paper/arxiv/README.md`. The upload bundle is `paper/arxiv_submission.zip`; it is rebuilt from the
files in that folder and is not committed.
