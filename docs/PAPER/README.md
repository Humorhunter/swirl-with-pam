# `docs/PAPER/` index

Start here when resuming the paper work.

- `RESEARCH_NOTES.md` — venue strategy, closest related work, top-conference structure
  requirements, auto-research workflow patterns.
- `EVIDENCE_LEDGER.md` — canonical numeric evidence with artifact paths and explicit
  `PENDING` experiments. Any paper claim must trace here.
- `PAPER_OUTLINE.md` — thesis, contribution claims, section/figure plan, and claims we must
  not make.
- `EXECUTION_PLAN.md` — G0–G4 evidence gates and the 7-wake schedule.
- `PAPER_DRAFT.md` — readable full draft.
- `main.tex` + `refs.bib` + `neurips_2026.sty` — LaTeX draft using the official NeurIPS 2026
  style (`eandd,preprint` options), with the official style file vendored for reproducibility.
  Source: `https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip`.
- `main.pdf` — 9-page compiled preprint (Tectonic 0.17.0); no undefined references or citations.
  Only harmless underfull-hbox warnings remain from long code paths and narrow table columns.
- `data/*.csv`, `make_figures.py`, `figures/` — local-only figure inputs/script/outputs. The
  script reads only `docs/PAPER/data/`, never shared experiment directories.
- `../LONG_HORIZON_PLAN.md` — engineering progress log and code/smoke status.

Current paper type: **diagnostic / framework paper**, not a positive method paper. The
three-body framework is code- and smoke-validated only; trained three-body/PAM gains require
the pending gates in `EXECUTION_PLAN.md`.
