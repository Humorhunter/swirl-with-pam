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
- `main.tex` + `refs.bib` — arXiv/NeurIPS-style LaTeX draft (no LaTeX compiler in current
  environment; `.tex` structure/braces were checked with a lightweight parser).
- `data/*.csv`, `make_figures.py`, `figures/` — local-only figure inputs/script/outputs. The
  script reads only `docs/PAPER/data/`, never shared experiment directories.
- `../LONG_HORIZON_PLAN.md` — engineering progress log and code/smoke status.

Current paper type: **diagnostic / framework paper**, not a positive method paper. The
three-body framework is code- and smoke-validated only; trained three-body/PAM gains require
the pending gates in `EXECUTION_PLAN.md`.
