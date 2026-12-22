# `docs/PAPER/` index

- `main.tex` — method-first NeurIPS 2026 manuscript:
  **PAM: Predictive Action Models as Physics-Consistent Latent Priors for Video World Models**. Contains the ELBO,
  posterior reweighting identity, conditional-MI bound, GRPO reward derivation, failure-mode
  guardrails, pre-registered experimental protocol, and an honest empirical-status section.
- `main.pdf` — compiled manuscript (Tectonic 0.17.0; 13 pages including appendix, no
  undefined references/citations).
- `refs.bib` — verified bibliography entries used by `main.tex`.
- `neurips_2026.sty` — vendored official NeurIPS 2026 style.
- `EVIDENCE_LEDGER.md` — canonical readable evidence and `PENDING` experiments; every numeric
  claim must trace here.
- `PAPER_OUTLINE.md` — method-first thesis, contributions, section plan, and claims that must
  not be made.
- `PAPER_DRAFT.md` — readable Markdown mirror of the method-first manuscript.
- `EXECUTION_PLAN.md` — evidence gates and staged validation plan.
- `RESEARCH_NOTES.md` — venue strategy and related-work notes.
- `make_paper_figures.py`, `figures/` — current manuscript figures
  (`pam_architecture`, `gate_pipeline`, `diagnostic_gap`).
- `data/`, `make_figures.py` — legacy diagnostic figure assets retained for provenance.
- `../SHARED_IMPORT_20261220.md`, `../shared_snapshot_20261220/` — local provenance and
  readable shared evidence snapshot.

Current paper type: **method and protocol manuscript with explicitly pending empirical
validation**. The three-body/PAM positive training claims are not made; see the gates in
`main.tex` Section 5 and `EXECUTION_PLAN.md`.
