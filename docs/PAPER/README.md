# `docs/PAPER/` index

- `main.tex` — method-first NeurIPS 2026 manuscript:
  **PAM: Predictive Action Models as Physics-Consistent Latent Priors for Video World Models**. Contains the ELBO,
  posterior reweighting identity, conditional-MI bound, GRPO reward derivation, failure-mode
  guardrails, pre-registered experimental protocol, and an honest empirical-status section.
- `main.pdf` — compiled manuscript (Tectonic 0.17.0; 15 pages including appendix, no
  undefined references/citations).
- `refs.bib` — verified bibliography entries used by `main.tex`.
- `neurips_2026.sty` — vendored official NeurIPS 2026 style.
- `EVIDENCE_LEDGER.md` — canonical readable evidence and `PENDING` experiments; every numeric
  claim must trace here. Current entries include E23 (v3 G2 pass) and E24/E25 (dated G4 rev2
  training-status snapshots at `01:21Z` and `08:00Z` on 2026-12-29).
- `g4_v3_training_progress_20261229T0121Z.json` and
  `g4_v3_training_progress_20261229T0800Z.json` — dated machine-readable G4 rev2 status
  snapshots (queue, per-job phase/step progress, resources, no evaluation).
- `G4_THREE_BODY_V3_PROTOCOL.{json,md}` — frozen G4 revision-2 protocol (`rev1` preserved).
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

Current paper type: **method and protocol manuscript with near-complete G4 training and no
completed empirical validation**. Gate G2 passes only under frozen v3; G4 rev2 has launched
nine three-body GRPO arm-seed jobs, with 7 completed and 2 active at the 2026-12-29T08:00Z
snapshot and none evaluated (E25). No positive three-body/PAM training claim is made; see
the gates in `main.tex` Section 5 and `EXECUTION_PLAN.md`.
