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
  claim must trace here. Current entries include E23 (v3 G2 pass), E24/E25 (G4 rev2 training
  snapshots at `01:21Z` and corrected `08:00Z` on 2026-12-29), E26 (G4 rev2 status plus
  armed validation-only queue at `11:47Z`), and E27 (all nine jobs training-complete and
  validation evaluation started at `2026-12-30T02:15Z`).
- `g4_v3_training_progress_20261229T0121Z.json`,
  `g4_v3_training_progress_20261229T0800Z.json` (corrected),
  `g4_v3_training_progress_20261229T1147Z.json`, and
  `g4_v3_training_progress_20261230T0215Z.json` — dated machine-readable G4 rev2 status
  snapshots (queue, per-job phase/step progress, resources/validation queue, start status).
- `G4_THREE_BODY_V3_PROTOCOL.{json,md}` — frozen G4 revision-2 protocol (`rev1` preserved).
- `PAPER_OUTLINE.md` — method-first thesis, contributions, section plan, and claims that must
  not be made.
- `PAPER_DRAFT.md` — readable Markdown mirror of the method-first manuscript.
- `EXECUTION_PLAN.md` — evidence gates and staged validation plan.
- `PROJECT_STATUS.md` — current Chinese status overview: E/H/G definitions, PAM/FDM/IDM
  architecture, completed/pending checklist, FDM control necessity, and ETA
  (snapshot `2026-12-30T03:32Z`, including the 21-required staging amendment).
- `G4_VALIDATION_STAGING_AMENDMENT.md` — recorded 2026-12-30 execution amendment: pause
  after 21 gate-required validation artifacts, defer 18 optional full-arm FDM controls,
  and run the 21-input interim validation gate in `gates/validation_stage21/` before
  deciding whether to resume the full 39-stage protocol.
- `RESEARCH_NOTES.md` — venue strategy and related-work notes.
- `make_paper_figures.py`, `figures/` — current manuscript figures
  (`pam_architecture`, `gate_pipeline`, `diagnostic_gap`).
- `data/`, `make_figures.py` — legacy diagnostic figure assets retained for provenance.
- `../SHARED_IMPORT_20261220.md`, `../shared_snapshot_20261220/` — local provenance and
  readable shared evidence snapshot.

Current paper type: **method and protocol manuscript with completed G4 training and running
validation evaluation, but no completed empirical validation**. Gate G2 passes only under
frozen v3; all nine G4 rev2 three-body GRPO arm-seed jobs completed training by
2026-12-30T02:15Z, and the validation-only queue started with gate pending (E27). No
positive three-body/PAM training claim is made; see the gates in `main.tex` Section 5 and
`EXECUTION_PLAN.md`.
