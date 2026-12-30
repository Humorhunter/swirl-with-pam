# Workshop copy

This directory is a self-contained submission of the PAM manuscript to the **2nd UniWorld
Workshop at ICLR 2027**, **Short & Position track**. It is a method-and-diagnostic paper with
completed role-SFT/PAM ranking diagnostics, a reward gate that fails initially/v1/v2 but
passes under frozen v3 (G2), completed G4 three-body GRPO training, and a validation-only
evaluation run that has started with no result yet, not a claim of a positive PAM or
three-body result.

## Target venue (checked 2026-12-22)

- **Workshop:** 2nd UniWorld Workshop: Universal Representations for Perception, Reasoning,
  and World Modeling, ICLR 2027.
- **URL:** https://uniworld-ai.github.io/
- **Format:** ICLR 2027 style; Short & Position track, up to 4 pages of main content
  (references and appendices excluded).
- **Review:** double-blind on OpenReview; non-archival.
- **Dates (23:59 AoE):** submission Feb 1, 2027; notification Feb 26, 2027; camera-ready
  Mar 12, 2027; workshop Apr 29 or 30, 2027, San Francisco.
- **Fit:** the CFP explicitly welcomes focused analyses, clear hypotheses, informative
  negative results, and evaluation/failure-mode work on world modeling. That matches the
  current scope better than a full-paper venue while H1--H4 remain pending.

The 2026 NeurIPS workshop *World Models in Physical AI* was an exact topical match, but its
Sep 5, 2026 deadline has passed. It is now only a scope reference. CVPR 2027 DALR
(https://dalr2027.github.io/) is a later backup, not the current target.

## Files

- `main.tex` — anonymous ICLR 2027 submission source, compiled with line numbers.
- `main.pdf` — compiled submission PDF. Current layout is 6 pages total: 4-page main body,
  references, and appendix.
- `clean.tex` / `main_clean.pdf` — anonymous reading copy without line numbers or the
  review header. It is not a camera-ready replacement.
- `refs.bib`, `iclr2027_conference.sty`, `iclr2027_conference.bst`, `fancyhdr.sty`,
  `natbib.sty`, and `figures/` — self-contained bibliography, ICLR 2027 style, and figures.

## Build

```bash
mkdir -p build build-clean
tectonic -X compile main.tex --outdir build
tectonic -X compile clean.tex --outdir build-clean
```

## Scope and differences from `../main.tex`

- Four-page main body plus references and appendix, instead of the full 13-page manuscript.
- Keeps the ELBO, posterior-reweighting identity, CMI bound, GRPO rewards, assumptions,
  diagnostic evidence, and falsifiable protocol.
- Keeps the explicit statement that initial/v1/v2 reward audits failed Gate G2, while the
  frozen v3 CE-anchored ordinal triplet audit passes all common and nested checks in all
  three seeds; G4 three-body GRPO is running but uncompleted, H2--H4 remain pending, and
  physical labels are not ready.
- Uses the ICLR 2027 template for the UniWorld Short & Position track; there is no separate
  `\workshoptitle` macro. The workshop name is recorded in this README and in a source
  comment.

## Still needed before submission

1. **Empirical results:** the old role-evaluation queue was cancelled after IDM seeds
   43/44 merged; no corrected IDM-256, FDM role-eval, or closed-loop result exists. Initial
   and v1/v2 reward audits failed Gate G2; the fresh frozen v3 schema-valid CE-anchored
   ordinal triplet audit passes all common and nested checks in all three seeds with 256/256
   nested-order wins per seed, so G2 passes under v3. Frozen G4 then launched nine
   three-body GRPO arm-seed jobs: by 2026-12-30T02:15:10Z all nine are training-complete
   (450/450 steps, return code 0; 4,050/4,050 total), and the validation-only queue started
   at 02:15:30Z, with no validation result yet.
   The paper reports supervised PAM ranking diagnostics, the failed initial/v1/v2 audits, the
   v3 G2 pass, and this dated training-complete / validation-starting status. No evaluated
   GRPO/H3 result exists. Any added main-body text must be offset to preserve the 4-page
   limit.
2. **Verified physical evaluation:** align physical state and RGB time, obtain contact/state
   labels, or add an accepted simulator evaluator. More than 99% of the current mechanism
   labels are unknown, so mechanism accuracy cannot be reported.
3. **Complete ablations:** FDM-only, IDM-only, two-body, three-body without PAM reward, full
   three-body, copy/shuffled-plan controls, and C/N sensitivity. C/N data audits exist but
   no grid model training has run.
4. **Artifact release:** publish code, configs, preprocessing commands, checkpoint access
   instructions, and a license. Nine role-SFT checkpoints, nine training-complete G4 job
   checkpoint sets, and intermediate G4 phase checkpoints exist; no validated outcome exists.
5. **Presentation polish:** add qualitative rollouts and failure cases, a compute budget, and
   any required disclosure. Add author information only in a non-anonymous version; never
   upload an unanonymized PDF to OpenReview.
6. **Pre-upload CFP check:** re-check the UniWorld page for the final track, page limit,
   deadline, and workshop-day changes before submitting.
7. **Claim audit:** keep the role-SFT/PAM ranking result scoped to teacher-forced validation
   diagnostics, report G2 as passing under v3 with v1/v2 failed, report G4 as in progress
   without a completed outcome, and do not convert pending or blocked cells into results.
