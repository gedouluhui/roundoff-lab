# Changelog

## Unreleased

- Fix NumPy 1.24 CI artifact checks with tight semantic JSON/HTML/NPY comparisons while retaining exact same-environment byte determinism, including a simulated last-bit regression and `v*` tag CI triggers.
- Add an offline, pinned Optimum Quanto 0.2.7 qint8 study of one `nn.Linear` in a tiny local PyTorch model, with disjoint calibration/holdout cohorts, dequantized export, versions, identities, hashes and a sanitized report. No task-accuracy claim.
- Add optional JSON-compatible `study(..., provenance=...)` evidence and bilingual documentation for the real quantizer workflow.

## 0.2.0a3 — 2026-11-30

- Regenerate the public demo with the schema-2 study renderer and add deterministic 95% row-bootstrap intervals plus exact partial cohort-overlap diagnostics without changing frozen selection.

## 0.2.0a2 — 2026-11-28

- Align public governance, bilingual quickstarts, issue templates, documentation validation, and immutable CI Action pins.
- Make percentile configuration IDs lossless while retaining round-trippable released IDs.
- Run the real CPU PyTorch export integration in CI and derive the CLI version from the package version source.
- Current source version. Publication status and supported environments are documented in [README.md](README.md).

## 0.2.0a1

- Current source version. Publication status and supported environments are documented in [README.md](README.md).
