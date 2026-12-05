# Candidate validation studies (v0.2 contract)

## Purpose

Compare actual, already-dequantized weight candidates and/or RoundoffLab simulations on two explicitly provided input cohorts. Select using discovery only, then expose the fixed candidate's validation outcome. This adds a real matrix-to-evidence workflow, not a new quantizer or a statistical evaluation platform.

The v0.1 `analyze`, `demo`, report schema 1 and numerical conventions remain unchanged. New `study` produces schema 2 with `report_type="validation_study"`. No checkpoint code, packed weights, inference service, network requests, optional-framework imports at runtime or GPU claims.

## Inputs and APIs

```python
study(weights, discovery, validation, *, candidates=None, configs=None,
      selected=None, selection_metric="propagated_mse", batch_rows=256, max_elements=4_000_000,
      max_output_elements=4_000_000, title="Candidate validation study",
      bootstrap_samples=1000, provenance=None) -> dict
```

W and candidate matrices use `[out,in]`; discovery and validation use `[samples,in]`. All inputs are finite, nonempty float32/64 matrices. External candidates are a mapping of ASCII names (1–64 letters/digits/dot/underscore/hyphen) to arrays. They must already include their quantization scale/zero-point and use the exact same coordinate order as W; matching shape cannot establish semantic alignment. No second quantization is applied. Report IDs are `external:<name>`; origin is `external_dequantized`, with `bits`, `scale_count` and `clipped_count` null (not inferred). The candidate fingerprint is recorded; the label is user-declared, not a verified quantizer identity.

`configs` is an explicit list of Config objects. When candidates is absent/empty and configs is None, use the six existing defaults. When external candidates are supplied and configs is None, compare only those external candidates. Explicit empty combined candidate sets and duplicate IDs are rejected. Maximum 24 candidates, maximum 4096 output channels. Aggregate logical input elements count W, both cohorts, and all external matrices; check this budget before float64 copies. Each cohort's logical output element count is separately limited. These are configurable work-size guards, not peak-RSS or runtime promises.

`provenance` is an optional JSON-compatible object copied into `study_provenance` without affecting selection. Keys must be strings and numbers finite; nested mappings/lists are accepted. Callers remain responsible for sanitizing labels, paths and other potentially sensitive metadata. The field is omitted when not supplied.

`batch_rows` is an integer 1–4096, not bool. Outputs are evaluated in row batches; no full N×O candidate/reference outputs are retained. Per-output-channel scaled sums of squares yield RMS/MSE. Nonfinite arithmetic and a representable nonzero RMS/squared error underflowing to zero are rejected, never silently called zero. The study canonicalizes base/candidate and each input batch to C-contiguous float64, then uses the same row-wise matrix-vector contraction and ordered per-row statistics irrespective of batch size; this prevents BLAS GEMM/GEMV dispatch changes from changing selection merely when the storage batch size changes. This reference-oriented path may be slower than a bulk matrix multiply. Floating-point/BLAS differences across environments remain possible; this is not an arbitrary-precision oracle. Cohort provenance describes this evaluation policy; quantization policy is per simulated candidate only and null for external candidates.

## Selection and evidence

Two explicitly different errors are measured: `output_mse = mean((X@Q.T - X@W.T)**2)` from separately rounded forward evaluations (the v0.1 definition), and `propagated_mse = mean((X@(Q-W).T)**2)` from direct float64 weight-error propagation. They need not match when forward rounding masks a small difference; neither is arbitrary-precision truth or actual deployment-kernel error. A diagnostic records when observed error is zero while propagated error is nonzero.

Default selection: smallest discovery `propagated_mse`, ties broken by candidate ID. `selection_metric` may instead be explicitly set to `output_mse`; reject other values. With `selected`, use exactly that known report ID; never select/reselect using validation. The selection section records metric, method, fixed ID, discovery and validation values, exact validation-best IDs, and nonnegative excess validation metric against the best supplied candidate. This is descriptive within this candidate set, not significance, accuracy, fairness or a generalization guarantee.

Each cohort contains a schema-1-shaped comparison view with origin metadata, existing metrics, channel metrics and heatmap. New evidence contains at most five worst samples, their row index, maximum absolute error and output-channel coordinate; it contains no raw tensor values. Fingerprints include dtype/shape/C-order bytes, so different encodings can differ for mathematically identical values. The report always states that independent sampling/leakage cannot be established. Identical numeric cohorts (including dtype changes) additionally trigger an explicit reuse warning.

### Bootstrap uncertainty

`confidence_intervals` records the method (`row_percentile_bootstrap`), 95% confidence level, fixed seed `1729`, explicit `bootstrap_samples` count (default 1,000, allowed 1–10,000), minimum sample count, input-row resampling unit, and `used_for_selection=false`. Each candidate/cohort has percentile intervals for both `output_mse` and `propagated_mse`. Row MSEs are retained in scaled component form, so large errors are not naively squared before resampling. The same seeded index stream is reused for equal-sized candidate/cohort problems; batch size does not change the intervals.

Intervals describe row-sampling uncertainty conditional on the supplied matrices and candidate set. They are not proof of significance, independence, model accuracy or deployment performance, and they never select, reselect or rank candidates. A cohort with fewer than two rows reports `status="insufficient_samples"` and null metric intervals; no degenerate certainty is fabricated. The HTML shows the selected metric's intervals in the static both-cohort table and both metric intervals during interactive inspection.

### Exact cohort-overlap diagnostics

`cohort_checks.exact_row_overlap` canonicalizes finite rows to float64, normalizes signed zero, hashes each row with SHA256, and counts multiset intersection occurrences. It reports shared occurrences, each cohort's sample count and shared fraction, method, and status: `identical_cohorts`, `partial_overlap`, or `no_exact_overlap`. Any non-identical positive intersection adds a partial-overlap warning. This detects exact numeric reuse, including repeated rows and dtype changes with equal values; it does not detect transformed near-duplicates, establish coordinate/sample identity beyond numeric equality, or certify independence when no match is found.

The selection panel stays fixed while the reader switches cohorts. Table, ranking chart, metrics, tile/channel views, worst-sample evidence and provenance must all switch together. The JSON download always exports the complete study, not just the current view. Static/no-JS output includes both-cohort summary values, bootstrap intervals, overlap diagnostics and the frozen selection.

## CLI

`roundofflab study --weights W.npy --discovery D.npy --validation V.npy --out DIR [--candidates candidates.json] [--configs policies.json] [--selected ID] [--batch-rows N] [--bootstrap-samples N] [--force]`.

Candidate manifest: a JSON object mapping candidate names to `.npy` paths. Relative paths resolve from the manifest's directory, not current working directory. Reject duplicate keys, non-string paths, empty objects, excess candidates and files over 1 MB. Inputs are read-only mmap with allow_pickle=False. All candidate/config/cohort paths join the output-alias protection list. The old CLI is unchanged. Reports use the existing staged publication/rollback behavior. API/CLI failures do not produce a successful study artifact.

## Sources, examples and acceptance

PyTorch quantized tensors expose `dequantize()` (https://docs.pytorch.org/docs/stable/generated/torch.Tensor.dequantize.html). ONNX `DequantizeLinear` uses `(x - zero_point) * scale` with axis/block semantics (https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html). RoundoffLab does not implement or certify those formats. Users export float32/64 matrices after applying the real framework's dequantization and any layout restoration. Passing integer codes as weights is rejected by dtype but float-cast codes cannot be detected as semantically wrong.

Required evidence: hand-computed two-candidate selection reversal, validation changes cannot alter selected ID, explicit selection honored, identical-candidate/zero-reference controls, non-square axis oracle, external arrays are not re-quantized, same-number/different-dtype reuse warning, bad shape/dtype/nonfinite/budget/manifest cases, input bytes unchanged, block-size equivalence, stable large-number arithmetic, full CLI round trip and output alias protection. Bootstrap evidence additionally requires hand-derived percentile bounds, repeat/batch stability, explicit seed and resample count, insufficient-sample nulls, and selection immutability across resample counts. Overlap evidence requires exact partial-intersection counts and a warning. Generated public/study HTML and JSON must be byte-identical across two same-environment runs. Cross-version comparisons use `scripts/artifact_compat.py`, requiring exact object key order, sequence lengths, scalar types, labels and HTML nonnumeric bytes; finite floats may differ by at most `rtol=1e-12`, `atol=1e-15`, and only genuine `numpy_version` provenance is normalized. A one-ULP regression exercises this distinction. NPY comparisons require an exact header/structure, dtype/shape and the same numeric policy. Test the real PyTorch export path as an optional, separately reported integration with no runtime dependency. The optional `examples/quantizer_study.py` additionally exercises pinned Optimum Quanto 0.2.7 qint8 weight-only quantization of one `nn.Linear` in a tiny local model. Its first eight generated rows are calibration/discovery batches and its disjoint last eight rows are holdout/validation batches; it records model/layer identity, versions, hashes and cohort indices through `study(..., provenance=...)`. The checked-in sanitized report contains no raw tensors or local paths. Neither example trains or evaluates a task, and no pretrained-model, accuracy or deployment claim is made.

Browser acceptance: complete cohort switch consistency, fixed selection, full JSON download, worst coordinates, 375px overflow, long IDs, keyboard navigation, escaping/no unexpected network and visual rendering where tools permit. Large heatmap selections remain accessible through row/column selectors.

## Compatibility and release status

This is the 0.2 alpha contract. Current source 0.2.0a3 preserves the schemas while adding optional caller provenance, deterministic bootstrap/overlap evidence, cross-version semantic artifact checks and a separate pinned real-quantizer integration. Schema-1 analyses remain supported; validation studies use explicit schema version 2. The hosted root and `/study/` examples are regenerated from the current schema-2 renderer; older schema-1 scenario files remain only for compatibility. No model-quality, deployment-performance or external-adoption result is claimed.
