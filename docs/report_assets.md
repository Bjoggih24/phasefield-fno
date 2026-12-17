# Reproducible report assets

The report-facing asset layer renders frozen scientific evidence into
publication-oriented figures and tables. It is deliberately separate from the
diagnostic plotting functions used by dataset inspection and rollout
evaluation.

The selected build works from Git alone. The trajectory loader verifies
one original dataset and one checkpoint against the export sidecars.
Both remain in Git. The active paper uses PNGs for HTML and the matching
PDFs for print. The approved [PDF](../report/frozen/report.pdf) and
[HTML package](../report/frozen/html-report.zip) remain separate from
local renders. Use a disposable checkout for regeneration because the
builder updates manifests with the current revision.

## Render the paper

Use the [research environment](environment.md) for byte comparisons.
Run the selected build below, then render from the repository root.

```bash
quarto render report/report.qmd --to html
quarto render report/report.qmd --to pdf
```

Quarto reads the document date from the manuscript. Local renders use the
current date. The frozen downloads are dated 16 December 2026. Keep the
local HTML and PDF together for the download link.

## Source precedence

Numerical claims continue to use the canonical tracked CSV/JSON artifacts
identified by the study and evidence inventories. Report-only trajectory NPZ
files are rendering sources, not replacement scalar evidence.

In particular, F1 captions and quoted metrics use:

```text
artifacts/rollouts/reported/allen_cahn/ood_initial_conditions/
    rollout_metrics.csv
```

The derived arrays beneath
`artifacts/rollouts/report_exports/allen_cahn/ood_initial_conditions/` permit
shared-scale field plotting. Each JSON sidecar records the checkpoint, dataset,
source hashes, array shapes/dtypes, and comparison with the canonical scalar
row. The comparison covers both rollout-error summaries and the stored energy,
mass, and drift diagnostics. Every comparison records the canonical value,
recomputed value, absolute and allowed differences, six-significant-digit
agreement, and whether it belongs to error or physical validation.

## Build the selected assets

```bash
python scripts/build_report_assets.py --asset all --variant selected --strict-f0
```

Compare the files under `results/figures/report/` and `results/tables/report/`.
The manifests also record the current Git revision. The report reads the
saved trajectory arrays directly. Recreating them would require inference.

## Selected figure contracts

- F0 names the downstream branches as state error, energy and invariant
  diagnostics, and the frozen support coordinate and reliability.
- F1 uses shared reference/prediction state limits, a zero-based absolute-error
  scale, shared colorbars, and rasterized field meshes inside otherwise vector
  PDF/SVG output. Its energy panel reports
  `no positive saved-step increment` when the exact computed maximum is zero.
- F2 shows all three trained-seed points and the arithmetic mean with sample-SD
  whiskers. The figure key and manifest state that `n=3`; whiskers are not
  confidence intervals.
- F3 marks the lowest frozen mean in each shell/target cell with a star. Its
  manifest selector `dataset_trajectory_budget_per_support=512` records the
  total dataset size (358/76/78 train/validation/test), not the training split
  alone.
- F4 combines color and marker shape for shell identity. It evaluates only
  stored coefficients: reportable segmented relations and breakpoint
  uncertainty for S0/S1, raw points only for S2, and the selected
  shell-adjusted linear relation without a breakpoint for S3.
- F5 shows all three seed points in both rows. Drift panels add an arithmetic
  mean diamond without an SD whisker; state-error panels retain mean ± sample
  SD.

All panel labels use the shared parenthesized form `(a)`, `(b)`, and so on.
Reader-facing breakpoint evidence labels are centralized separately from the
machine-facing evidence-class identifiers.
Embedded titles are deliberately concise; the complete scientific
interpretation remains in each figure-manifest `message`, with caveats kept in
`qualifications`.

## F0 toolchain

F0 is authored as a standalone TikZ document at
`report/figures/source/f0_workflow.tex`. The builder detects `latexmk` and
`pdftocairo`, compiles a deterministic PDF, converts SVG, and creates a PNG
preview. `--strict-f0` treats a missing tool as an error. Without that flag, F0
is skipped with a warning in the figure manifest; no fabricated fallback is
written. Detected `latexmk`, `pdflatex`, and `pdftocairo` versions are recorded
in the figure manifest.

## Manifests

`results/figures/report/figure_manifest.json` records:

- schema, asset, and style versions;
- title and scientific message;
- dimensions and DPI;
- outputs and SHA-256 hashes;
- canonical scientific sources and SHA-256 hashes;
- exact rendering `code_sources` and SHA-256 hashes, including common
  report-asset modules and each figure's builder;
- exact selectors;
- aggregation and uncertainty definitions;
- scales and normalizations;
- qualifications and warnings;
- `build_head_commit`, the repository HEAD observed when rendering began;
- the backward-compatible `git_commit` alias with the same build-time meaning;
- build command and software versions.

`results/tables/report/table_manifest.json` records scientific source, output,
and table-rendering code hashes for every generated CSV. A manifest cannot
self-identify a future commit that will contain itself and its outputs.
Build-time HEAD plus exact code hashes remains valid even when code and assets
are committed together later or the build runs from a dirty tree. Manifests
document provenance; they are not independent scientific evidence.

The selected assets are frozen for report integration. Their tracked manifests
fix rendering code, scientific sources, selectors, aggregation, uncertainty,
and outputs. Final caption wording and placement remain responsibilities of the
report source.
