# Reproducing the studies

## Inspecting the frozen study

Start with the [research report](../report/frozen/report.pdf) and [stored results](../results/README.md).
The [asset build](report_assets.md) uses files in Git. To run Appendix H
or inspect saved models, [restore the public evidence](../artifacts/README.md)
first. The sensitivity script reads five archived shell datasets.
The [verification guide](environment.md) separates local checks, restored
evidence and complete historical verification. Study plans distinguish
`complete` (local marker), `archived` (recorded result held elsewhere),
`missing` (required local marker), `incomplete` (partial output) and
`pending` (no record or output). In JSON, `complete` is true only for
a local marker. Check hashes before using any weights.

## Scientific provenance

The [distance specification](../results/support_geometry/allen_cahn/metric_selection/frozen_metric_spec.json)
was recorded on 15 July 2026 in `abca227` before the first shell records
on 16 July in `94a324b`. The specification has the same SHA-256 today
(`109853da8edb126b0b451be563507a218fb879fbfc39efc2f4f4c0f07ea289d2`).
The five methods in [distance selection](../configs/studies/support_metric_selection.yaml)
share 64 shifted inputs. The selected distance ranked first among the 20
distances. The direct spectral feature had slightly higher development scores.
The [ladder](../configs/studies/support_ladder.yaml) uses separate shells
and reuses the original three-step weights at S0. Ranking inputs within a
condition does not predict how changing the training range affects one input.
Regression form was chosen after examining the ladder.

Some records preserve earlier relative paths. To find a current path,
hash the original path string as UTF-8 without a newline and look up
`source_key` in the [migration index](../tests/fixtures/migration.csv).
The index pairs each key with the destination and SHA-256 of its committed
bytes. The standard suite checks 2,089 unique mappings against local files
or, for absent external files, their registered hashes. This checks the
inventory only for absent files. Full verification reads both historical
Git objects for each move and compares the original ledger. One prose guide
was edited in the migration commit. Its committed hash is checked separately.

## Repeating the original workflow

Use a separate workspace for commands that write scientific outputs.

The common workflow is:

```text
Generate data
Train model
Evaluate rollouts
Compare methods
Run derived analysis
```

Representative commands are:

```bash
python scripts/generate_data.py --config <generation-config.yaml>
python scripts/train_fno.py --config <training-config.yaml>
python scripts/evaluate_fno_rollout.py --config <evaluation-config.yaml>
python scripts/compare_rollout_methods.py \
  --method reference=<reference-rollout-root> \
  --method candidate=<candidate-rollout-root> \
  --equation allen_cahn \
  --reference-method reference \
  --output-dir <comparison-output-dir>
python scripts/study.py plan <study-id>
```

The generator dispatches from the config's `equation` field. Use the analysis
command named by the relevant
[study manifest](../configs/studies/README.md). Do not rerun a tracked completed
experiment merely to inspect it.

## Configs are the run-level source of truth

Generation, training, and evaluation YAML files define individual jobs. A
model directory's `training_config_resolved.json` records the actual defaults
and values used after parsing. `configs/studies/` preserves runners, method
membership, comparison composition, references, analysis commands, and
canonical outputs. Inspect a plan without loading datasets or checkpoints:

```bash
python scripts/study.py list
python scripts/study.py show allen_cahn_regularization
python scripts/study.py plan allen_cahn_regularization --section training
python scripts/study.py plan support_ladder --section analysis --format json
```

The planner prints commands. It checks for completion markers without
validating file contents or resolving dependencies across studies. Use
the artifact verifier as a separate check. The seed-sensitivity summary
CSVs are historical exports. Recompute per-seed means from the matching
rollout rows and use the sample standard deviation across seeds.

## Checkpoint selection

- Use `best_model.pt` for the main one-step and rollout evaluations.
- The separate one-step sensitivity comparison uses `last_model.pt`
  to measure how final-epoch performance differs from the selected model.
- Formal support S0 reuses the original-support K3 checkpoints rather than
  training copied models.
- Seed-sensitivity studies reuse the reported baseline seed rather than copying
  its checkpoint into the seed-sensitivity model tree.

## Resume semantics

Historical orchestration used two idempotent conventions:

```text
Training: skip when best_model.pt already exists.
Evaluation: skip when rollout_summary.json already exists.
```

These are orchestration conventions, not model settings. When resuming work by
hand, resolve the exact config and output root before applying either rule.

## Method-comparison semantics

Every comparison needs a method name, rollout root, equation, reference method,
and output directory. Those values are definitive in the corresponding study
manifest. In particular, the combined-method manifests retain both the
single-method references and widened-support references used by the historical
wrappers, while the structure-preservation manifest distinguishes retrained
models from evaluation-time correction.
