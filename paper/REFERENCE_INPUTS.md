# Measurements used to rebuild the paper

The files under `reference_inputs/` are the fixed inputs to the exhibit
scripts. They preserve the original record types and directory structure so
the generators can check seed rosters, budgets, validation selections, and
held-out summaries. They contain no model weights, matrix tensors, or raw
training text. The compact archive for Figure A1 stores 78,000 step rows with
configuration, seed, attempt segment, training forwards, update, loss, loss
kind, and batch size. The original large training CSV is not needed.

The public copies retain the saved measurements. Absolute paths into the
original checkout were shortened to relative identifiers. Paths in historical
records describe provenance; they do not refer to checkpoints in this release.
Seals and tuning-selection links that the generators validate against file
contents were updated for the public copies. Original-file and public-file
SHA-256 digests are recorded in `reference_inputs/manifest.json`; this is an
export of the historical records, not a new experiment. Historical model,
checkpoint, and lineage digests are retained as identifiers, not claims that
those payloads ship here.

The operational SST-2 split manifest under `data/manifests/` is unchanged from
the experiments. The copy in `reference_inputs/` is used by the offline tables
only. Keep any new training outputs under `runs/`, separate from these inputs.

Table A11 uses `results/e1/sst2/runtime.csv`, an unchanged copy of the
main comparison’s per-configuration recorded times. It covers the 15 full runs
and 15 rate trials, including reused baseline work once. The table sums the
recorded stage times; replay, basis refresh, and solver time are already part
of training step time. This is a scoped subtotal, not total project runtime.
