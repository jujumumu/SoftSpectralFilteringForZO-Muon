# Soft Spectral Filtering for Zeroth-Order Muon

Code and reproduction materials for the [paper](paper/main.pdf) by Andy Chen,
Victor Lee, Bryan Li, and Justin Mu. We compare MeZO, a reconstructed ZO-Muon
baseline, and two ways to set the damping for a soft spectral filter when
fine-tuning OPT-125M on SST-2.

## Findings

At the same budget of 20,000 training forwards per run, the soft filter with
`c = 4` reached **84.73% mean held-out accuracy** across three seeds, compared
with **81.23%** for ZO-Muon and **83.93%** for MeZO. The soft filter beat
ZO-Muon on all three seeds; its smaller advantage over MeZO was positive on
two of the three.

![Validation accuracy and loss over training for MeZO, ZO-Muon, and soft filtering](paper/preview/figure1_learning_curves.png)

*Figure 1 shows validation accuracy and loss during training, with bands of
±1 sample standard deviation across seeds. The headline numbers above are
held-out scores at checkpoints chosen on validation.*

## Rebuild the paper figures and tables

From the root of this directory, with Python 3.11 or newer:

```sh
python3 -m venv .venv-paper
.venv-paper/bin/python -m pip install -r paper/requirements-figures.txt
.venv-paper/bin/python paper/scripts/rebuild.py
```

This regenerates **all three figures and all 12 tables** included in the paper,
plus the early-screen table that supports the tuning appendix. The rebuild
took **about 10 seconds on our Mac** with dependencies already installed and
a fresh Matplotlib cache. It needs no PyTorch, GPU, checkpoint, or dataset
download and can run offline. The entry point checks the published input hashes
before running the three generators.

| Paper exhibit | Output and source |
| --- | --- |
| Figure 1, validation accuracy and loss | `paper/figures/figure1_learning_curves.pdf`; scheduled E1 validation measurements for seeds 0–2. |
| Figure 2, damping sensitivity | `paper/figures/figure2_damping_sensitivity.pdf`; follow-up and confirmation validation endpoints for seeds 6–8. |
| Figure A1, training loss | `paper/figures/figureA1_training_loss.pdf`; 78,000 saved scalar step records, compressed. |
| Tables 1–2 and A1, A4–A10 | `paper/tables/`; settings, held-out scores, exploratory results, alignment, damping error, and timing. `results_inputs.json` lists the generator's exact input paths. |
| Tables A2–A3 | `paper/tables/tuning_learning_rates.tex` and `tuning_original_c.tex`; the completed trials and validation-based selections. |

`paper/reference_inputs/manifest.json` lists the **113 saved inputs** and their
SHA-256 digests. [Input provenance](paper/REFERENCE_INPUTS.md) describes what
was copied and how the release removes machine-specific paths. The generators
also emit CSVs with the numerical plot values. Those values and the table cells
are the stable comparison; plot rendering can vary with platform and fonts.
For separate output, pass `--output-dir runs/paper-check` to `rebuild.py`.

The final PDF is already included. To build the included LaTeX source, first
regenerate the exhibits above, then use TeX Live with `latexmk` and the official
NeurIPS 2015 style. The style is fetched separately:

```sh
curl -fL https://media.neurips.cc/Conferences/2015/Styles/nips15submit_e.sty \
  -o paper/nips15submit_e.sty
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error paper/main.tex
```

## Run new OPT-125M/SST-2 experiments

The paper training environment was Python 3.12.16 with PyTorch 2.15.0 in FP32
on an Apple M5 Pro (MPS). Install [uv](https://docs.astral.sh/uv/) and use the locked dependencies:

```sh
uv sync --locked --python 3.12
.venv/bin/python scripts/prepare_data.py
.venv/bin/python scripts/fetch_model.py
```

The first script downloads the pinned public SST-2 training parquet, rebuilds
our custom 1,000/500/1,000 split with seed 42, and verifies the checked-in
manifest. The second caches the pinned OPT-125M weights and slow tokenizer and
checks the weight checksum; it does not load the model. Neither dataset text
nor model weights ship in this directory. The configuration and source revisions
are in [`configs/foundation.yaml`](configs/foundation.yaml).

To run just the pinned pretrained model on the validation split:

```sh
.venv/bin/python scripts/evaluate_pretrained.py --task sst2 --device mps \
  --output runs/pretrained-validation
```

To repeat E0, including the three-rate search, five full seeds per optimizer,
and scoring the frozen validation selections on the held-out split:

```sh
.venv/bin/python -u scripts/e0_mezo.py --device mps
.venv/bin/python -u scripts/e0_zomuon.py --device mps
```

These write to `runs/e0/` and take many hours and substantial disk space. The
runner prints a disk estimate at launch. Repeat a command unchanged to resume;
add `--status` to inspect it without running the model. Keep local checkpoints
with their ledgers. Treat checkpoint files as trusted local artifacts only.

### Repeat individual paper configurations

`scripts/train_sst2.py` starts from the pinned pretrained model and uses the
reported fixed training rates. A full trajectory budgets 20,000 charged
training forwards, evaluates validation every 1,000, and saves the checkpoint
selected by highest validation accuracy, then lowest loss, then earliest
position. Pass `--score-test` for held-out scoring after that checkpoint has
been frozen. Omit it if you are still selecting a setting on validation.

```sh
# Original baseline and soft comparison; repeat with seeds 1 and 2.
.venv/bin/python -u scripts/train_sst2.py --method mezo --seed 0 \
  --output runs/replication/mezo-s0 --score-test
.venv/bin/python -u scripts/train_sst2.py --method zomuon --seed 0 \
  --output runs/replication/zomuon-s0 --score-test
.venv/bin/python -u scripts/train_sst2.py --method soft-variance --c 4 --seed 0 \
  --output runs/replication/soft-c4-s0 --score-test

# Later comparison; repeat with seeds 7 and 8.
.venv/bin/python -u scripts/train_sst2.py --method exploratory-variance --c 8 --seed 6 \
  --output runs/replication/variance-c8-s6
.venv/bin/python -u scripts/train_sst2.py --method energy-shape --c 8 --seed 6 \
  --output runs/replication/energy-shape-c8-s6
```

`soft-variance` also accepts `--c 0.25` and `--c 1`. `exploratory-variance`
accepts `--c 4`, `--c 8`, and `--c 16`. `energy-shape` uses `--c 8`.
Pass `--device cpu` explicitly for CPU runs; the reported results used MPS.
Repeat the same command to resume a paused trajectory. Always choose a new
output directory when changing settings or seeds.

These are fresh fixed-settings replications. They do not replay the original
staged screening, reuse, or continuation of old trajectories. The latter
comparison in the paper uses 20,000 **retained** forwards; if an interruption
discards work in a fresh run, its **charged** budget can end with fewer retained
forwards. Inspect `tasks/seed_<seed>/complete.json` for the exact counters and
validation traces. Fixed seeds, pins, and settings make the protocol repeatable;
weights, scores, and timing need not match exactly on another device or
software environment. Use the saved evidence for the exact published numbers.

### Repeat an alignment measurement

The single-run ZO-Muon command retains the diagnostic checkpoints for seeds
0–2. `tasks/seed_<seed>/complete.json` lists their paths under
`diagnostic_checkpoints`. Use one of those paths in the command below. It
measures update alignment against the gradient of the next saved minibatch
and writes a JSON with the alignment metrics and matrix statistics; it does
not apply an update or use the held-out split.

```sh
.venv/bin/python scripts/measure_alignment.py \
  --checkpoint runs/replication/zomuon-s0/tasks/seed_0/attempts/attempt_0000/initial.pt \
  --output runs/replication/zomuon-s0-initial-alignment.json
```

Run this on a checkpoint you generated and trust. The numerical implementation
is in `src/cs182_project/`. The paper's archived alignment, damping-error, and
timing exhibits rebuild without running this command.

## Tests

After `uv sync`, run `.venv/bin/python -m pytest -q tests paper/tests`. The tests
use small fixtures and do not run OPT-125M. Data- and tokenizer-backed tests
skip until their inputs are cached; MPS-specific tests skip when MPS is absent.
See [third-party notices](THIRD_PARTY_NOTICES.md) for code sources and licenses.
