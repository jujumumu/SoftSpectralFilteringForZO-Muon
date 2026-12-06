#!/usr/bin/env python3
"""Build the paper figures from saved scalar results; never load a model.

Run from any directory. See paper/FIGURES.md for protocols and dependencies.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import statistics
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("mezo", "zomuon", "soft_c4")
TRAINING_METHODS = ("mezo", "zomuon", "soft_c0.25", "soft_c1", "soft_c4")
LABELS = {
    "mezo": "MeZO", "zomuon": "ZO-Muon", "soft_c0.25": "Soft ($c=0.25$)",
    "soft_c1": "Soft ($c=1$)", "soft_c4": "Soft ($c=4$)",
}
COLORS = {
    "mezo": "#0072B2", "zomuon": "#D55E00", "soft_c0.25": "#6B58A4",
    "soft_c1": "#555555", "soft_c4": "#009E73",
}
TRAINING_RAW = "results/e1/sst2/training_curves.csv"
TRAINING_ARCHIVE = "paper/figure_inputs/e1_training_steps.csv.gz"
TRAINING_PROVENANCE = "paper/figure_inputs/e1_training_steps_provenance.json"
TRAINING_FIELDS = (
    "config", "seed", "attempt_segment", "training_forwards", "update", "loss", "loss_kind",
    "batch_size",
)
INPUTS = {
    "learning": "results/e1/sst2/validation_curves.csv",
    "followup": "results/followup/sst2/primary_endpoints.csv",
    "confirmation": "results/confirmation/sst2/primary_endpoints.csv",
    "timing": "results/followup/sst2/matched_window_runtime.csv",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def number(text: str, field: str, *, probability: bool = False) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid numeric {field}: {text!r}") from error
    require(math.isfinite(value) and value >= 0, f"Invalid {field}: {text!r}")
    require(not probability or value <= 1, f"{field} must be in [0, 1]")
    return value


def integer(text: str, field: str) -> int:
    try:
        return int(text)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid integer {field}: {text!r}") from error


def read_csv(root: Path, relative: str, columns: set[str]) -> tuple[list[dict], str]:
    path = root / relative
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    require(columns <= set(reader.fieldnames or []), f"Missing columns in {relative}: {columns}")
    rows = list(reader)
    require(bool(rows), f"Empty CSV: {relative}")
    require(all(None not in row for row in rows), f"Malformed CSV row in {relative}")
    return rows, hashlib.sha256(raw).hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_training_source(root: Path) -> None:
    """Project the large E1 report CSV to publishable, deterministic scalar evidence."""
    source = root / TRAINING_RAW
    target = root / TRAINING_ARCHIVE
    provenance = root / TRAINING_PROVENANCE
    digest = file_sha256(source)
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".training-source-", dir=target.parent) as temp:
        archive = Path(temp) / target.name
        receipt = Path(temp) / provenance.name
        with (source.open(newline="", encoding="utf-8-sig") as stream,
              archive.open("wb") as binary,
              gzip.GzipFile(filename="", fileobj=binary, mode="wb", mtime=0) as compressed,
              io.TextIOWrapper(compressed, encoding="utf-8", newline="") as output):
            reader = training_reader(stream)
            writer = csv.DictWriter(output, fieldnames=TRAINING_FIELDS, lineterminator="\n")
            writer.writeheader()
            for row in reader:
                writer.writerow({column: row[column] for column in TRAINING_FIELDS})
        with gzip.open(archive, "rt", encoding="utf-8", newline="") as stream:
            points, _ = training_data(training_reader(stream))
        require(file_sha256(source) == digest, f"Source changed while reading {source}")
        receipt.write_text(json.dumps({
            "source": TRAINING_RAW, "source_sha256": digest,
            "archive": TRAINING_ARCHIVE, "archive_sha256": file_sha256(archive),
            "columns": list(TRAINING_FIELDS),
            "step_rows": sum(point["n_steps"] for point in points),
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        archive.replace(target)
        receipt.replace(provenance)
    print(f"Exported {target} and its provenance")


def training_reader(stream: io.TextIOBase) -> csv.DictReader:
    reader = csv.DictReader(stream)
    require(set(TRAINING_FIELDS) <= set(reader.fieldnames or []), "Missing training-curve columns")
    return reader


def training_data(rows: Iterable[dict], *, budget: int = 20000,
                  bin_width: int = 1000) -> tuple[list[dict], list[dict]]:
    """Use valid completed steps from each run, then summarize independent seeds."""
    seeds = (0, 1, 2)
    steps = {method: 2 if method == "mezo" else 5 for method in TRAINING_METHODS}
    require(bin_width > 0 and budget >= bin_width and budget % bin_width == 0
            and all(bin_width % cost == 0 for cost in steps.values()), "Invalid forward-bin grid")
    grid = {(method, seed): set() for method in TRAINING_METHODS for seed in seeds}
    bins = {(method, seed, end): [] for method, seed in grid
            for end in range(bin_width, budget + 1, bin_width)}
    for row in rows:
        require(None not in row and all(row[column] is not None for column in TRAINING_FIELDS),
                "Malformed training row")
        method, seed = row["config"], integer(row["seed"], "training seed")
        run = method, seed
        require(run in grid, f"Unexpected training run: {run}")
        require(integer(row["attempt_segment"], "attempt segment") == 0,
                f"Cannot present replayed training steps as one trajectory: {run}")
        position = integer(row["training_forwards"], "training forwards")
        update = integer(row["update"], "update")
        require(0 < position <= budget and position == update * steps[method],
                f"Invalid training-forward position or update: {run}, {position}, {update}")
        require(update not in grid[run], f"Duplicate training update: {run}, {update}")
        grid[run].add(update)
        batch_size = integer(row["batch_size"], "training batch size")
        require(batch_size in (8, 16), f"Unexpected training batch size: {run}, {batch_size}")
        # There are 1,000 examples, split into 62 batches of 16 and one of 8 per epoch.
        require(batch_size == (8 if update % 63 == 0 else 16),
                f"Unexpected last-batch position: {run}, {update}, {batch_size}")
        kind = "mean of positive/negative probes" if method == "mezo" else "shared center"
        require(row["loss_kind"] == kind, f"Unexpected logged training loss definition: {run}")
        end = ((position - 1) // bin_width + 1) * bin_width
        bins[method, seed, end].append((batch_size, number(row["loss"], "minibatch CE")))
    for (method, seed), updates in grid.items():
        require(len(updates) == budget // steps[method],
                f"Incomplete training update grid: {method}, seed {seed}")

    points, summary = [], []
    for method in TRAINING_METHODS:
        kind = "perturbed_pair_mean" if method == "mezo" else "unperturbed_center"
        for end in range(bin_width, budget + 1, bin_width):
            means = []
            for seed in seeds:
                values = bins[method, seed, end]
                examples = sum(batch_size for batch_size, _ in values)
                mean = math.fsum(batch_size * loss for batch_size, loss in values) / examples
                means.append(mean)
                points.append({
                    "method": method, "loss_measurement": kind, "seed": seed,
                    "start_exclusive": end - bin_width, "end_inclusive": end,
                    "n_steps": len(values), "n_example_observations": examples,
                    "candidate_ce_weighted_mean": mean,
                })
            summary.append({
                "method": method, "loss_measurement": kind, "start_exclusive": end - bin_width,
                "end_inclusive": end, "n_seeds": len(seeds),
                "candidate_ce_mean": statistics.mean(means),
                "candidate_ce_sample_sd": statistics.stdev(means),
            })
    return points, summary


def learning_data(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Require all 21 scheduled evaluations for each of three named E1 seeds."""
    points = {}
    for row in rows:
        method = row["config"]
        if method not in METHODS:
            continue
        seed = integer(row["seed"], "seed")
        position = integer(row["training_forwards"], "training_forwards")
        key = method, seed, position
        require(key not in points, f"Duplicate learning observation: {key}")
        points[key] = {
            "method": method, "seed": seed, "training_forwards": position,
            "accuracy_percent": 100 * number(row["accuracy"], "accuracy", probability=True),
            "candidate_ce": number(row["loss"], "loss"),
        }
    expected = {(m, s, p) for m in METHODS for s in (0, 1, 2) for p in range(0, 20001, 1000)}
    require(set(points) == expected,
            f"Incomplete/unexpected E1 grid: missing={sorted(expected - points.keys())}; "
            f"extra={sorted(points.keys() - expected)}")
    summary = []
    for method in METHODS:
        for position in range(0, 20001, 1000):
            group = [points[method, seed, position] for seed in (0, 1, 2)]
            result = {"method": method, "training_forwards": position, "n_seeds": 3}
            for metric in ("accuracy_percent", "candidate_ce"):
                values = [row[metric] for row in group]
                result[f"{metric}_mean"] = statistics.mean(values)
                result[f"{metric}_sample_sd"] = statistics.stdev(values)
            summary.append(result)
    return [points[key] for key in sorted(points)], summary


def damping_data(followup: list[dict], confirmation: list[dict]) -> tuple[list[dict], list[dict]]:
    """Use fixed-budget validation endpoints, never best-checkpoint or test scores."""
    points = {}

    def add(condition: str, seed: int, accuracy: str, ce: str) -> None:
        c = int(condition.removeprefix("variance_c"))
        key = c, seed
        require(key not in points, f"Duplicate damping endpoint: {key}")
        points[key] = {
            "coefficient": c, "seed": seed, "training_forwards": 20000,
            "validation_accuracy_percent": 100 * number(accuracy, "accuracy", probability=True),
            "validation_candidate_ce": number(ce, "CE"),
        }

    conditions = {"variance_c4", "variance_c8", "variance_c16"}
    for row in followup:
        if row["row_type"] != "seed" or row["key"] not in conditions:
            continue
        require(row["status"] in {"complete", "reused"}, "Incomplete follow-up endpoint")
        require(integer(row["seed"], "seed") in (6, 7), "Unexpected follow-up seed")
        require(integer(row["target_forwards"], "target") == 20000, "Wrong endpoint budget")
        require(integer(row["selected_position"], "position") == 20000,
                "Expected fixed endpoint, not a selected checkpoint")
        add(row["key"], integer(row["seed"], "seed"), row["accuracy"], row["loss"])
    for row in confirmation:
        if row["condition"] not in conditions:
            continue
        require(integer(row["seed"], "seed") == 8, "Unexpected confirmation seed")
        require(integer(row["endpoint_training_forwards"], "endpoint") == 20000,
                "Wrong confirmation endpoint budget")
        add(row["condition"], 8, row["endpoint_validation_accuracy"], row["endpoint_validation_ce"])
    expected = {(c, s) for c in (4, 8, 16) for s in (6, 7, 8)}
    require(set(points) == expected, f"Expected nine damping endpoints, found {sorted(points)}")
    summary = []
    for c in (4, 8, 16):
        values = [points[c, seed]["validation_accuracy_percent"] for seed in (6, 7, 8)]
        summary.append({"coefficient": c, "n_seeds": 3,
                        "validation_accuracy_percent_mean": statistics.mean(values),
                        "validation_accuracy_percent_sample_sd": statistics.stdev(values)})
    return [points[key] for key in sorted(points)], summary


def timing_data(rows: list[dict]) -> list[dict]:
    """One seed's matched window; do not manufacture seed-level error bars."""
    points = {}
    for row in rows:
        method = row["key"]
        if method not in ("variance_c8", "energy_shape_c8") or row["seed"] != "7":
            continue
        require(method not in points, f"Duplicate timing observation: {method}, seed 7")
        require(row["status"] == "complete", "Incomplete timing run")
        for field, expected in {
            "window_start_exclusive": 6000, "window_end_inclusive": 20000,
            "observed_steps": 2800, "retained_observed_steps": 2800,
            "discarded_observed_steps": 0, "replayed_update_positions": 0,
        }.items():
            require(integer(row[field], field) == expected, f"Noncomparable timing {field}")
        stats = json.loads(row["step_seconds_per_forward"])
        require(stats["observed"] == 2800, "Timing summary has the wrong observation count")
        mean = number(stats["mean"], "mean seconds/forward")
        total = number(stats["sum"], "sum seconds/forward")
        require(mean > 0 and math.isclose(total, mean * 2800, rel_tol=1e-9),
                "Timing mean/sum/count disagree")
        points[method] = {
            "method": method, "seed": 7, "window_start_exclusive": 6000,
            "window_end_inclusive": 20000, "observed_updates": 2800,
            "mean_step_seconds_per_training_forward": mean,
            "uncertainty": "none: one seed per method; updates are not independent runs",
        }
    require(set(points) == {"variance_c8", "energy_shape_c8"}, "Missing matched timing pair")
    return [points[method] for method in ("variance_c8", "energy_shape_c8")]


def read_json(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def load_data(root: Path) -> tuple[dict, dict]:
    columns = {
        "learning": {"config", "seed", "training_forwards", "accuracy", "loss"},
        "followup": {"row_type", "key", "status", "seed", "target_forwards",
                     "selected_position", "accuracy", "loss"},
        "confirmation": {"condition", "seed", "endpoint_training_forwards",
                         "endpoint_validation_accuracy", "endpoint_validation_ce"},
        "timing": {"key", "seed", "status", "window_start_exclusive", "window_end_inclusive",
                   "observed_steps", "retained_observed_steps", "discarded_observed_steps",
                   "replayed_update_positions", "step_seconds_per_forward"},
    }
    data, hashes = {}, {}
    for key, relative in INPUTS.items():
        data[key], hashes[relative] = read_csv(root, relative, columns[key])
    learning, learning_summary = learning_data(data["learning"])
    damping, damping_summary = damping_data(data["followup"], data["confirmation"])
    timing = timing_data(data["timing"])
    provenance, hashes[TRAINING_PROVENANCE] = read_json(root / TRAINING_PROVENANCE)
    compressed = (root / TRAINING_ARCHIVE).read_bytes()
    hashes[TRAINING_ARCHIVE] = hashlib.sha256(compressed).hexdigest()
    require(provenance["archive"] == TRAINING_ARCHIVE and provenance["source"] == TRAINING_RAW
            and provenance["columns"] == list(TRAINING_FIELDS)
            and provenance["archive_sha256"] == hashes[TRAINING_ARCHIVE],
            "Training archive is not the recorded compact export")
    with gzip.open(io.BytesIO(compressed), "rt", encoding="utf-8", newline="") as stream:
        training, training_summary = training_data(training_reader(stream))
    require(sum(point["n_steps"] for point in training) == provenance["step_rows"],
            "Training archive row count does not match its receipt")
    return {"learning_points": learning, "learning_summary": learning_summary,
            "training_loss_points": training, "training_loss_summary": training_summary,
            "damping_points": damping, "damping_summary": damping_summary,
            "timing": timing}, hashes


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_figures(data: dict, output: Path) -> str:
    # Import only after validating data. Keep rendering headless and cache portable.
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cs182-matplotlib"))
    try:
        import matplotlib
    except ImportError as error:
        raise ValueError(
            "Matplotlib is missing. Install paper/requirements-figures.txt"
        ) from error
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    plt.rcParams.update({
        "font.family": "serif", "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 220,
    })

    def finish(fig, stem):
        fig.savefig(output / f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(output / f"{stem}.png")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7))
    fig.subplots_adjust(left=.09, right=.97, bottom=.19, top=.75, wspace=.33)
    for ax, metric, ylabel, title in zip(
        axes, ("accuracy_percent", "candidate_ce"),
        ("Validation accuracy (%)", "Validation classification CE"),
        ("(a) Accuracy", "(b) Loss"), strict=True,
    ):
        for method, style in zip(METHODS, ("-", "--", "-."), strict=True):
            group = [row for row in data["learning_summary"] if row["method"] == method]
            x = [row["training_forwards"] for row in group]
            y = [row[f"{metric}_mean"] for row in group]
            sd = [row[f"{metric}_sample_sd"] for row in group]
            ax.plot(x, y, style, color=COLORS[method], label=LABELS[method], linewidth=1.6)
            ax.fill_between(x, [a-b for a, b in zip(y, sd, strict=True)],
                            [a+b for a, b in zip(y, sd, strict=True)],
                            color=COLORS[method], alpha=.13, linewidth=0)
        ax.set(xlim=(0, 20000), xlabel="Training forward evaluations", ylabel=ylabel, title=title)
        ax.set_xticks([0, 5000, 10000, 15000, 20000], ["0", "5k", "10k", "15k", "20k"])
        ax.grid(axis="y", alpha=.18, linewidth=.6)
    axes[0].set_ylim(50, 90)
    axes[1].set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(.5, 1.0))
    finish(fig, "figure1_learning_curves")

    fig, ax = plt.subplots(figsize=(3.35, 2.7))
    fig.subplots_adjust(left=.17, right=.97, bottom=.2, top=.79)
    summary = data["damping_summary"]
    ax.errorbar([row["coefficient"] for row in summary],
                [row["validation_accuracy_percent_mean"] for row in summary],
                yerr=[row["validation_accuracy_percent_sample_sd"] for row in summary],
                color="#222222", fmt="D", markersize=3, capsize=4, linewidth=1.1,
                label="Mean ± sample SD", zorder=0)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator([4, 8, 16]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(xlim=(3, 21), ylim=(81, 90), xlabel="Variance damping coefficient $c$",
           ylabel="20k validation accuracy (%)", title="Damping sensitivity")
    ax.grid(axis="y", alpha=.18, linewidth=.6)
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    finish(fig, "figure2_damping_sensitivity")
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True)
    fig.subplots_adjust(left=.095, right=.97, bottom=.19, top=.76, wspace=.14)
    for ax, methods, title in zip(
        axes, (("mezo",), TRAINING_METHODS[1:]),
        ("(a) Perturbed-pair loss", "(b) Unperturbed-center loss"), strict=True,
    ):
        for method, style in zip(methods, ("-", "--", ":", "-."), strict=False):
            group = [row for row in data["training_loss_summary"] if row["method"] == method]
            # Plot the window mean at its midpoint. There is no measurement at zero.
            x = [(row["end_inclusive"] + row["start_exclusive"]) / 2 for row in group]
            y = [row["candidate_ce_mean"] for row in group]
            sd = [row["candidate_ce_sample_sd"] for row in group]
            ax.plot(x, y, style, color=COLORS[method], label=LABELS[method], linewidth=1.6)
            ax.fill_between(x, [m - d for m, d in zip(y, sd, strict=True)],
                            [m + d for m, d in zip(y, sd, strict=True)],
                            color=COLORS[method], alpha=.13, linewidth=0)
        ax.set(xlim=(0, 20000), ylim=(0, None), xlabel="Training forward evaluations", title=title)
        ax.set_xticks([0, 5000, 10000, 15000, 20000], ["0", "5k", "10k", "15k", "20k"])
        ax.grid(axis="y", alpha=.18, linewidth=.6)
    axes[0].set_ylabel("Training classification CE")
    mezo_handles, mezo_labels = axes[0].get_legend_handles_labels()
    center_handles, center_labels = axes[1].get_legend_handles_labels()
    fig.legend(mezo_handles + center_handles, mezo_labels + center_labels,
               loc="upper center", ncol=5,
               frameon=False, bbox_to_anchor=(.5, 1.0))
    finish(fig, "figureA1_training_loss")
    return matplotlib.__version__


def captions(data: dict) -> str:
    t = [row["mean_step_seconds_per_training_forward"] for row in data["timing"]]
    reduction = 100 * (1 - t[1] / t[0])
    return f"""# Proposed figure captions

Figure 1. Learning curves for full-parameter OPT-125M fine-tuning on SST-2.
Lines show means and shaded bands show ± one sample standard deviation (ddof=1)
across training seeds 0–2 on the same 500-example validation split. Bands describe
training-randomness variability on fixed data, not confidence intervals. Accuracy
and candidate-normalized classification CE are evaluated at each scheduled point;
no smoothing is applied. Both axes use linear scales. The accuracy axis starts at
50% to show variation near and above chance. Soft c=4 was selected using validation;
these curves do not show held-out test accuracy or three independent data splits.
The runs continue for the complete budget; final test tables use validation-selected
checkpoints, which can precede the last point on these curves.

Figure 2. Exploratory damping sensitivity. Points and error bars show the mean ±
sample standard deviation across seeds 6–8 for validation accuracy at 20,000
retained training forwards under variance c=4,8,16. Seed 8 at c=8 used 110 extra
training forwards in recovery. The base-2 log coefficient axis gives
equal spacing to doublings; only measured coefficients are plotted, with no fitted
optimum. The accuracy axis starts at 81%. Results are exploratory and use the same
validation split repeatedly; they are separate from original E1 seeds 0–2 and from
test scoring. Error bars describe training-randomness variation on fixed data;
they are not confidence intervals.

Appendix Figure A1. Logged training classification cross-entropy for all original
E1 configurations, with three seeds (0–2) per configuration. MeZO logs the mean
of two perturbed losses on the same minibatch; ZO-Muon and the soft runs log loss
at the unperturbed weights before each update. These measurements are shown in
separate panels and should not be used to rank MeZO against the center losses.
Steps ending in each 1,000-forward window are averaged within seed with minibatch
size as weight, then plotted at the window midpoint. Lines are means and shaded
bands are ± one sample standard deviation across the three seed means; they are
not confidence intervals. Both axes are linear and panels share a zero-based
vertical scale. Each window contains 500 MeZO updates or 200 ZO-Muon/soft updates
per seed because those methods use two or five training forwards per update,
respectively. Validation, test and diagnostic model calls are excluded.

## Proposed runtime sentence (not a figure caption)

In seed 7's matched 6k–20k-forward window, energy-and-shape c8 reduced mean recorded
step time per training forward from {t[0]:.3f} s to {t[1]:.3f} s ({reduction:.1f}%),
an observational comparison subject to session and background-load effects.

Supporting details for the appendix: each method contributed 2,800 recorded updates,
with five training forwards per update. Step time includes statistics, solver and
scheduled basis work, but excludes validation/checkpoint time outside the step
region. This is one seed per method, so updates are not independent experimental
replicates. This is not end-to-end speedup or speedup over ZO-Muon, and it does not
establish equal accuracy. Exact times remain in timing.csv.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, help="Default: <repo>/paper/figures")
    parser.add_argument("--export-training-source", action="store_true",
                        help="Refresh the compact scalar archive from the full E1 training CSV")
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    output = (args.output_dir or root / "paper/figures").resolve()
    try:
        if args.export_training_source:
            require(args.output_dir is None, "Do not pass --output-dir to --export-training-source")
            export_training_source(root)
            return 0
        require(output != root, "Output directory must not be the repository root")
        for name in ("results", "data", "src", "scripts", "tests", "configs", "paper/submission 1",
                     "paper/figure_inputs"):
            require(not output.is_relative_to((root / name).resolve()),
                    f"Cannot write figures under {name}/")
        data, hashes = load_data(root)
        output.mkdir(parents=True, exist_ok=True)
        # Stage outputs so a failed build does not replace a previously complete bundle.
        with tempfile.TemporaryDirectory(prefix=".figure-build-", dir=output) as temporary:
            stage = Path(temporary)
            version = plot_figures(data, stage)
            for name, rows in data.items():
                write_csv(stage / f"{name}.csv", rows)
            (stage / "CAPTIONS.md").write_text(captions(data), encoding="utf-8")
            manifest = {
                "schema": "cs182-paper-figures-v2", "model_calls": 0,
                "inputs_sha256": hashes, "generator_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()).hexdigest(),
                "python_version": sys.version.split()[0], "matplotlib_version": version,
                "figure1_seeds": [0, 1, 2], "figure2_damping_seeds": [6, 7, 8],
                "figure2_timing_seeds": [7], "figure2_has_timing_panel": False,
                "appendix_training_seeds": [0, 1, 2],
                "appendix_training_bin_width_forwards": 1000,
                "uncertainty": "sample SD; ddof=1; not CI",
                "outputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted(stage.iterdir())},
            }
            (stage / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True)+"\n", encoding="utf-8")
            for path in sorted(stage.iterdir()):
                path.replace(output / path.name)
        print(f"Generated three figures, plot data and captions in {output}")
        print("No model calls. Original paper and experiment artifacts were not modified.")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Figure generation failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
