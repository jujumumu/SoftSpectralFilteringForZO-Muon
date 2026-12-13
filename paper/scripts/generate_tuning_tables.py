"""Build appendix tuning tables from completed SST-2 runs, without model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TRIAL_SEED = 5
TRIAL_BUDGET = 2000
FULL_SEEDS = (0, 1, 2)
FULL_BUDGET = 20000
E1 = Path("results/e1/sst2")
EXPLORATION = Path("results/exploration/sst2")
BASELINES = (
    ("mezo", "MeZO", Path("results/e0/mezo"), 1e-7),
    ("zomuon", "ZO-Muon", Path("results/e0/zomuon"), 0.01),
)
SOFT = tuple(
    (key, rf"Soft $c={c:g}$", E1 / "configs" / key, 0.01)
    for key, c in (("soft_c0.25", 0.25), ("soft_c1", 1.0), ("soft_c4", 4.0))
)
STAGES = ("A", "B", "C", "D")
EXPLORATION_GRID = {
    "variance": ((0.25, 1, 4, 8, 16, 32, 64, 128), (0.03,)),
    "energy": ((1, 4, 16, 64), (0.03,)),
    "ema": ((1, 4, 16, 64), (0.03,)),
    "rate_control": ((4, 16), (0.01, 0.06)),
}


def require(condition: bool, where: Path | str, message: str) -> None:
    if not condition:
        raise ValueError(f"{where}: {message}")


def fingerprint(record: dict) -> str:
    encoded = json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_record(path: Path, *, sealed: bool = True) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    if sealed:
        seal = record.pop("record_sha256", None)
        require(seal == fingerprint(record), path, "missing or invalid record seal")
    return record


def metrics(row: dict, where: Path | str) -> tuple[float, float]:
    accuracy, loss = row["accuracy"], row["loss"]
    require(math.isfinite(accuracy) and 0 <= accuracy <= 1, where, "invalid accuracy")
    require(math.isfinite(loss) and loss >= 0, where, "invalid cross-entropy")
    return accuracy, loss


def display(score: tuple[float, float], *, bold: bool = False, decimals: int = 1) -> str:
    result = f"{score[0] * 100:.{decimals}f} / {score[1]:.4f}"
    return rf"\textbf{{{result}}}" if bold else result


def run(root: Path, task_id: str, seed: int, rate: float, budget: int) -> dict:
    path = root / "tasks" / task_id / "complete.json"
    record = read_record(path)
    spec = record["identity"]["spec"]
    require(
        (record["status"], record["task_id"], record["seed"], record["rate"])
        == ("complete", task_id, seed, rate),
        path,
        "unexpected run identity",
    )
    require(
        (spec["seed"], spec["budget"], spec["rate"]) == (seed, budget, rate),
        path,
        "unexpected run specification",
    )
    require(record["counters"]["training_forwards"] == budget, path, "unexpected spent budget")
    require(
        [row["training_forwards"] for row in record["history"]] == list(range(0, budget + 1, 1000)),
        path,
        "incomplete validation schedule",
    )
    for row in record["history"]:
        metrics(row, path)
    return record


def lr_rows(root: Path) -> tuple[list[str], dict[str, float]]:
    rows, winners = [], {}
    for key, name, relative, anchor in (*BASELINES, *SOFT):
        source = root / relative
        selection_path = source / "selection.json"
        selection = read_record(selection_path, sealed=False)
        rates = (anchor / 3, anchor, 3 * anchor)
        candidates = []
        for trial_i, rate in enumerate(rates):
            trial_id = f"trial_{trial_i}"
            record = run(source, trial_id, TRIAL_SEED, rate, TRIAL_BUDGET)
            accuracy, loss = metrics(record["history"][-1], source)
            candidates.append(
                {
                    "task_id": trial_id,
                    "rate": rate,
                    "final": {
                        "accuracy": accuracy,
                        "loss": loss,
                    },
                    "final_training_forwards": TRIAL_BUDGET,
                    "unused_training_budget": 0,
                    "input_hash": fingerprint(record),
                }
            )
        winner = min(
            candidates,
            key=lambda row: (
                -row["final"]["accuracy"],
                row["final"]["loss"],
                row["rate"],
            ),
        )
        require(
            selection["schema"] == "e0-selection-v1"
            and selection["budget"] == TRIAL_BUDGET
            and selection["candidates"] == candidates
            and selection["input_hashes"] == [row["input_hash"] for row in candidates]
            and selection["chosen_rate"] == winner["rate"]
            and selection["chosen_task_id"] == winner["task_id"],
            selection_path,
            "saved rate selection does not match completed trials",
        )
        winners[key] = winner["rate"]
        anchor_tex = r"$10^{-7}$" if key == "mezo" else r"$0.01$"
        cells = [
            display(metrics(row["final"], selection_path), bold=row == winner) for row in candidates
        ]
        rows.append(" & ".join([name, anchor_tex, *cells]))
    return rows, winners


def c_rows(root: Path, rates: dict[str, float]) -> list[str]:
    selection_path = root / E1 / "c_selection.json"
    selection = read_record(selection_path)
    candidates, hashes = [], {}
    for key, _, relative, _ in SOFT:
        coefficient = float(key.removeprefix("soft_c"))
        seed_metrics, hashes[key] = [], []
        for seed in FULL_SEEDS:
            record = run(root / relative, f"seed_{seed}", seed, rates[key], FULL_BUDGET)
            spec = record["identity"]["spec"]
            require(
                spec["c"] == coefficient and spec["configuration"] == key,
                relative,
                "incorrect soft configuration",
            )
            best = min(
                record["history"],
                key=lambda row: (
                    -row["accuracy"],
                    row["loss"],
                    row["training_forwards"],
                ),
            )
            require(record["best"] == best, relative, f"incorrect checkpoint selection for {seed}")
            accuracy, loss = metrics(best, relative)
            seed_metrics.append({"seed": seed, "accuracy": accuracy, "loss": loss})
            hashes[key].append(fingerprint(record))
        candidates.append(
            {
                "c": coefficient,
                "config": key,
                "mean_accuracy": statistics.mean(row["accuracy"] for row in seed_metrics),
                "mean_loss": statistics.mean(row["loss"] for row in seed_metrics),
                "seed_validation": seed_metrics,
            }
        )
    winner = min(
        candidates,
        key=lambda row: (
            -row["mean_accuracy"],
            row["mean_loss"],
            row["c"] != 1,
            row["c"],
        ),
    )
    require(
        selection["schema"] == "e1-c-selection-v1"
        and selection["task"] == "sst2"
        and selection["candidates"] == candidates
        and selection["input_hashes"] == hashes
        and selection["chosen_c"] == winner["c"]
        and selection["chosen_config"] == winner["config"],
        selection_path,
        "saved coefficient selection does not match full-run validation",
    )
    return [
        " & ".join(
            [
                f"${row['c']:g}$",
                *(display(metrics(m, selection_path)) for m in row["seed_validation"]),
                display((row["mean_accuracy"], row["mean_loss"]), bold=row == winner, decimals=2),
            ]
        )
        for row in candidates
    ]


def exploration_rows(root: Path) -> list[str]:
    source = root / EXPLORATION
    headers = {
        "variance": "Variance",
        "energy": "Energy",
        "ema": "EMA",
        "rate_control": "Variance (rate control)",
    }
    schedules = {"A": (6, 2000), "B": (6, 6000), "C": (6, 20000), "D": (7, 6000)}
    stage_files, selected = {}, {}
    for stage, (seed, budget) in schedules.items():
        stage_files[stage] = {}
        for path in sorted((source / "endpoints").glob(f"{stage}_*.json")):
            row = read_record(path)
            score = row["validation"]
            key = row["key"]
            require(
                path.name == f"{stage}_{key}.json"
                and row["stage"] == stage
                and row["seed"] == seed
                and row["target_forwards"] == budget
                and row["status"] == "complete"
                and score["category"] == "validation"
                and score["examples"] == 500
                and score["retained_training_forwards"] == budget
                and score["training_forwards"] == budget
                and score["correct"] / score["examples"] == score["accuracy"],
                path,
                "invalid screening endpoint identity or scope",
            )
            metrics(score, path)
            stage_files[stage][key] = row
        if stage != "D":
            path = source / "decisions" / f"{stage}.json"
            decision = read_record(path)
            ranked = sorted(
                stage_files[stage].values(),
                key=lambda row: (
                    -row["validation"]["accuracy"],
                    row["validation"]["loss"],
                    row["key"],
                ),
            )
            require(
                decision["stage"] == stage
                and decision["target_forwards"] == budget
                and decision["ranked"] == ranked
                and not decision["exclusions"]
                and len(set(decision["selected"])) == len(decision["selected"])
                and set(decision["selected"]) <= set(stage_files[stage]),
                path,
                "promotion record disagrees with screening endpoints",
            )
            selected[stage] = set(decision["selected"])
    for before, after in zip(STAGES, STAGES[1:]):
        require(
            selected[before] == set(stage_files[after]),
            source,
            f"actual stage {after} cohort differs from stage {before} promotions",
        )
    require(
        tuple(len(stage_files[s]) for s in STAGES) == (20, 8, 4, 3),
        source,
        "incomplete screening cohorts",
    )

    rows, expected = [], set()
    for family, (coefficients, rates) in EXPLORATION_GRID.items():
        for coefficient in coefficients:
            for rate in rates:
                symbol = r"\alpha" if family == "energy" else "c"
                label = rf"{headers[family]}, ${symbol}={coefficient:g}$"
                stem = {
                    "variance": "variance_c",
                    "energy": "energy_alpha",
                    "ema": "ema_c",
                    "rate_control": "rate_c",
                }[family]
                key = f"{stem}{coefficient:g}"
                if family == "rate_control":
                    key += f"_eta{rate:g}"
                expected.add(key)
                cells = []
                for stage in STAGES:
                    row = stage_files[stage].get(key)
                    if row is None:
                        cells.append("--")
                        continue
                    require(
                        row["candidate"]
                        == {
                            "key": key,
                            "coefficient": coefficient,
                            "family": family,
                            "matrix_learning_rate": rate,
                        },
                        source,
                        f"incorrect candidate identity for {stage} {key}",
                    )
                    cells.append(display(metrics(row["validation"], source)))
                rows.append(" & ".join([label, f"${rate:g}$", *cells]))
    require(expected == set(stage_files["A"]), source, "unexpected complete screening grid")
    return rows


def table(caption: str, label: str, alignment: str, header: str, rows: list[str]) -> str:
    return "\n".join(
        [
            "% Generated by paper/scripts/generate_tuning_tables.py; do not edit by hand.",
            r"\begin{table}[tbp]",
            r"\centering",
            r"\small",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\par\smallskip",
            rf"\begin{{tabular}}{{{alignment}}}",
            r"\toprule",
            header + r" \\",
            r"\midrule",
            *[row + r" \\" for row in rows],
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, help="Default: <repo-root>/paper/tables")
    args = parser.parse_args()
    output = args.output_dir or args.repo_root / "paper/tables"
    try:
        rate_rows, rates = lr_rows(args.repo_root)
        tables = {
            "tuning_learning_rates.tex": table(
                "Original learning-rate trials on SST-2. Scores are validation accuracy "
                "(\\%) / cross-entropy after 2,000 training forwards on tuning seed 5. "
                r"The anchor $\eta_0$ is the all-parameter rate for MeZO and the matrix rate for "
                r"ZO-Muon and soft. Their nonmatrix rate was fixed at $10^{-7}$. The same baseline "
                "trials serve the five-seed baseline study and the original comparison. "
                "Bold marks the rate selected for each row: higher "
                "accuracy, then lower cross-entropy, then smaller rate.",
                "tab:tuning-rates",
                "lrrrr",
                r"Method & Anchor $\eta_0$ & $\eta_0/3$ & $\eta_0$ & $3\eta_0$",
                rate_rows,
            ),
            "tuning_original_c.tex": table(
                "Original soft-coefficient selection. Cells report validation accuracy "
                "(\\%) / cross-entropy at each seed's selected checkpoint, not necessarily its "
                "20,000-forward endpoint. We chose each checkpoint by higher accuracy, then "
                "lower cross-entropy, then earlier position. The bold mean marks the selected "
                r"coefficient: higher mean accuracy, then lower mean cross-entropy, then $c=1$ "
                "and finally smaller $c$ for an exact tie. Held-out scores are not used here.",
                "tab:tuning-original-c",
                "lrrrr",
                "Coefficient & Seed 0 & Seed 1 & Seed 2 & Mean",
                c_rows(args.repo_root, rates),
            ),
            "tuning_exploratory_screen.tex": table(
                "Exploratory screening, separate from the original comparison. Cells report fixed endpoint validation "
                "accuracy (\\%) / cross-entropy. Seed 6 starts from pretrained weights and "
                "continues from 2k to 6k and 20k training forwards for promoted candidates. "
                "The last column is a "
                "fresh seed 7 check at 6k. Dashes mean a candidate was not run at that stage. "
                r"$\eta$ denotes matrix learning rate; $c$ and $\alpha$ multiply different "
                "damping estimates and are not interchangeable.",
                "tab:tuning-exploratory-screen",
                "lrrrrr",
                r"Family and value & $\eta$ & 2k, seed 6 & 6k, seed 6 & 20k, seed 6 & 6k, seed 7",
                exploration_rows(args.repo_root),
            ),
        }
        output.mkdir(parents=True, exist_ok=True)
        for name, text in tables.items():
            (output / name).write_text(text, encoding="utf-8", newline="\n")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(f"Wrote {len(tables)} tuning tables to {output}")


if __name__ == "__main__":
    main()
