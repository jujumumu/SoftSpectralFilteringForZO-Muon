"""Frozen exploratory inventory and exact endpoint constrained promotion policy."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .core import digest


@dataclass(frozen=True)
class Candidate:
    key: str
    family: str
    coefficient: float
    matrix_learning_rate: float = 0.03

    def __post_init__(self):
        family = self.family
        values = {
            "variance": (0.25, 1, 4, 8, 16, 32, 64, 128),
            "energy": (1, 4, 16, 64),
            "ema": (1, 4, 16, 64),
            "rate_control": (4, 16),
        }
        if (
            family not in values
            or isinstance(self.coefficient, bool)
            or self.coefficient not in values[family]
            or isinstance(self.matrix_learning_rate, bool)
            or self.matrix_learning_rate
            not in ((0.01, 0.06) if family == "rate_control" else (0.03,))
        ):
            raise ValueError("Invalid exploration family/coefficient/rate")
        object.__setattr__(self, "coefficient", float(self.coefficient))
        object.__setattr__(self, "matrix_learning_rate", float(self.matrix_learning_rate))
        prefix = {
            "variance": "variance_c",
            "energy": "energy_alpha",
            "ema": "ema_c",
            "rate_control": "rate_c",
        }[family]
        expected = prefix + format(self.coefficient, "g")
        if family == "rate_control":
            expected += "_eta" + format(self.matrix_learning_rate, "g")
        if self.key != expected:
            raise ValueError("Noncanonical candidate key")

    def to_dict(self):
        return asdict(self)


CANDIDATES = tuple(
    [Candidate(f"variance_c{c:g}", "variance", float(c)) for c in (0.25, 1, 4, 8, 16, 32, 64, 128)]
    + [Candidate(f"energy_alpha{c}", "energy", float(c)) for c in (1, 4, 16, 64)]
    + [Candidate(f"ema_c{c}", "ema", float(c)) for c in (1, 4, 16, 64)]
    + [
        Candidate(f"rate_c{c}_eta{eta:g}", "rate_control", float(c), eta)
        for c in (4, 16)
        for eta in (0.01, 0.06)
    ]
)
BY_KEY = {c.key: c for c in CANDIDATES}
ORDER = ("variance_c4",) + tuple(c.key for c in CANDIDATES if c.key != "variance_c4")


@dataclass(frozen=True)
class Schedule:
    a: int = 2000
    b: int = 6000
    c: int = 20000
    d: int = 6000
    validation: int = 1000
    recovery: int = 200
    pilot: int = 100

    def __post_init__(self):
        if (
            any(type(v) is not int or v <= 0 or v % 5 for v in asdict(self).values())
            or not self.pilot <= self.a <= self.b <= self.c
            or any(v % self.validation for v in (self.a, self.b, self.c, self.d))
            or self.recovery > 200
        ):
            raise ValueError("Invalid fixed schedule")

    def nominal(self, validation_examples=500, batch_examples=16):
        forwards = 20 * self.a + 8 * (self.b - self.a) + 4 * (self.c - self.b) + 3 * self.d
        passes = forwards // self.validation + 23
        return {
            "training_forwards": forwards,
            "updates": forwards // 5,
            "validation_passes": passes,
            "validation_forwards": passes * math.ceil(validation_examples / batch_examples),
            "trajectories": 23,
            "endpoints": 35,
        }


class GateBlocked(ValueError):
    """A frozen category or mandatory reference lacks eligible evidence."""


def promote(stage: str, endpoints: list[dict], *, target: int, expected_keys: list[str]):
    if stage not in ("A", "B", "C"):
        raise ValueError("No promotion after D")
    if len(set(expected_keys)) != len(expected_keys):
        raise ValueError("Duplicate cohort key")
    if len(endpoints) != len(expected_keys) or {r["key"] for r in endpoints} != set(expected_keys):
        raise ValueError("Incomplete or duplicate stage evidence")
    eligible, excluded = [], []
    for row in endpoints:
        key = row["key"]
        if row["stage"] != stage or row["target_forwards"] != target or row["seed"] != 6:
            raise ValueError("Promotion requires same exact stage endpoint/seed")
        if row["candidate"] != BY_KEY[key].to_dict():
            raise ValueError("Candidate identity mismatch")
        if row["status"] == "failed":
            excluded.append({"key": key, "reason": row.get("error", "numerical failure")})
            continue
        m = row["validation"]
        if (
            row["status"] != "complete"
            or m.get("retained_training_forwards") != target
            or not math.isfinite(m["accuracy"])
            or not 0 <= m["accuracy"] <= 1
            or not math.isfinite(m["loss"])
            or m["loss"] < 0
        ):
            raise ValueError("Invalid endpoint validation")
        eligible.append(row)
    ranked = sorted(
        eligible, key=lambda r: (-r["validation"]["accuracy"], r["validation"]["loss"], r["key"])
    )
    selected = []

    def take(rows, count):
        available = [r for r in rows if r["key"] not in selected]
        if len(available) < count:
            raise GateBlocked(f"{stage}: required slot lacks eligible candidates")
        selected.extend(r["key"] for r in available[:count])

    take([r for r in ranked if r["key"] == "variance_c4"], 1)
    extended = [
        r
        for r in ranked
        if BY_KEY[r["key"]].family == "variance" and BY_KEY[r["key"]].coefficient > 4
    ]
    take(extended, 2 if stage == "A" else 1)
    if stage == "A":
        take([r for r in ranked if BY_KEY[r["key"]].family == "variance"], 1)
        for family, count in [("energy", 2), ("ema", 1), ("rate_control", 1)]:
            take([r for r in ranked if BY_KEY[r["key"]].family == family], count)
    elif stage == "B":
        reps = []
        for family in ("energy", "ema", "rate_control"):
            rows = [r for r in ranked if BY_KEY[r["key"]].family == family]
            if not rows:
                raise GateBlocked(f"B: no eligible {family} representative")
            reps.append(rows[0])
        take(
            sorted(
                reps,
                key=lambda r: (-r["validation"]["accuracy"], r["validation"]["loss"], r["key"]),
            ),
            2,
        )
    else:
        take([r for r in ranked if BY_KEY[r["key"]].family != "variance"], 1)
    return {
        "schema": "exploration-decision-v1",
        "stage": stage,
        "target_forwards": target,
        "tie_policy": "accuracy desc, loss asc, canonical key asc; exact floats",
        "selected": selected,
        "ranked": ranked,
        "exclusions": excluded,
        "input_sha256": digest(endpoints),
    }
