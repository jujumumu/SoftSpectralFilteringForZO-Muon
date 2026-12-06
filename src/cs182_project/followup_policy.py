"""Frozen eight-slot/six-job follow-up; no adaptive selection."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .exploration_policy import Candidate


@dataclass(frozen=True)
class FollowupCandidate:
    key: str = "energy_shape_c8"
    family: str = "energy-shape-v1"
    coefficient: float = 8.0
    matrix_learning_rate: float = .03

    def __post_init__(self):
        if (self.key != "energy_shape_c8" or self.family != "energy-shape-v1"
                or isinstance(self.coefficient, bool) or self.coefficient != 8.
                or isinstance(self.matrix_learning_rate, bool) or self.matrix_learning_rate != .03):
            raise ValueError("Only frozen energy-shape-v1 c8/eta.03 is approved")
        object.__setattr__(self, "coefficient", float(self.coefficient))
        object.__setattr__(self, "matrix_learning_rate", float(self.matrix_learning_rate))

    def to_dict(self):
        return asdict(self)


BY_KEY = {f"variance_c{c}": Candidate(f"variance_c{c}", "variance", float(c))
          for c in (4, 8, 16)}
BY_KEY["energy_shape_c8"] = FollowupCandidate()


@dataclass(frozen=True)
class FollowupSchedule:
    target: int = 20000
    parent: int = 6000
    validation: int = 1000
    recovery: int = 200
    pilot: int = 100

    def __post_init__(self):
        if (any(type(v) is not int or v <= 0 or v % 5 for v in asdict(self).values())
                or not self.parent < self.target
                or self.parent % self.validation or self.target % self.validation
                or self.pilot >= self.validation or self.parent + self.pilot > self.target
                or self.recovery > 200):
            raise ValueError("Invalid follow-up schedule")

    def nominal(self, validation_examples=500, batch_examples=16):
        new = 3 * (self.target - self.parent) + 3 * self.target
        historical = 3 * self.parent + 2 * self.target
        new_passes = new // self.validation + 3
        old_passes = historical // self.validation + 5
        calls = math.ceil(validation_examples / batch_examples)
        return {
            "training_forwards": new, "updates": new // 5,
            "validation_passes": new_passes, "validation_forwards": new_passes * calls,
            "historical_training_forwards": historical,
            "historical_updates": historical // 5,
            "historical_validation_passes": old_passes,
            "historical_validation_forwards": old_passes * calls,
            "combined_training_forwards": new + historical,
            "combined_validation_passes": new_passes + old_passes,
            "combined_validation_forwards": (new_passes + old_passes) * calls,
            "jobs": 6, "results": 8,
        }


Schedule = FollowupSchedule


@dataclass(frozen=True)
class Job:
    key: str
    seed: int
    mode: str
    parent_endpoint: str | None
    start: int
    target: int

    @property
    def job_id(self):
        return f"{self.key}_seed{self.seed}"

    @property
    def candidate(self):
        return BY_KEY[self.key]

    @property
    def new_forwards(self):
        return self.target - self.start

    def to_dict(self):
        return {**asdict(self), "job_id": self.job_id, "candidate": self.candidate.to_dict()}


def jobs(schedule=None):
    s = schedule or FollowupSchedule()
    return tuple(Job(k, seed, mode, parent, start, s.target) for k, seed, mode, parent, start in (
        ("variance_c8", 7, "continuation", "D_variance_c8", s.parent),
        ("variance_c4", 7, "continuation", "D_variance_c4", s.parent),
        ("variance_c16", 6, "continuation", "B_variance_c16", s.parent),
        ("variance_c16", 7, "fresh", None, 0),
        ("energy_shape_c8", 6, "fresh", None, 0),
        ("energy_shape_c8", 7, "fresh", None, 0),
    ))


def reused(schedule=None):
    s = schedule or FollowupSchedule()
    return tuple(Job(f"variance_c{c}", 6, "reused", f"C_variance_c{c}", s.target, s.target)
                 for c in (4, 8))
