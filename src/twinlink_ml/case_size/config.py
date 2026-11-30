"""Settings of the case-size study, loaded from ``conf/case_size/case_size.yaml``.

The box of the eight inputs of Befund 121, its admissibility rule, ties and tree settings are
taken from the case-ranking configuration unchanged; the fingerprint covers both files.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from twinlink_ml.case_ranking.config import CaseRankingConfig
from twinlink_ml.case_ranking.config import load_config as load_ranking_config
from twinlink_ml.case_ranking.space import Interval

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "MAIN_VARIANT",
    "SET_NAMES",
    "CaseSizeConfig",
    "load_config",
    "variant_name",
]

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = REPO_ROOT / "conf" / "case_size" / "case_size.yaml"
SET_NAMES: tuple[str, ...] = ("box", "test")
"""``box`` and the own stream ``test``, on which every reading is read."""
MAIN_VARIANT = "main"


def variant_name(factor: float) -> str:
    """Name of the variant with both circuits times ``factor``."""
    return f"circuits_x{factor:g}"


@dataclass(frozen=True)
class CaseSizeConfig:
    """Study settings; ``ranking`` holds what is taken over from Befund 121."""

    ranking: CaseRankingConfig
    size_ratio: Interval
    circuit_factors: tuple[float, ...]
    seed: int
    points: dict[str, int]
    hit_rate_reading: float
    size_classes: int
    usable_ratio_edges: tuple[float, ...]
    control_points: int
    rebuild_tolerance: float
    scale_tolerance: float
    chunk_points: int
    max_workers: int
    dry_run_points_per_chunk: int
    raw: dict[str, Any] = field(repr=False, compare=False)

    def set_seed(self, name: str) -> int:
        return self.seed + {"box": 0, "test": 100}[name]

    def variants(self, name: str) -> tuple[str, ...]:
        """Circuit variants of a set: the main one, and on the test stream the factors."""
        if name != "test":
            return (MAIN_VARIANT,)
        return (MAIN_VARIANT, *(variant_name(f) for f in self.circuit_factors))

    def factor(self, variant: str) -> float:
        """Factor on both circuit flows in ``variant``."""
        if variant == MAIN_VARIANT:
            return 1.0
        return next(f for f in self.circuit_factors if variant_name(f) == variant)

    @property
    def fingerprint(self) -> str:
        text = json.dumps({"case_size": self.raw, "case_ranking": self.ranking.raw}, sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> CaseSizeConfig:
    """Read and check the study YAML (and the case-ranking YAML it builds on)."""
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    low, high = (float(v) for v in raw["size_ratio"])
    if not 0.0 < low < 1.0 < high:
        raise ValueError("the size ratio must span equal sizes")
    points = {name: int(raw["designs"][name]) for name in SET_NAMES}
    for n in points.values():
        if n & (n - 1):
            raise ValueError(f"{n} points: use powers of two (Sobol balance)")
    factors = tuple(float(f) for f in raw["circuit_factors"])
    if any(f <= 0.0 or f == 1.0 for f in factors):
        raise ValueError("circuit factors must be positive and differ from the main variant")
    edges = tuple(float(v) for v in raw["reading"]["usable_ratio_edges"])
    if list(edges) != sorted(edges) or edges[0] != 1.0:
        raise ValueError("usable_ratio_edges must increase from 1")
    return CaseSizeConfig(
        ranking=load_ranking_config(),
        size_ratio=Interval(low, high),
        circuit_factors=factors,
        seed=int(raw["designs"]["seed"]),
        points=points,
        hit_rate_reading=float(raw["reading"]["hit_rate"]),
        size_classes=int(raw["reading"]["size_classes"]),
        usable_ratio_edges=edges,
        control_points=int(raw["control"]["points"]),
        rebuild_tolerance=float(raw["control"]["rebuild_tolerance"]),
        scale_tolerance=float(raw["control"]["scale_tolerance"]),
        chunk_points=int(raw["run"]["chunk_points"]),
        max_workers=int(raw["run"]["max_workers"]),
        dry_run_points_per_chunk=int(raw["run"]["dry_run_points_per_chunk"]),
        raw=raw,
    )
