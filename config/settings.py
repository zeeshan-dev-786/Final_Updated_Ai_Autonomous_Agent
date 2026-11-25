"""Central configuration, group identity stamp, and twist parameters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
INSTANCE_PATH = CONFIG_DIR / "instance.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"

GROUP_MEMBERS: list[tuple[str, str]] = [
    ("MUHAMMAD TALHA", "486689"),
    ("Husnain Ishtiaq", "486683"),
    ("MUHAMMAD Zeeshan Muzaffar", "486680"),
]

CMS_IDS: list[str] = [cms for _, cms in GROUP_MEMBERS]

PROPOSED_THIRD_TWIST = "random_temporary_road_blocks"

# Twist 1: wind_drift (stochastic extra drift in a prevailing wind direction)
WIND_DIRECTION = (0, 1)  # East (+col) prevailing wind
WIND_DRIFT_PROBABILITY = 0.15  # Probability of +1 wind-direction drift on open terrain

# Twist 2: one_way_streets (deterministic directional road lanes)
ONE_WAY_FRACTION = 0.20  # Fraction of road cells designated as one-way streets

# Twist 3 (Proposed): random_temporary_road_blocks
TEMP_BLOCK_PROB_PER_STEP = 0.25  # Chance of spawning a new temporary block per step
TEMP_BLOCK_MAX_ACTIVE = 3        # Maximum simultaneous temporary road blocks
TEMP_BLOCK_DURATION = 5          # Number of time steps each block remains closed


def stamp(members: list[tuple[str, str]] | None = None) -> str:
    """Return the required single-line group stamp with full names and CMS IDs."""
    target = members if members is not None else GROUP_MEMBERS
    return " | ".join(f"{name} ({cms})" for name, cms in target)


def load_instance(instance_path: Path | None = None) -> tuple[dict[str, Any], np.ndarray]:
    """Load the saved JSON instance configuration and corresponding NumPy grid."""
    path = instance_path or INSTANCE_PATH
    with path.open("r", encoding="utf-8") as f:
        instance = json.load(f)
    grid_path = path.parent / f"grid_{instance['instance_id']}.npy"
    grid = np.load(grid_path)
    return instance, grid
