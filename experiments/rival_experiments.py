"""Part E: Wrapper running Part C 30-game rival experiments."""

from __future__ import annotations

from typing import Any

from environment.world import GridWorld
from part_c.game_experiments import run_part_c_experiments


def run_rival_experiments(world: GridWorld, save_outputs: bool = True) -> dict[str, Any]:
    return run_part_c_experiments(world, n_games=30, save_outputs=save_outputs)

