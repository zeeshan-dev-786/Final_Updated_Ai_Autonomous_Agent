"""GridWorld environment model integrating terrain, one-way streets, wind drift, and temporary blocks."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
from typing import Any

import numpy as np

from config.settings import (
    ONE_WAY_FRACTION,
    TEMP_BLOCK_DURATION,
    TEMP_BLOCK_MAX_ACTIVE,
    TEMP_BLOCK_PROB_PER_STEP,
    WIND_DIRECTION,
    WIND_DRIFT_PROBABILITY,
    load_instance,
)
from environment.cost_map import build_cost_map_numpy
from environment.temporary_blocks import TemporaryBlockManager

CARDINAL_DIRS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
ACTION_NAMES: dict[tuple[int, int], str] = {
    (-1, 0): "UP",
    (1, 0): "DOWN",
    (0, -1): "LEFT",
    (0, 1): "RIGHT",
    (0, 0): "WAIT",
}


@dataclass
class GridWorld:
    """Complete world representation for the CS-370 OEL delivery environment."""

    instance: dict[str, Any]
    grid: np.ndarray
    cost_map: np.ndarray
    start: tuple[int, int]
    delivery_stops: tuple[tuple[int, int], ...]
    one_way_streets: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)
    temp_blocks: TemporaryBlockManager = field(init=False)
    wind_direction: tuple[int, int] = WIND_DIRECTION
    wind_drift_prob: float = WIND_DRIFT_PROBABILITY
    slip_probability: float = 0.0
    adversary_type: str = "interceptor"
    adversary_depth: int = 4

    def __post_init__(self) -> None:
        self.size = int(self.instance["grid_size"])
        self.slip_probability = float(self.instance["slip_probability"])
        self.adversary_type = str(self.instance["adversary"])
        self.adversary_depth = int(self.instance["adversary_search_depth"])

        excluded = {self.start, *self.delivery_stops}
        self.temp_blocks = TemporaryBlockManager(
            grid=self.grid,
            excluded_cells=excluded,
            duration=TEMP_BLOCK_DURATION,
            max_active=TEMP_BLOCK_MAX_ACTIVE,
            prob_per_step=TEMP_BLOCK_PROB_PER_STEP,
            seed=486689,
        )
        if not self.one_way_streets and "one_way_streets" in self.instance.get("twists", []):
            self.one_way_streets = self._generate_safe_one_way_streets()

    @classmethod
    def from_config(cls) -> GridWorld:
        """Load the saved group instance and construct a GridWorld."""
        instance, grid = load_instance()
        cost_map = build_cost_map_numpy(grid, instance["terrain_cost"])
        start = tuple(instance["start"])
        stops = tuple(tuple(s) for s in instance["delivery_stops"])
        return cls(
            instance=instance,
            grid=grid,
            cost_map=cost_map,
            start=start,
            delivery_stops=stops,
        )

    def in_bounds(self, pos: tuple[int, int]) -> bool:
        r, c = pos
        return 0 <= r < self.size and 0 <= c < self.size

    def is_permanent_obstacle(self, pos: tuple[int, int]) -> bool:
        r, c = pos
        return int(self.grid[r, c]) < 0

    def is_traversable(self, pos: tuple[int, int], at_time: int | None = None) -> bool:
        if not self.in_bounds(pos) or self.is_permanent_obstacle(pos):
            return False
        if self.temp_blocks.is_blocked(pos, at_time=at_time):
            return False
        return True

    def _all_stops_mutually_reachable(self, one_ways: dict[tuple[int, int], tuple[int, int]]) -> bool:
        """Verify that start and all delivery stops remain mutually reachable under one-way rules."""
        key_nodes = [self.start, *self.delivery_stops]
        for src in key_nodes:
            seen = {src}
            q = deque([src])
            while q:
                r, c = q.popleft()
                allowed = one_ways.get((r, c))
                dirs = (allowed,) if allowed is not None else CARDINAL_DIRS
                for dr, dc in dirs:
                    nr, nc = r + dr, c + dc
                    nxt = (nr, nc)
                    if not self.in_bounds(nxt) or self.is_permanent_obstacle(nxt):
                        continue
                    nxt_allowed = one_ways.get(nxt)
                    if nxt_allowed is not None and nxt_allowed != (dr, dc):
                        continue
                    if nxt not in seen:
                        seen.add(nxt)
                        q.append(nxt)
            if not all(target in seen for target in key_nodes):
                return False
        return True

    def _generate_safe_one_way_streets(self) -> dict[tuple[int, int], tuple[int, int]]:
        """Assign one-way directions to a fraction of road cells while preserving full solvability."""
        rng = np.random.default_rng(int(self.instance["instance_id"], 16))
        road_cells = [
            (int(r), int(c))
            for r, c in np.argwhere(self.grid == 0)
            if (int(r), int(c)) != self.start and (int(r), int(c)) not in self.delivery_stops
        ]
        rng.shuffle(road_cells)
        target_count = int(len(road_cells) * ONE_WAY_FRACTION)
        one_ways: dict[tuple[int, int], tuple[int, int]] = {}

        for cell in road_cells:
            if len(one_ways) >= target_count:
                break
            r, c = cell
            # Prefer directions whose neighbor is traversable
            valid_dirs = [
                (dr, dc)
                for dr, dc in CARDINAL_DIRS
                if self.in_bounds((r + dr, c + dc)) and not self.is_permanent_obstacle((r + dr, c + dc))
            ]
            if not valid_dirs:
                continue
            chosen_dir = valid_dirs[int(rng.integers(0, len(valid_dirs)))]
            one_ways[cell] = chosen_dir
            if not self._all_stops_mutually_reachable(one_ways):
                del one_ways[cell]

        return one_ways
