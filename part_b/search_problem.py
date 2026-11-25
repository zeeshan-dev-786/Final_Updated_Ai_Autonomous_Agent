"""Part B: Single-problem formulation of multi-stop delivery under twists."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from environment.transitions import (
    WAIT_ACTION,
    WAIT_COST,
    apply_deterministic_action,
    get_legal_actions,
)
from environment.world import GridWorld

DeliveryState = tuple[tuple[int, int], int, int]  # (pos, delivered_bitmask, effective_time)


@dataclass
class SearchResult:
    """Standardized output returned by every Part B search algorithm."""

    found: bool
    algorithm: str
    heuristic_name: str
    actions: list[tuple[int, int]]
    path: list[tuple[int, int]]
    cost: float
    steps: int
    nodes_expanded: int
    max_frontier_size: int
    peak_memory_kb: float
    runtime_ms: float
    terminated_reason: str = "goal_reached"


class DeliverySearchProblem:
    """Single-search-problem formulation for multi-stop parcel delivery."""

    def __init__(
        self,
        world: GridWorld,
        start: tuple[int, int] | None = None,
        stops: Iterable[tuple[int, int]] | None = None,
        active_blocks: frozenset[tuple[tuple[int, int], int]] | None = None,
        start_time: int = 0,
        avoid_terrains: frozenset[str] = frozenset(),
        required_order: tuple[tuple[int, int], ...] | None = None,
        include_wait: bool = True,
    ) -> None:
        self.world = world
        self.start = start if start is not None else world.start
        self.stops = tuple(stops) if stops is not None else world.delivery_stops
        self.stop_to_idx = {stop: idx for idx, stop in enumerate(self.stops)}
        self.goal_mask = (1 << len(self.stops)) - 1
        self.active_blocks = (
            active_blocks if active_blocks is not None else world.temp_blocks.snapshot()
        )
        self.max_block_expiry = max((exp for _, exp in self.active_blocks), default=0)
        self.start_time = start_time
        self.avoid_terrains = avoid_terrains
        self.avoid_terrain_codes = {
            idx
            for idx, name in enumerate(("road", "grass", "mud", "ford"))
            if name in avoid_terrains
        }
        self.required_order = required_order
        self.include_wait = include_wait
        self.min_terrain_cost = float(min(world.instance["terrain_cost"].values()))

    def initial_state(self) -> DeliveryState:
        mask = 0
        if self.start in self.stop_to_idx:
            # Only mark if no required_order or it's index 0
            if self.required_order is None or self.required_order[0] == self.start:
                mask |= 1 << self.stop_to_idx[self.start]
        eff_t = self._effective_time(self.start_time)
        return (self.start, mask, eff_t)

    def _effective_time(self, t: int) -> int:
        """Collapse time once all currently known temporary blocks have expired."""
        if not self.active_blocks or t >= self.max_block_expiry:
            return 0
        return t

    def is_goal(self, state: DeliveryState) -> bool:
        return state[1] == self.goal_mask

    def undelivered_stops(self, state: DeliveryState) -> list[tuple[int, int]]:
        mask = state[1]
        return [
            stop
            for idx, stop in enumerate(self.stops)
            if not (mask & (1 << idx))
        ]

    def _next_required_stop(self, mask: int) -> tuple[int, int] | None:
        if self.required_order is None:
            return None
        for stop in self.required_order:
            idx = self.stop_to_idx[stop]
            if not (mask & (1 << idx)):
                return stop
        return None

    def successors(
        self, state: DeliveryState
    ) -> list[tuple[tuple[int, int], DeliveryState, float]]:
        """Return ``(action, next_state, step_cost)`` triples from ``state``."""
        pos, mask, eff_t = state
        # Only allow WAIT when at least one temporary block is still active
        allow_wait = self.include_wait and bool(self.active_blocks) and eff_t > 0
        actual_t = eff_t if eff_t > 0 else self.max_block_expiry
        actions = get_legal_actions(
            self.world,
            pos,
            at_time=actual_t,
            active_blocks=self.active_blocks,
            include_wait=allow_wait,
        )

        results: list[tuple[tuple[int, int], DeliveryState, float]] = []
        next_required = self._next_required_stop(mask)

        for action in actions:
            if action == WAIT_ACTION:
                nxt_pos, cost = pos, WAIT_COST
            else:
                nxt_pos, cost = apply_deterministic_action(self.world, pos, action)
                if int(self.world.grid[nxt_pos[0], nxt_pos[1]]) in self.avoid_terrain_codes:
                    continue

            nxt_mask = mask
            if nxt_pos in self.stop_to_idx:
                if next_required is None or nxt_pos == next_required:
                    nxt_mask |= 1 << self.stop_to_idx[nxt_pos]

            nxt_eff_t = self._effective_time(actual_t + 1)
            results.append((action, (nxt_pos, nxt_mask, nxt_eff_t), cost))

        return results


def reconstruct_path(
    parent: dict[DeliveryState, tuple[DeliveryState | None, tuple[int, int] | None]],
    goal_state: DeliveryState,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Reconstruct ``(actions, positions)`` from ``parent`` map."""
    actions: list[tuple[int, int]] = []
    positions: list[tuple[int, int]] = []
    cur: DeliveryState | None = goal_state
    while cur is not None:
        positions.append(cur[0])
        prev, act = parent[cur]
        if act is not None:
            actions.append(act)
        cur = prev
    actions.reverse()
    positions.reverse()
    return actions, positions
