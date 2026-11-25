"""Part C: Custom weighted evaluation function (5 features) for adversarial search."""

from __future__ import annotations

from dataclasses import dataclass

from environment.transitions import get_legal_actions
from environment.world import CARDINAL_DIRS, GridWorld
from part_c.game_state import GameState


@dataclass(frozen=True)
class EvalWeights:
    """Weights for the 5-feature evaluation function E(s)."""

    w_progress: float = 250.0     # F1: fraction of parcels delivered
    w_stop_dist: float = 60.0     # F2: proximity to nearest undelivered stop
    w_rival_dist: float = 45.0    # F3: safe distance from interceptor rival
    w_mobility: float = 20.0      # F4: number of escape routes (anti-cornering)
    w_terrain: float = 15.0       # F5: terrain cheapness & low temp-block exposure


DEFAULT_WEIGHTS = EvalWeights()


def evaluate_game_state(
    world: GridWorld,
    state: GameState,
    goal_mask: int,
    weights: EvalWeights = DEFAULT_WEIGHTS,
) -> float:
    """Evaluate ``state`` from MAX's (delivery agent's) perspective."""
    if state.delivered_mask == goal_mask:
        return 1000.0 + 5.0 * state.steps_remaining
    if state.agent_pos == state.rival_pos:
        return -1000.0 - 5.0 * state.steps_remaining

    stops = world.delivery_stops
    total_stops = len(stops)
    delivered_count = bin(state.delivered_mask).count("1")

    # F1: Delivery progress in [0, 1]
    f_progress = delivered_count / max(1, total_stops)

    # F2: Proximity to nearest undelivered stop in [-1, 0]
    undelivered = [s for i, s in enumerate(stops) if not (state.delivered_mask & (1 << i))]
    if undelivered:
        min_stop_d = min(
            abs(state.agent_pos[0] - s[0]) + abs(state.agent_pos[1] - s[1])
            for s in undelivered
        )
        f_stop_dist = -min_stop_d / float(2 * world.size)
    else:
        f_stop_dist = 0.0

    # F3: Rival separation capped at 10 cells, normalized to [0, 1]
    rival_d = abs(state.agent_pos[0] - state.rival_pos[0]) + abs(
        state.agent_pos[1] - state.rival_pos[1]
    )
    f_rival_dist = min(rival_d, 10) / 10.0

    # F4: Agent mobility (number of legal moves / 4) in [0, 1]
    legal_cnt = len(
        get_legal_actions(world, state.agent_pos, at_time=state.time_step, include_wait=False)
    )
    f_mobility = legal_cnt / 4.0

    # F5: Terrain cost & temporary road-block exposure in [-1.5, 0]
    cell_cost = float(world.cost_map[state.agent_pos[0], state.agent_pos[1]])
    max_cost = float(max(world.instance["terrain_cost"].values()))
    blocked_adj = sum(
        1
        for dr, dc in CARDINAL_DIRS
        if world.temp_blocks.is_blocked(
            (state.agent_pos[0] + dr, state.agent_pos[1] + dc), at_time=state.time_step
        )
    )
    f_terrain = -(cell_cost / max_cost) - 0.25 * blocked_adj

    return (
        weights.w_progress * f_progress
        + weights.w_stop_dist * f_stop_dist
        + weights.w_rival_dist * f_rival_dist
        + weights.w_mobility * f_mobility
        + weights.w_terrain * f_terrain
    )
