"""Part C: Alpha-Beta pruning with custom move ordering implemented from scratch."""

from __future__ import annotations

from environment.world import GridWorld
from part_c.evaluation import DEFAULT_WEIGHTS, EvalWeights, evaluate_game_state
from part_c.game_state import (
    GameState,
    apply_game_action,
    get_max_actions,
    get_min_actions,
)


def _order_max_actions(
    world: GridWorld, state: GameState, actions: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Order MAX moves by nearest-stop progress, rival safety, and lower terrain cost."""
    undelivered = [
        s for i, s in enumerate(world.delivery_stops) if not (state.delivered_mask & (1 << i))
    ]

    def key(act: tuple[int, int]) -> tuple[float, float, float]:
        nr, nc = state.agent_pos[0] + act[0], state.agent_pos[1] + act[1]
        stop_d = (
            min(abs(nr - s[0]) + abs(nc - s[1]) for s in undelivered)
            if undelivered
            else 0
        )
        rival_d = abs(nr - state.rival_pos[0]) + abs(nc - state.rival_pos[1])
        terrain_c = float(world.cost_map[nr, nc])
        return (stop_d, -rival_d, terrain_c)

    return sorted(actions, key=key)


def _order_min_actions(
    world: GridWorld, state: GameState, actions: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Order MIN (interceptor) moves by distance to agent / midpoint to next stop."""
    undelivered = [
        s for i, s in enumerate(world.delivery_stops) if not (state.delivered_mask & (1 << i))
    ]
    if undelivered:
        nearest = min(
            undelivered,
            key=lambda s: abs(state.agent_pos[0] - s[0]) + abs(state.agent_pos[1] - s[1]),
        )
        target = ((state.agent_pos[0] + nearest[0]) // 2, (state.agent_pos[1] + nearest[1]) // 2)
    else:
        target = state.agent_pos

    def key(act: tuple[int, int]) -> tuple[int, int]:
        nr, nc = state.rival_pos[0] + act[0], state.rival_pos[1] + act[1]
        d_agent = abs(nr - state.agent_pos[0]) + abs(nc - state.agent_pos[1])
        d_target = abs(nr - target[0]) + abs(nc - target[1])
        return (d_agent, d_target)

    return sorted(actions, key=key)


def alpha_beta_search(
    world: GridWorld,
    state: GameState,
    depth: int,
    weights: EvalWeights = DEFAULT_WEIGHTS,
) -> tuple[tuple[int, int] | None, float, int]:
    """Run depth-limited Alpha-Beta pruning with custom move ordering.

    Returns ``(best_action, best_score, nodes_visited)``.
    """
    stop_to_idx = {s: i for i, s in enumerate(world.delivery_stops)}
    goal_mask = (1 << len(world.delivery_stops)) - 1
    nodes = 0

    def _ab(cur: GameState, d: int, alpha: float, beta: float) -> tuple[tuple[int, int] | None, float]:
        nonlocal nodes
        nodes += 1
        if d == 0 or cur.is_terminal(goal_mask):
            return None, evaluate_game_state(world, cur, goal_mask, weights)

        if cur.is_max_turn:
            best_val = float("-inf")
            best_act: tuple[int, int] | None = None
            for act in _order_max_actions(world, cur, get_max_actions(world, cur)):
                nxt = apply_game_action(world, cur, act, stop_to_idx)
                _, val = _ab(nxt, d - 1, alpha, beta)
                if val > best_val:
                    best_val = val
                    best_act = act
                alpha = max(alpha, best_val)
                if alpha >= beta:
                    break
            return best_act, best_val

        best_val = float("inf")
        best_act = None
        for act in _order_min_actions(world, cur, get_min_actions(world, cur)):
            nxt = apply_game_action(world, cur, act, stop_to_idx)
            _, val = _ab(nxt, d - 1, alpha, beta)
            if val < best_val:
                best_val = val
                best_act = act
            beta = min(beta, best_val)
            if alpha >= beta:
                break
        return best_act, best_val

    action, score = _ab(state, depth, float("-inf"), float("inf"))
    return action, score, nodes
