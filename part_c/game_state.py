"""Part C: Reduced two-player game state for delivery agent (MAX) vs rival (MIN)."""

from __future__ import annotations

from dataclasses import dataclass

from environment.transitions import WAIT_ACTION, get_legal_actions
from environment.world import CARDINAL_DIRS, GridWorld


@dataclass(frozen=True)
class GameState:
    """Reduced adversarial game state."""

    agent_pos: tuple[int, int]
    rival_pos: tuple[int, int]
    delivered_mask: int
    is_max_turn: bool
    time_step: int
    steps_remaining: int

    def is_terminal(self, goal_mask: int) -> bool:
        if self.delivered_mask == goal_mask:
            return True
        if self.agent_pos == self.rival_pos:
            return True
        if self.steps_remaining <= 0:
            return True
        return False


def get_max_actions(world: GridWorld, state: GameState) -> list[tuple[int, int]]:
    """Legal actions for MAX (delivery agent) in the reduced game."""
    actions = get_legal_actions(
        world,
        state.agent_pos,
        at_time=state.time_step,
        include_wait=False,
    )
    if not actions:
        return [WAIT_ACTION]
    return actions


def get_min_actions(world: GridWorld, state: GameState) -> list[tuple[int, int]]:
    """Legal cardinal moves for MIN (rival) in the reduced game."""
    r, c = state.rival_pos
    moves: list[tuple[int, int]] = []
    for dr, dc in CARDINAL_DIRS:
        nxt = (r + dr, c + dc)
        if world.is_traversable(nxt, at_time=state.time_step):
            moves.append((dr, dc))
    if not moves:
        moves.append(WAIT_ACTION)
    return moves


def apply_game_action(
    world: GridWorld,
    state: GameState,
    action: tuple[int, int],
    stop_to_idx: dict[tuple[int, int], int],
) -> GameState:
    """Apply a deterministic MAX or MIN action in the reduced game."""
    if state.is_max_turn:
        nxt_pos = (state.agent_pos[0] + action[0], state.agent_pos[1] + action[1])
        nxt_mask = state.delivered_mask
        if nxt_pos in stop_to_idx:
            nxt_mask |= 1 << stop_to_idx[nxt_pos]
        return GameState(
            agent_pos=nxt_pos,
            rival_pos=state.rival_pos,
            delivered_mask=nxt_mask,
            is_max_turn=False,
            time_step=state.time_step + 1,
            steps_remaining=state.steps_remaining - 1,
        )
    nxt_rival = (state.rival_pos[0] + action[0], state.rival_pos[1] + action[1])
    return GameState(
        agent_pos=state.agent_pos,
        rival_pos=nxt_rival,
        delivered_mask=state.delivered_mask,
        is_max_turn=True,
        time_step=state.time_step,
        steps_remaining=state.steps_remaining,
    )
