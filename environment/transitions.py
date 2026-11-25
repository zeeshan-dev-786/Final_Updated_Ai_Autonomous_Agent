"""Deterministic transition model incorporating terrain costs, one-way streets, and temporary blocks."""

from __future__ import annotations

from environment.world import CARDINAL_DIRS, GridWorld

WAIT_ACTION: tuple[int, int] = (0, 0)
WAIT_COST: float = 1.0


def is_move_legal(
    world: GridWorld,
    pos: tuple[int, int],
    action: tuple[int, int],
    at_time: int | None = None,
    active_blocks: frozenset[tuple[tuple[int, int], int]] | None = None,
) -> bool:
    """Return True if ``action`` from ``pos`` is legal under obstacles, one-way streets, and closures."""
    if action == WAIT_ACTION:
        return True

    # One-way outgoing check
    allowed_out = world.one_way_streets.get(pos)
    if allowed_out is not None and action != allowed_out:
        return False

    nr, nc = pos[0] + action[0], pos[1] + action[1]
    nxt = (nr, nc)
    if not world.in_bounds(nxt) or world.is_permanent_obstacle(nxt):
        return False

    # One-way incoming check: can only enter a one-way cell moving in its allowed direction
    allowed_in = world.one_way_streets.get(nxt)
    if allowed_in is not None and action != allowed_in:
        return False

    # Temporary road-block check (either explicit snapshot or world's manager)
    if active_blocks is not None:
        check_t = 0 if at_time is None else at_time
        for cell, expiry in active_blocks:
            if cell == nxt and check_t < expiry:
                return False
    elif world.temp_blocks.is_blocked(nxt, at_time=at_time):
        return False

    return True


def get_legal_actions(
    world: GridWorld,
    pos: tuple[int, int],
    at_time: int | None = None,
    active_blocks: frozenset[tuple[tuple[int, int], int]] | None = None,
    include_wait: bool = True,
) -> list[tuple[int, int]]:
    """Return all legal actions from ``pos`` at ``at_time``."""
    actions = [
        act
        for act in CARDINAL_DIRS
        if is_move_legal(world, pos, act, at_time=at_time, active_blocks=active_blocks)
    ]
    if include_wait:
        actions.append(WAIT_ACTION)
    return actions


def apply_deterministic_action(
    world: GridWorld,
    pos: tuple[int, int],
    action: tuple[int, int],
) -> tuple[tuple[int, int], float]:
    """Apply a legal deterministic action and return ``(next_pos, step_cost)``."""
    if action == WAIT_ACTION:
        return pos, WAIT_COST
    nxt = (pos[0] + action[0], pos[1] + action[1])
    cost = float(world.cost_map[nxt[0], nxt[1]])
    return nxt, cost
