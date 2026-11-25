"""Rival agent representation (Interceptor) in the GridWorld."""

from __future__ import annotations

from dataclasses import dataclass

from environment.world import CARDINAL_DIRS, GridWorld


@dataclass
class RivalAgent:
    """Adversarial rival agent (interceptor, chaser, or blocker)."""

    world: GridWorld
    pos: tuple[int, int]
    rival_type: str = "interceptor"

    def legal_moves(self, at_time: int | None = None) -> list[tuple[int, int]]:
        """Return legal cardinal positions the rival can move to (plus staying put)."""
        moves: list[tuple[int, int]] = []
        r, c = self.pos
        for dr, dc in CARDINAL_DIRS:
            nxt = (r + dr, c + dc)
            if self.world.is_traversable(nxt, at_time=at_time):
                moves.append(nxt)
        moves.append(self.pos)
        return moves

    def greedy_intercept_target(
        self,
        agent_pos: tuple[int, int],
        agent_next_stop: tuple[int, int] | None,
    ) -> tuple[int, int]:
        """Compute the interception target (midpoint toward agent's next stop, or agent_pos)."""
        if self.rival_type == "chaser" or agent_next_stop is None:
            return agent_pos
        if self.rival_type == "blocker":
            return agent_next_stop
        # Interceptor: aim for midpoint between agent and its next delivery stop
        mid_r = (agent_pos[0] + agent_next_stop[0]) // 2
        mid_c = (agent_pos[1] + agent_next_stop[1]) // 2
        return (mid_r, mid_c)
