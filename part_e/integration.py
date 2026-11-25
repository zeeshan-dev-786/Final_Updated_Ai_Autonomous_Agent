"""Part E: Central AgentController integrating World, Part B planners, Part C rival, and Part D dispatcher."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from environment.slip_simulator import simulate_stochastic_step
from environment.transitions import WAIT_ACTION, apply_deterministic_action
from environment.world import GridWorld
from part_b.astar import astar_search
from part_b.bfs import bfs_search
from part_b.dls import dls_search
from part_b.greedy import greedy_search
from part_b.ids import ids_search
from part_b.search_problem import DeliverySearchProblem, SearchResult
from part_b.ucs import ucs_search
from part_c.alpha_beta import alpha_beta_search
from part_c.evaluation import DEFAULT_WEIGHTS
from part_c.game_state import GameState
from part_d.dispatcher import LLMDispatcher


@dataclass
class AgentController:
    """Unified controller connecting UI, planners, rival, simulator, and LLM dispatcher."""

    world: GridWorld = field(default_factory=GridWorld.from_config)
    algorithm: str = "A*"
    heuristic: str = "mst_terrain"
    seed: int = 486689

    def __post_init__(self) -> None:
        self.dispatcher = LLMDispatcher(self.world, use_validation=True)
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.world.temp_blocks.reset(seed=self.seed)
        self.agent_pos: tuple[int, int] = self.world.start
        self.rival_pos: tuple[int, int] = self._initial_rival_pos()
        self.delivered: set[tuple[int, int]] = set()
        self.time_step: int = 0
        self.total_cost: float = 0.0
        self.slips: int = 0
        self.wind_drifts: int = 0
        self.replans: int = 0
        self.traveled_path: list[tuple[int, int]] = [self.agent_pos]
        self.planned_actions: list[tuple[int, int]] = []
        self.planned_path: list[tuple[int, int]] = []
        self.last_search: SearchResult | None = None
        self.event_log: list[str] = ["Simulation reset."]

    def _initial_rival_pos(self) -> tuple[int, int]:
        free = [
            (int(r), int(c))
            for r, c in np.argwhere(self.world.grid >= 0)
            if (int(r), int(c)) != self.world.start
            and (int(r), int(c)) not in self.world.delivery_stops
        ]
        candidates = [
            p
            for p in free
            if 8 <= abs(p[0] - self.world.start[0]) + abs(p[1] - self.world.start[1]) <= 14
        ]
        pool = candidates if candidates else free
        return pool[int(self.rng.integers(0, len(pool)))]

    def update_parameters(
        self,
        slip_probability: float | None = None,
        wind_drift_prob: float | None = None,
        temp_block_prob: float | None = None,
        adversary_depth: int | None = None,
    ) -> None:
        if slip_probability is not None:
            self.world.slip_probability = float(slip_probability)
        if wind_drift_prob is not None:
            self.world.wind_drift_prob = float(wind_drift_prob)
        if temp_block_prob is not None:
            self.world.temp_blocks.prob_per_step = float(temp_block_prob)
        if adversary_depth is not None:
            self.world.adversary_depth = int(adversary_depth)

    def plan_route(self) -> SearchResult:
        """Plan a route from current position to all remaining undelivered stops."""
        remaining = tuple(s for s in self.world.delivery_stops if s not in self.delivered)
        if not remaining:
            res = SearchResult(
                found=True,
                algorithm=self.algorithm,
                heuristic_name=self.heuristic,
                actions=[],
                path=[self.agent_pos],
                cost=0.0,
                steps=0,
                nodes_expanded=0,
                max_frontier_size=0,
                peak_memory_kb=0.0,
                runtime_ms=0.0,
            )
            self.last_search = res
            self.planned_actions = []
            self.planned_path = [self.agent_pos]
            return res

        # Use nearest-stop planning for DLS/IDS so interactive UI stays responsive
        target_stops = (
            (min(remaining, key=lambda s: abs(self.agent_pos[0] - s[0]) + abs(self.agent_pos[1] - s[1])),)
            if self.algorithm in ("DLS", "IDS")
            else remaining
        )
        prob = DeliverySearchProblem(
            self.world,
            start=self.agent_pos,
            stops=target_stops,
            start_time=self.time_step,
        )
        alg = self.algorithm.upper()
        if alg == "BFS":
            res = bfs_search(prob)
        elif alg == "UCS":
            res = ucs_search(prob)
        elif alg == "DLS":
            res = dls_search(prob, depth_limit=25)
        elif alg == "IDS":
            res = ids_search(prob, max_depth=25)
        elif alg == "GREEDY":
            res = greedy_search(prob, heuristic_name=self.heuristic)
        else:
            res = astar_search(prob, heuristic_name=self.heuristic)

        self.last_search = res
        self.planned_actions = list(res.actions)
        self.planned_path = list(res.path)
        self.event_log.append(
            f"t={self.time_step}: Planned with {res.algorithm} ({res.heuristic_name}) -> "
            f"found={res.found}, cost={res.cost:.1f}, nodes={res.nodes_expanded}."
        )
        return res

    def step(self, stochastic: bool = True) -> dict[str, Any]:
        """Advance the integrated world by 1 time step."""
        if len(self.delivered) == len(self.world.delivery_stops):
            return {"status": "all_delivered"}
        if self.agent_pos == self.rival_pos:
            return {"status": "intercepted"}

        opened, closed = self.world.temp_blocks.step(
            current_time=self.time_step, agent_pos=self.agent_pos
        )
        if closed:
            self.event_log.append(f"t={self.time_step}: Temp block(s) opened={opened}, closed={closed}.")
            self.replans += 1
            self.plan_route()

        rival_dist = abs(self.agent_pos[0] - self.rival_pos[0]) + abs(
            self.agent_pos[1] - self.rival_pos[1]
        )
        delivered_mask = sum(
            (1 << i)
            for i, s in enumerate(self.world.delivery_stops)
            if s in self.delivered
        )

        if rival_dist <= 5:
            g_state = GameState(
                agent_pos=self.agent_pos,
                rival_pos=self.rival_pos,
                delivered_mask=delivered_mask,
                is_max_turn=True,
                time_step=self.time_step,
                steps_remaining=60,
            )
            act, _, _ = alpha_beta_search(
                self.world, g_state, depth=min(self.world.adversary_depth, 3), weights=DEFAULT_WEIGHTS
            )
            act = act if act is not None else WAIT_ACTION
        else:
            if not self.planned_actions:
                self.plan_route()
            act = self.planned_actions.pop(0) if self.planned_actions else WAIT_ACTION

        if stochastic:
            out = simulate_stochastic_step(self.world, self.agent_pos, act, self.time_step, self.rng)
            self.agent_pos = out.actual_pos
            self.total_cost += out.step_cost
            if out.slipped:
                self.slips += 1
                self.replans += 1
                self.planned_actions.clear()
                self.event_log.append(f"t={self.time_step}: Slipped to {self.agent_pos}; replanning.")
            if out.wind_drifted:
                self.wind_drifts += 1
                self.planned_actions.clear()
                self.event_log.append(f"t={self.time_step}: Wind drift pushed agent to {self.agent_pos}.")
        else:
            self.agent_pos, c = apply_deterministic_action(self.world, self.agent_pos, act)
            self.total_cost += c

        self.traveled_path.append(self.agent_pos)
        if self.agent_pos in self.world.delivery_stops and self.agent_pos not in self.delivered:
            self.delivered.add(self.agent_pos)
            self.event_log.append(f"t={self.time_step}: Delivered parcel at {self.agent_pos}!")

        # Rival patrol step (every 2nd step)
        if self.time_step % 2 == 0 and self.agent_pos != self.rival_pos:
            delivered_mask = sum(
                (1 << i)
                for i, s in enumerate(self.world.delivery_stops)
                if s in self.delivered
            )
            r_state = GameState(
                agent_pos=self.agent_pos,
                rival_pos=self.rival_pos,
                delivered_mask=delivered_mask,
                is_max_turn=False,
                time_step=self.time_step + 1,
                steps_remaining=60,
            )
            r_act, _, _ = alpha_beta_search(
                self.world, r_state, depth=min(self.world.adversary_depth, 3), weights=DEFAULT_WEIGHTS
            )
            if r_act is not None:
                self.rival_pos = (self.rival_pos[0] + r_act[0], self.rival_pos[1] + r_act[1])

        self.time_step += 1
        status = (
            "all_delivered"
            if len(self.delivered) == len(self.world.delivery_stops)
            else ("intercepted" if self.agent_pos == self.rival_pos else "running")
        )
        return {"status": status, "time_step": self.time_step, "agent_pos": self.agent_pos}

    def dispatch_nl(self, request: str) -> dict[str, Any]:
        """Run a natural-language command through the validated Part D LLMDispatcher."""
        return self.dispatcher.dispatch(request)
