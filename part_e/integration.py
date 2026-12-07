"""Part E: Central AgentController integrating World, Part B planners, Part C rival, and Part D dispatcher."""

from __future__ import annotations

import re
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

    # Store original stop order so reset can restore it
    _original_stops: tuple[tuple[int, int], ...] = field(default=(), init=False, repr=False)

    def __post_init__(self) -> None:
        self._original_stops = tuple(self.world.delivery_stops)
        self.dispatcher = LLMDispatcher(self.world, use_validation=True)
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.world.temp_blocks.reset(seed=self.seed)
        # Restore original stop order
        self.world.delivery_stops = tuple(self._original_stops)
        self.agent_pos: tuple[int, int] = self.world.start
        self.rival_pos: tuple[int, int] = self._initial_rival_pos()
        self.delivered: set[tuple[int, int]] = set()
        self.delivered_order: list[tuple[int, int]] = []
        self.priority_stop: tuple[int, int] | None = None
        self.avoid_terrains: frozenset[str] = frozenset()
        self.last_dispatch: dict[str, Any] | None = None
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
        max_temp_blocks: int | None = None,
        temp_block_duration: int | None = None,
        adversary_depth: int | None = None,
    ) -> None:
        if slip_probability is not None:
            self.world.slip_probability = float(slip_probability)
        if wind_drift_prob is not None:
            self.world.wind_drift_prob = float(wind_drift_prob)
        if temp_block_prob is not None:
            self.world.temp_blocks.prob_per_step = float(temp_block_prob)
        if max_temp_blocks is not None:
            self.world.temp_blocks.max_active = int(max_temp_blocks)
        if temp_block_duration is not None:
            self.world.temp_blocks.duration = int(temp_block_duration)
        if adversary_depth is not None:
            self.world.adversary_depth = int(adversary_depth)

    def reorder_stops_for_prompt(self, prompt: str) -> None:
        """Parse 'stop X' from a prompt and set it as priority_stop without changing stop IDs."""
        m = re.search(r"stop\s*0*(\d+)", prompt, re.IGNORECASE)
        if m:
            target_idx = int(m.group(1)) - 1  # 1-based to 0-based
            orig = list(self._original_stops)
            if 0 <= target_idx < len(orig):
                target = orig[target_idx]
                self.priority_stop = target
                self.event_log.append(
                    f"Prompt priority: delivering Stop {target_idx + 1} at {target} first."
                )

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

        # Respect priority_stop if it has not been delivered yet
        req_order: tuple[tuple[int, int], ...] | None = (
            (self.priority_stop,)
            if self.priority_stop is not None and self.priority_stop in remaining
            else None
        )

        # Use single-stop planning for DLS/IDS so interactive UI stays responsive
        if self.algorithm in ("DLS", "IDS"):
            if req_order is not None:
                target_stops = req_order
            else:
                target_stops = (
                    min(remaining, key=lambda s: abs(self.agent_pos[0] - s[0]) + abs(self.agent_pos[1] - s[1])),
                )
        else:
            target_stops = remaining

        prob = DeliverySearchProblem(
            self.world,
            start=self.agent_pos,
            stops=target_stops,
            start_time=self.time_step,
            avoid_terrains=self.avoid_terrains,
            required_order=req_order,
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
            f"t={self.time_step}: Planned route with {res.algorithm} "
            f"(est. cost {res.cost:.1f}, {res.nodes_expanded} nodes)."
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
            self.event_log.append(f"t={self.time_step}: Temp road block appeared at {closed}.")
            self.replans += 1
            self.plan_route()
        elif opened:
            self.event_log.append(f"t={self.time_step}: Temp road block expired at {opened}.")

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
                self.world, g_state, depth=min(self.world.adversary_depth, 4), weights=DEFAULT_WEIGHTS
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
            self.delivered_order.append(self.agent_pos)
            stop_num = list(self._original_stops).index(self.agent_pos) + 1
            self.event_log.append(f"t={self.time_step}: Delivered parcel at Stop {stop_num} {self.agent_pos}!")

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
                self.world, r_state, depth=min(self.world.adversary_depth, 4), weights=DEFAULT_WEIGHTS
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
        """Run a natural-language command through the validated Part D LLMDispatcher and sync state."""
        out = self.dispatcher.dispatch(request)
        self.last_dispatch = out
        res = out.get("result")
        if out.get("success") and isinstance(res, dict) and "all_actions" in res:
            self.algorithm = res.get("algorithm", self.algorithm)
            if res.get("heuristic") and res["heuristic"] != "none":
                self.heuristic = res["heuristic"]

            # Sync stop priority and terrain avoidance from the validated tool call
            m_stop = re.search(r"stop_order['\"]?\s*:\s*\[(\d+)", str(out.get("trace", "")))
            if m_stop:
                idx = int(m_stop.group(1)) - 1
                if 0 <= idx < len(self._original_stops):
                    self.priority_stop = self._original_stops[idx]
                    self.event_log.append(
                        f"Prompt priority: delivering Stop {idx + 1} at {self.priority_stop} first."
                    )

            m_avoid = re.search(r"avoid_terrains['\"]?\s*:\s*(\[[^\]]*\])", str(out.get("trace", "")))
            if m_avoid:
                try:
                    import ast
                    parsed_avoid = ast.literal_eval(m_avoid.group(1))
                    self.avoid_terrains = frozenset(str(t).lower() for t in parsed_avoid)
                except Exception:
                    pass

            actions = [tuple(a) for a in res.get("all_actions", [])]
            path = [tuple(p) for p in res.get("path", [])]
            self.planned_actions = actions
            self.planned_path = path
            self.last_search = SearchResult(
                found=bool(res.get("found", False)),
                algorithm=self.algorithm,
                heuristic_name=res.get("heuristic", self.heuristic),
                actions=actions,
                path=path,
                cost=float(res.get("cost", 0.0)),
                steps=int(res.get("steps", len(actions))),
                nodes_expanded=int(res.get("nodes_expanded", 0)),
                max_frontier_size=0,
                peak_memory_kb=0.0,
                runtime_ms=0.0,
            )
            self.event_log.append(
                f"Part D ({out['backend']}): Planned route with {self.algorithm} "
                f"(est. cost {self.last_search.cost:.1f}, {self.last_search.nodes_expanded} nodes)."
            )
        elif out.get("rejected_by_validator"):
            self.event_log.append(
                f"Part D Validator rejected request: {out.get('validation_errors', [])}"
            )
        return out
