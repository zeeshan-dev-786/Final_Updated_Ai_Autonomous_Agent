"""Part B: A* Search implemented from scratch with optional consistency & memory checks."""

from __future__ import annotations

import heapq
import time
import tracemalloc
from typing import Any

from part_b.heuristics import HEURISTICS
from part_b.search_problem import (
    DeliverySearchProblem,
    DeliveryState,
    SearchResult,
    reconstruct_path,
)


def astar_search(
    problem: DeliverySearchProblem,
    heuristic_name: str = "mst_terrain",
    max_nodes: int | None = None,
    memory_limit_kb: float | None = None,
    check_consistency: bool = False,
) -> SearchResult | tuple[SearchResult, dict[str, Any]]:
    """Find a delivery route using A*: f(n) = g(n) + h(n)."""
    h_fn = HEURISTICS[heuristic_name]
    tracemalloc.start()
    t0 = time.perf_counter()

    start_state = problem.initial_state()
    h0 = h_fn(problem, start_state)
    counter = 0
    frontier: list[tuple[float, float, int, DeliveryState]] = [(h0, 0.0, counter, start_state)]
    best_g: dict[DeliveryState, float] = {start_state: 0.0}
    parent: dict[DeliveryState, tuple[DeliveryState | None, tuple[int, int] | None]] = {
        start_state: (None, None)
    }
    explored: set[DeliveryState] = set()
    nodes_expanded = 0
    max_frontier = 1

    consistency_checks = 0
    consistency_violations = 0
    max_violation = 0.0

    def _finish(found: bool, g_val: float, goal: DeliveryState | None, reason: str) -> SearchResult | tuple[SearchResult, dict[str, Any]]:
        if found and goal is not None:
            actions, path = reconstruct_path(parent, goal)
        else:
            actions, path = [], []
        runtime_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        res = SearchResult(
            found=found,
            algorithm="A*",
            heuristic_name=heuristic_name,
            actions=actions,
            path=path,
            cost=g_val if found else float("inf"),
            steps=len(actions),
            nodes_expanded=nodes_expanded,
            max_frontier_size=max_frontier,
            peak_memory_kb=round(peak_bytes / 1024.0, 2),
            runtime_ms=round(runtime_ms, 3),
            terminated_reason=reason,
        )
        if check_consistency:
            stats = {
                "heuristic": heuristic_name,
                "transitions_checked": consistency_checks,
                "violations": consistency_violations,
                "max_violation": round(max_violation, 6),
                "consistent": consistency_violations == 0,
            }
            return res, stats
        return res

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        _, g_cost, _, state = heapq.heappop(frontier)
        if state in explored:
            continue
        if problem.is_goal(state):
            return _finish(True, g_cost, state, "goal_reached")

        explored.add(state)
        nodes_expanded += 1

        if memory_limit_kb is not None and (nodes_expanded % 50 == 0):
            _, peak_bytes = tracemalloc.get_traced_memory()
            if (peak_bytes / 1024.0) >= memory_limit_kb:
                return _finish(False, float("inf"), None, "memory_limit")

        if max_nodes is not None and nodes_expanded >= max_nodes:
            return _finish(False, float("inf"), None, "node_limit")

        h_cur = h_fn(problem, state) if check_consistency else 0.0

        for action, nxt_state, step_cost in problem.successors(state):
            h_nxt = h_fn(problem, nxt_state)
            if check_consistency:
                consistency_checks += 1
                diff = h_cur - (step_cost + h_nxt)
                if diff > 1e-9:
                    consistency_violations += 1
                    max_violation = max(max_violation, diff)

            new_g = g_cost + step_cost
            if nxt_state not in explored and new_g < best_g.get(nxt_state, float("inf")):
                best_g[nxt_state] = new_g
                parent[nxt_state] = (state, action)
                counter += 1
                heapq.heappush(frontier, (new_g + h_nxt, new_g, counter, nxt_state))

    return _finish(False, float("inf"), None, "exhausted")
