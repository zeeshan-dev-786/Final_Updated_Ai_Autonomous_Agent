"""Part B: Uniform-Cost Search (UCS) implemented from scratch."""

from __future__ import annotations

import heapq
import time
import tracemalloc

from part_b.search_problem import (
    DeliverySearchProblem,
    DeliveryState,
    SearchResult,
    reconstruct_path,
)


def ucs_search(
    problem: DeliverySearchProblem,
    max_nodes: int | None = None,
) -> SearchResult:
    """Find a minimum-cost delivery route using Dijkstra / Uniform-Cost Search."""
    tracemalloc.start()
    t0 = time.perf_counter()

    start_state = problem.initial_state()
    counter = 0
    frontier: list[tuple[float, int, DeliveryState]] = [(0.0, counter, start_state)]
    best_g: dict[DeliveryState, float] = {start_state: 0.0}
    parent: dict[DeliveryState, tuple[DeliveryState | None, tuple[int, int] | None]] = {
        start_state: (None, None)
    }
    explored: set[DeliveryState] = set()
    nodes_expanded = 0
    max_frontier = 1

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        g_cost, _, state = heapq.heappop(frontier)
        if state in explored:
            continue
        if problem.is_goal(state):
            actions, path = reconstruct_path(parent, state)
            runtime_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return SearchResult(
                found=True,
                algorithm="UCS",
                heuristic_name="none",
                actions=actions,
                path=path,
                cost=g_cost,
                steps=len(actions),
                nodes_expanded=nodes_expanded,
                max_frontier_size=max_frontier,
                peak_memory_kb=round(peak_bytes / 1024.0, 2),
                runtime_ms=round(runtime_ms, 3),
            )

        explored.add(state)
        nodes_expanded += 1
        if max_nodes is not None and nodes_expanded >= max_nodes:
            break

        for action, nxt_state, step_cost in problem.successors(state):
            new_g = g_cost + step_cost
            if nxt_state not in explored and new_g < best_g.get(nxt_state, float("inf")):
                best_g[nxt_state] = new_g
                parent[nxt_state] = (state, action)
                counter += 1
                heapq.heappush(frontier, (new_g, counter, nxt_state))

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return SearchResult(
        found=False,
        algorithm="UCS",
        heuristic_name="none",
        actions=[],
        path=[],
        cost=float("inf"),
        steps=0,
        nodes_expanded=nodes_expanded,
        max_frontier_size=max_frontier,
        peak_memory_kb=round(peak_bytes / 1024.0, 2),
        runtime_ms=round(runtime_ms, 3),
        terminated_reason="node_limit" if max_nodes and nodes_expanded >= max_nodes else "exhausted",
    )
