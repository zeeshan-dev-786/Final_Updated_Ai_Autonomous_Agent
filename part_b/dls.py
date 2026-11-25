"""Part B: Depth-Limited Search (DLS) implemented from scratch with cycle checking."""

from __future__ import annotations

import time
import tracemalloc

from part_b.search_problem import (
    DeliverySearchProblem,
    DeliveryState,
    SearchResult,
)


def dls_search(
    problem: DeliverySearchProblem,
    depth_limit: int = 25,
    max_nodes: int | None = None,
) -> SearchResult:
    """Run Depth-Limited Search avoiding revisiting states on the current path."""
    started_trace = not tracemalloc.is_tracing()
    if started_trace:
        tracemalloc.start()
    t0 = time.perf_counter()

    start_state = problem.initial_state()
    nodes_expanded = 0
    max_depth_seen = 0
    cutoff_occurred = False
    actions_out: list[tuple[int, int]] = []
    path_out: list[tuple[int, int]] = [start_state[0]]
    final_cost = float("inf")

    def recursive_dls(
        state: DeliveryState,
        limit: int,
        g_cost: float,
        on_path: set[DeliveryState],
        depth: int,
    ) -> str:
        nonlocal nodes_expanded, max_depth_seen, cutoff_occurred, final_cost
        max_depth_seen = max(max_depth_seen, depth)

        if problem.is_goal(state):
            final_cost = g_cost
            return "found"
        if limit == 0:
            cutoff_occurred = True
            return "cutoff"
        if max_nodes is not None and nodes_expanded >= max_nodes:
            return "limit"

        nodes_expanded += 1
        any_cutoff = False
        for action, nxt_state, step_cost in problem.successors(state):
            if nxt_state in on_path:
                continue  # Avoid revisiting states on current path
            on_path.add(nxt_state)
            actions_out.append(action)
            path_out.append(nxt_state[0])

            status = recursive_dls(nxt_state, limit - 1, g_cost + step_cost, on_path, depth + 1)
            if status == "found":
                return "found"
            if status == "limit":
                actions_out.pop()
                path_out.pop()
                on_path.remove(nxt_state)
                return "limit"
            if status == "cutoff":
                any_cutoff = True

            actions_out.pop()
            path_out.pop()
            on_path.remove(nxt_state)

        return "cutoff" if any_cutoff else "failure"

    status = recursive_dls(start_state, depth_limit, 0.0, {start_state}, 0)
    runtime_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    if started_trace:
        tracemalloc.stop()

    found = status == "found"
    return SearchResult(
        found=found,
        algorithm="DLS",
        heuristic_name="none",
        actions=actions_out if found else [],
        path=path_out if found else [],
        cost=final_cost if found else float("inf"),
        steps=len(actions_out) if found else 0,
        nodes_expanded=nodes_expanded,
        max_frontier_size=max_depth_seen + 1,
        peak_memory_kb=round(peak_bytes / 1024.0, 2),
        runtime_ms=round(runtime_ms, 3),
        terminated_reason="goal_reached" if found else status,
    )
