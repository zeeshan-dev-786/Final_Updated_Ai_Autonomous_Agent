"""Part B: Iterative Deepening Search (IDS) implemented from scratch."""

from __future__ import annotations

import time
import tracemalloc

from part_b.dls import dls_search
from part_b.search_problem import DeliverySearchProblem, SearchResult


def ids_search(
    problem: DeliverySearchProblem,
    max_depth: int = 35,
    max_nodes: int | None = None,
    memory_limit_kb: float | None = None,
) -> SearchResult:
    """Run Iterative Deepening Search by repeatedly invoking DLS."""
    tracemalloc.start()
    t0 = time.perf_counter()

    total_expanded = 0
    max_stack = 0

    for depth in range(max_depth + 1):
        remaining_nodes = None if max_nodes is None else max(1, max_nodes - total_expanded)
        res = dls_search(problem, depth_limit=depth, max_nodes=remaining_nodes)
        total_expanded += res.nodes_expanded
        max_stack = max(max_stack, res.max_frontier_size)

        _, peak_bytes = tracemalloc.get_traced_memory()
        peak_kb = peak_bytes / 1024.0

        if res.found:
            runtime_ms = (time.perf_counter() - t0) * 1000.0
            tracemalloc.stop()
            return SearchResult(
                found=True,
                algorithm="IDS",
                heuristic_name="none",
                actions=res.actions,
                path=res.path,
                cost=res.cost,
                steps=res.steps,
                nodes_expanded=total_expanded,
                max_frontier_size=max_stack,
                peak_memory_kb=round(max(peak_kb, res.peak_memory_kb), 2),
                runtime_ms=round(runtime_ms, 3),
            )

        if memory_limit_kb is not None and peak_kb >= memory_limit_kb:
            runtime_ms = (time.perf_counter() - t0) * 1000.0
            tracemalloc.stop()
            return SearchResult(
                found=False,
                algorithm="IDS",
                heuristic_name="none",
                actions=[],
                path=[],
                cost=float("inf"),
                steps=0,
                nodes_expanded=total_expanded,
                max_frontier_size=max_stack,
                peak_memory_kb=round(peak_kb, 2),
                runtime_ms=round(runtime_ms, 3),
                terminated_reason="memory_limit",
            )

        if max_nodes is not None and total_expanded >= max_nodes:
            break
        if res.terminated_reason == "failure":
            break

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return SearchResult(
        found=False,
        algorithm="IDS",
        heuristic_name="none",
        actions=[],
        path=[],
        cost=float("inf"),
        steps=0,
        nodes_expanded=total_expanded,
        max_frontier_size=max_stack,
        peak_memory_kb=round(peak_bytes / 1024.0, 2),
        runtime_ms=round(runtime_ms, 3),
        terminated_reason="depth_or_node_limit",
    )
