"""Part B: Custom admissible/consistent MST heuristic, baselines, and inadmissible variant."""

from __future__ import annotations

from typing import Callable

from part_b.search_problem import DeliverySearchProblem, DeliveryState

HeuristicFn = Callable[[DeliverySearchProblem, DeliveryState], float]


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def zero_heuristic(problem: DeliverySearchProblem, state: DeliveryState) -> float:
    return 0.0


def manhattan_min_baseline(problem: DeliverySearchProblem, state: DeliveryState) -> float:
    """Baseline 1: Minimum Manhattan distance to any undelivered stop * min_terrain_cost."""
    undelivered = problem.undelivered_stops(state)
    if not undelivered:
        return 0.0
    pos = state[0]
    min_dist = min(manhattan(pos, stop) for stop in undelivered)
    return problem.min_terrain_cost * float(min_dist)


def farthest_stop_baseline(problem: DeliverySearchProblem, state: DeliveryState) -> float:
    """Baseline 2: Manhattan distance to the farthest undelivered stop * min_terrain_cost."""
    undelivered = problem.undelivered_stops(state)
    if not undelivered:
        return 0.0
    pos = state[0]
    max_dist = max(manhattan(pos, stop) for stop in undelivered)
    return problem.min_terrain_cost * float(max_dist)


def mst_terrain_heuristic(problem: DeliverySearchProblem, state: DeliveryState) -> float:
    """Custom heuristic: nearest undelivered stop + Prim's MST over undelivered stops.

    h(s) = min_{u in U(s)} c_min * d1(pos, u) + MST(U(s), c_min * d1).
    Provably admissible and consistent under one-way streets, wind drift, and temporary blocks.
    """
    undelivered = problem.undelivered_stops(state)
    if not undelivered:
        return 0.0

    pos = state[0]
    nearest_cost = problem.min_terrain_cost * float(
        min(abs(pos[0] - u[0]) + abs(pos[1] - u[1]) for u in undelivered)
    )
    if len(undelivered) == 1:
        return nearest_cost

    n = len(undelivered)
    in_tree = [False] * n
    min_edge = [float("inf")] * n
    min_edge[0] = 0.0
    total_mst = 0.0

    for _ in range(n):
        u = -1
        best = float("inf")
        for i in range(n):
            if not in_tree[i] and min_edge[i] < best:
                best = min_edge[i]
                u = i
        in_tree[u] = True
        total_mst += best
        ux, uy = undelivered[u]
        for v in range(n):
            if not in_tree[v]:
                d = problem.min_terrain_cost * float(
                    abs(ux - undelivered[v][0]) + abs(uy - undelivered[v][1])
                )
                if d < min_edge[v]:
                    min_edge[v] = d

    return nearest_cost + total_mst


def inadmissible_weighted_mst(
    problem: DeliverySearchProblem, state: DeliveryState, weight: float = 5.0
) -> float:
    """Intentionally inadmissible weighted MST heuristic (faster, may be suboptimal)."""
    return weight * mst_terrain_heuristic(problem, state)


HEURISTICS: dict[str, HeuristicFn] = {
    "zero": zero_heuristic,
    "manhattan_min": manhattan_min_baseline,
    "farthest_stop": farthest_stop_baseline,
    "mst_terrain": mst_terrain_heuristic,
    "weighted_mst": inadmissible_weighted_mst,
}
