"""Part D: LangChain-compatible tools for the LLM Dispatcher."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool
import numpy as np

from environment.slip_simulator import simulate_stochastic_step
from environment.transitions import WAIT_ACTION
from environment.world import GridWorld
from part_b.astar import astar_search
from part_b.bfs import bfs_search
from part_b.dls import dls_search
from part_b.greedy import greedy_search
from part_b.ids import ids_search
from part_b.search_problem import DeliverySearchProblem
from part_b.ucs import ucs_search

# Shared runtime world reference used by tool invocations
_ACTIVE_WORLD: GridWorld | None = None


def set_active_world(world: GridWorld) -> None:
    global _ACTIVE_WORLD
    _ACTIVE_WORLD = world


def get_active_world() -> GridWorld:
    global _ACTIVE_WORLD
    if _ACTIVE_WORLD is None:
        _ACTIVE_WORLD = GridWorld.from_config()
    return _ACTIVE_WORLD


def execute_plan_route(
    algorithm: str = "A*",
    stop_order: list[int] | None = None,
    avoid_terrains: list[str] | None = None,
    heuristic: str = "mst_terrain",
    max_cost: float | None = None,
) -> dict[str, Any]:
    """Call Part B planners on the active GridWorld."""
    world = get_active_world()
    stops = world.delivery_stops
    target_stops = stops
    required_order = None
    if stop_order:
        ordered = tuple(stops[i - 1] for i in stop_order)
        if len(ordered) < len(stops):
            # Deliver requested stops first in order, then remaining stops
            remaining = tuple(s for s in stops if s not in ordered)
            required_order = ordered
            target_stops = ordered + remaining
        else:
            required_order = ordered
            target_stops = ordered

    problem = DeliverySearchProblem(
        world,
        stops=target_stops,
        avoid_terrains=frozenset(avoid_terrains or []),
        required_order=required_order,
    )

    alg = algorithm.strip().upper()
    if alg == "BFS":
        res = bfs_search(problem)
    elif alg == "UCS":
        res = ucs_search(problem)
    elif alg == "DLS":
        res = dls_search(problem, depth_limit=30)
    elif alg == "IDS":
        res = ids_search(problem, max_depth=30)
    elif alg == "GREEDY":
        res = greedy_search(problem, heuristic_name=heuristic)
    elif alg in ("A*", "ASTAR"):
        res = astar_search(problem, heuristic_name=heuristic)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    within_budget = True if max_cost is None else (res.found and res.cost <= max_cost)
    return {
        "found": res.found,
        "within_budget": within_budget,
        "algorithm": res.algorithm,
        "heuristic": res.heuristic_name,
        "cost": res.cost,
        "steps": res.steps,
        "nodes_expanded": res.nodes_expanded,
        "actions": res.actions[:15],  # preview
        "all_actions": res.actions,
        "path": res.path,
    }


def execute_simulate(
    actions: list[tuple[int, int]] | None = None,
    steps: int = 5,
    seed: int = 486689,
) -> dict[str, Any]:
    """Advance the stochastic world (slip, wind_drift, temporary road blocks)."""
    world = get_active_world()
    rng = np.random.default_rng(seed)
    world.temp_blocks.reset(seed=seed)

    pos = world.start
    total_cost = 0.0
    slips = 0
    drifts = 0
    closures_seen = 0
    act_seq = actions if actions else []

    for t in range(steps):
        _, newly_closed = world.temp_blocks.step(current_time=t, agent_pos=pos)
        closures_seen += len(newly_closed)
        act = tuple(act_seq[t]) if t < len(act_seq) else WAIT_ACTION
        outcome = simulate_stochastic_step(world, pos, act, t, rng)
        pos = outcome.actual_pos
        total_cost += outcome.step_cost
        slips += int(outcome.slipped)
        drifts += int(outcome.wind_drifted)

    return {
        "final_pos": pos,
        "steps_simulated": steps,
        "total_cost": round(total_cost, 2),
        "slips": slips,
        "wind_drifts": drifts,
        "new_temp_blocks": closures_seen,
        "active_temp_blocks": dict(
            (str(k), v) for k, v in world.temp_blocks.active_blocks.items()
        ),
    }


def execute_inspect_road_blocks(at_time: int = 0) -> dict[str, Any]:
    """Custom twist tool: inspect active temporary road blocks, one-way streets, and wind drift."""
    world = get_active_world()
    active = {
        str(cell): {"expires_at": exp, "remaining_steps": max(0, exp - at_time)}
        for cell, exp in world.temp_blocks.active_blocks.items()
        if at_time < exp
    }
    return {
        "at_time": at_time,
        "active_temporary_blocks": active,
        "active_count": len(active),
        "one_way_street_count": len(world.one_way_streets),
        "wind_direction": world.wind_direction,
        "wind_drift_probability": world.wind_drift_prob,
    }


@tool
def plan_route(
    algorithm: str = "A*",
    stop_order: list[int] | None = None,
    avoid_terrains: list[str] | None = None,
    heuristic: str = "mst_terrain",
    max_cost: float | None = None,
) -> dict[str, Any]:
    """Plan a multi-stop delivery route using Part B search algorithms."""
    return execute_plan_route(
        algorithm=algorithm,
        stop_order=stop_order,
        avoid_terrains=avoid_terrains,
        heuristic=heuristic,
        max_cost=max_cost,
    )


@tool
def simulate(steps: int = 5, seed: int = 486689) -> dict[str, Any]:
    """Simulate the stochastic world for a number of steps with slip, wind drift, and road blocks."""
    return execute_simulate(steps=steps, seed=seed)


@tool
def inspect_road_blocks(at_time: int = 0) -> dict[str, Any]:
    """Inspect active random temporary road blocks, expiry times, one-way streets, and wind drift."""
    return execute_inspect_road_blocks(at_time=at_time)


DISPATCHER_TOOLS = [plan_route, simulate, inspect_road_blocks]
