"""Part E: 30-scenario route planning evaluation (seeded from CMS IDs) with 95% CIs."""

from __future__ import annotations

import json
import math
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from config.settings import REPORTS_DIR, RESULTS_DIR, stamp
from environment.world import GridWorld
from part_b.astar import astar_search
from part_b.search_problem import DeliverySearchProblem
from part_b.ucs import ucs_search


def mean_ci_95(values: list[float]) -> dict[str, float]:
    n = len(values)
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / max(1, n - 1)
    se = math.sqrt(var) / math.sqrt(n)
    margin = 1.96 * se
    return {
        "mean": round(mean, 3),
        "ci_low": round(mean - margin, 3),
        "ci_high": round(mean + margin, 3),
        "margin": round(margin, 3),
    }


def generate_cms_scenarios(
    world: GridWorld, n_scenarios: int = 30, n_stops: int = 4
) -> list[tuple[tuple[int, int], tuple[tuple[int, int], ...]]]:
    """Generate ``n_scenarios`` reachable (start, stops) configurations seeded from CMS IDs."""
    rng = np.random.default_rng(486689 + 486683 + 486680)
    free = [
        (int(r), int(c))
        for r, c in np.argwhere(world.grid >= 0)
        if (int(r), int(c)) not in world.one_way_streets
    ]
    scenarios: list[tuple[tuple[int, int], tuple[tuple[int, int], ...]]] = []

    while len(scenarios) < n_scenarios:
        idx = rng.choice(len(free), size=1 + n_stops, replace=False)
        start = free[int(idx[0])]
        stops = tuple(free[int(i)] for i in idx[1:])
        # Quick reachability verification using fast A* on 1st stop or world check
        prob_check = DeliverySearchProblem(world, start=start, stops=(stops[0],))
        if astar_search(prob_check, heuristic_name="manhattan_min").found:
            scenarios.append((start, stops))
    return scenarios


def run_route_30_scenarios(world: GridWorld, save_outputs: bool = True) -> dict[str, Any]:
    """Run UCS, A* (manhattan_min), A* (farthest_stop), and A* (mst_terrain) on 30 scenarios."""
    scenarios = generate_cms_scenarios(world, n_scenarios=30, n_stops=3)
    configs = [
        ("UCS", "none"),
        ("A*", "manhattan_min"),
        ("A*", "farthest_stop"),
        ("A*", "mst_terrain"),
    ]
    metrics: dict[str, dict[str, list[float]]] = {
        f"{alg}:{heur}": {"cost": [], "nodes": [], "runtime_ms": [], "memory_kb": []}
        for alg, heur in configs
    }

    for start, stops in scenarios:
        prob = DeliverySearchProblem(world, start=start, stops=stops)
        for alg, heur in configs:
            key = f"{alg}:{heur}"
            res = ucs_search(prob) if alg == "UCS" else astar_search(prob, heuristic_name=heur)
            if res.found:
                metrics[key]["cost"].append(res.cost)
                metrics[key]["nodes"].append(float(res.nodes_expanded))
                metrics[key]["runtime_ms"].append(res.runtime_ms)
                metrics[key]["memory_kb"].append(res.peak_memory_kb)

    aggregated = {
        key: {
            "n_solved": len(vals["cost"]),
            "cost": mean_ci_95(vals["cost"]),
            "nodes_expanded": mean_ci_95(vals["nodes"]),
            "runtime_ms": mean_ci_95(vals["runtime_ms"]),
            "peak_memory_kb": mean_ci_95(vals["memory_kb"]),
        }
        for key, vals in metrics.items()
    }

    summary = {
        "stamp": stamp(),
        "instance_id": world.instance["instance_id"],
        "n_scenarios": 30,
        "n_stops_per_scenario": 3,
        "configurations": aggregated,
    }

    if save_outputs:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with (RESULTS_DIR / "route_30_scenarios.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        labels = list(aggregated.keys())
        means = [aggregated[k]["nodes_expanded"]["mean"] for k in labels]
        errs = [aggregated[k]["nodes_expanded"]["margin"] for k in labels]
        ax.bar(labels, means, yerr=errs, capsize=5, color=["#7570b3", "#d95f02", "#e7298a", "#1b9e77"])
        ax.set_ylabel("Nodes Expanded (Mean ± 95% CI)")
        ax.set_title(f"30-Scenario Route Planning Comparison (4 Stops)\n{stamp()}", fontsize=9)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "part_e_30_scenarios.png", dpi=150)
        plt.close(fig)

    return summary

