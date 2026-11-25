"""Part B: Heuristic comparison, consistency check, inadmissible gap, and IDS vs A* memory."""

from __future__ import annotations

from dataclasses import asdict
import json
from typing import Any

import matplotlib.pyplot as plt

from config.settings import REPORTS_DIR, RESULTS_DIR, stamp
from environment.world import GridWorld
from part_b.astar import astar_search
from part_b.bfs import bfs_search
from part_b.dls import dls_search
from part_b.greedy import greedy_search
from part_b.ids import ids_search
from part_b.search_problem import DeliverySearchProblem
from part_b.ucs import ucs_search


def run_part_b_comparisons(world: GridWorld, save_outputs: bool = True) -> dict[str, Any]:
    """Run all required Part B comparisons on the group's instance."""
    # 1. Full 6-stop comparison: UCS, Greedy, A* (baselines + custom + inadmissible)
    full_problem = DeliverySearchProblem(world)
    ucs_res = ucs_search(full_problem)
    greedy_res = greedy_search(full_problem, heuristic_name="mst_terrain")

    heuristic_results = []
    consistency_reports = []
    for h_name in ("manhattan_min", "farthest_stop", "mst_terrain", "weighted_mst"):
        res, c_stats = astar_search(full_problem, heuristic_name=h_name, check_consistency=True)
        heuristic_results.append(asdict(res))
        consistency_reports.append(c_stats)

    # Optimal reference cost from admissible A* (mst_terrain)
    opt_res = next(r for r in heuristic_results if r["heuristic_name"] == "mst_terrain")
    inadm_res = next(r for r in heuristic_results if r["heuristic_name"] == "weighted_mst")
    gap_pct = (
        (inadm_res["cost"] - opt_res["cost"]) / opt_res["cost"] * 100.0
        if opt_res["found"] and opt_res["cost"] > 0
        else 0.0
    )

    # 2. All 6 algorithms on a 1-stop tractable sub-problem (so DLS & IDS complete cleanly)
    sub_stops = (world.delivery_stops[3],)  # [11, 20] close to start [11, 19], or [15, 23]
    # Pick a stop ~8-15 steps away so DLS/IDS do meaningful search
    sub_stops_mid = (world.delivery_stops[4],)  # [15, 23]
    sub_problem = DeliverySearchProblem(world, stops=sub_stops_mid)
    all_six = [
        asdict(bfs_search(sub_problem)),
        asdict(ucs_search(sub_problem)),
        asdict(dls_search(sub_problem, depth_limit=20)),
        asdict(ids_search(sub_problem, max_depth=20)),
        asdict(greedy_search(sub_problem, heuristic_name="mst_terrain")),
        asdict(astar_search(sub_problem, heuristic_name="mst_terrain")),
    ]

    # 3. IDS vs A* under a tight memory limit on a 4-stop sub-problem
    mem_stops = (
        world.delivery_stops[0],
        world.delivery_stops[2],
        world.delivery_stops[3],
        world.delivery_stops[4],
    )
    mem_problem = DeliverySearchProblem(world, stops=mem_stops)
    mem_limit_kb = 40.0
    ids_mem = asdict(ids_search(mem_problem, max_depth=35, max_nodes=30000, memory_limit_kb=mem_limit_kb))
    astar_mem = asdict(
        astar_search(mem_problem, heuristic_name="manhattan_min", memory_limit_kb=mem_limit_kb)
    )

    summary: dict[str, Any] = {
        "stamp": stamp(),
        "instance_id": world.instance["instance_id"],
        "full_6_stops": {
            "ucs": asdict(ucs_res),
            "greedy_mst": asdict(greedy_res),
            "astar_heuristics": heuristic_results,
            "consistency": consistency_reports,
            "inadmissible_gap_pct": round(gap_pct, 2),
        },
        "all_six_algorithms_subproblem": all_six,
        "ids_vs_astar_memory": {
            "memory_limit_kb": mem_limit_kb,
            "ids": ids_mem,
            "astar": astar_mem,
        },
    }

    if save_outputs:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        with (RESULTS_DIR / "part_b_comparisons.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # Plot A* heuristic comparison (nodes expanded & cost)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        names = [r["heuristic_name"] for r in heuristic_results]
        nodes = [r["nodes_expanded"] for r in heuristic_results]
        costs = [r["cost"] for r in heuristic_results]

        axes[0].bar(names, nodes, color=["#7570b3", "#d95f02", "#1b9e77", "#e7298a"])
        axes[0].set_title("Nodes Expanded (6-Stop A*)")
        axes[0].set_ylabel("Nodes Expanded")
        axes[0].tick_params(axis="x", rotation=20)

        axes[1].bar(names, costs, color=["#7570b3", "#d95f02", "#1b9e77", "#e7298a"])
        axes[1].set_title("Solution Cost (6-Stop A*)")
        axes[1].set_ylabel("Total Path Cost")
        axes[1].tick_params(axis="x", rotation=20)

        fig.suptitle(f"Part B Heuristic Comparison — {stamp()}", fontsize=9)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "part_b_heuristics.png", dpi=150)
        plt.close(fig)

    return summary
