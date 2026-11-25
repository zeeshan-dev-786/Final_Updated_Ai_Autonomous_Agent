"""Part E: Ablation studies (MST heuristic component & temporary road-block twist)."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from config.settings import REPORTS_DIR, RESULTS_DIR, TEMP_BLOCK_PROB_PER_STEP, stamp
from environment.slip_simulator import simulate_stochastic_step
from environment.transitions import WAIT_ACTION
from environment.world import GridWorld
from experiments.route_experiments import generate_cms_scenarios, mean_ci_95
from part_b.astar import astar_search
from part_b.search_problem import DeliverySearchProblem


def run_ablation_studies(world: GridWorld, save_outputs: bool = True) -> dict[str, Any]:
    """Run (1) heuristic ablation (with vs without MST) and (2) temp-block twist ablation."""
    # 1. Heuristic ablation over 30 CMS-seeded scenarios:
    #    mst_terrain (nearest + MST) vs manhattan_min (nearest only, MST ablated)
    scenarios = generate_cms_scenarios(world, n_scenarios=30, n_stops=3)
    with_mst_nodes, no_mst_nodes = [], []
    with_mst_mem, no_mst_mem = [], []

    for start, stops in scenarios:
        prob = DeliverySearchProblem(world, start=start, stops=stops)
        r_full = astar_search(prob, heuristic_name="mst_terrain")
        r_abl = astar_search(prob, heuristic_name="manhattan_min")
        if r_full.found and r_abl.found:
            with_mst_nodes.append(float(r_full.nodes_expanded))
            no_mst_nodes.append(float(r_abl.nodes_expanded))
            with_mst_mem.append(r_full.peak_memory_kb)
            no_mst_mem.append(r_abl.peak_memory_kb)

    full_mean = sum(with_mst_nodes) / len(with_mst_nodes)
    abl_mean = sum(no_mst_nodes) / len(no_mst_nodes)
    node_reduction_pct = (abl_mean - full_mean) / abl_mean * 100.0 if abl_mean > 0 else 0.0

    # 2. Temporary road-block twist ablation (30 stochastic rollouts with blocks ON vs OFF)
    def _rollout_stats(block_prob: float) -> tuple[list[float], list[float]]:
        costs, replans = [], []
        orig_prob = world.temp_blocks.prob_per_step
        world.temp_blocks.prob_per_step = block_prob
        for i in range(30):
            seed = 486689 + i
            rng = np.random.default_rng(seed)
            world.temp_blocks.reset(seed=seed)
            pos = world.start
            target = world.delivery_stops[4]
            total_c = 0.0
            rep = 0
            plan: list[tuple[int, int]] = []
            for t in range(35):
                _, closed = world.temp_blocks.step(t, agent_pos=pos)
                if closed or not plan:
                    if closed:
                        rep += 1
                    res = astar_search(
                        DeliverySearchProblem(world, start=pos, stops=(target,), start_time=t),
                        heuristic_name="mst_terrain",
                    )
                    plan = list(res.actions) if res.found else []
                act = plan.pop(0) if plan else WAIT_ACTION
                out = simulate_stochastic_step(world, pos, act, t, rng)
                pos = out.actual_pos
                total_c += out.step_cost
                if out.slipped or out.wind_drifted:
                    plan.clear()
                if pos == target:
                    break
            costs.append(total_c)
            replans.append(float(rep))
        world.temp_blocks.prob_per_step = orig_prob
        return costs, replans

    costs_on, replans_on = _rollout_stats(TEMP_BLOCK_PROB_PER_STEP)
    costs_off, replans_off = _rollout_stats(0.0)

    summary = {
        "stamp": stamp(),
        "heuristic_ablation_30_scenarios": {
            "with_mst_nodes": mean_ci_95(with_mst_nodes),
            "without_mst_nodes": mean_ci_95(no_mst_nodes),
            "with_mst_memory_kb": mean_ci_95(with_mst_mem),
            "without_mst_memory_kb": mean_ci_95(no_mst_mem),
            "node_reduction_pct": round(node_reduction_pct, 2),
        },
        "temp_block_twist_ablation_30_runs": {
            "blocks_on_cost": mean_ci_95(costs_on),
            "blocks_off_cost": mean_ci_95(costs_off),
            "blocks_on_closure_replans": mean_ci_95(replans_on),
            "blocks_off_closure_replans": mean_ci_95(replans_off),
        },
    }

    if save_outputs:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with (RESULTS_DIR / "ablation_results.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        labels = ["Without MST\n(manhattan_min)", "With MST\n(mst_terrain)"]
        means = [abl_mean, full_mean]
        errs = [
            summary["heuristic_ablation_30_scenarios"]["without_mst_nodes"]["margin"],
            summary["heuristic_ablation_30_scenarios"]["with_mst_nodes"]["margin"],
        ]
        ax.bar(labels, means, yerr=errs, capsize=5, color=["#d95f02", "#1b9e77"], width=0.5)
        ax.set_ylabel("Nodes Expanded (Mean ± 95% CI)")
        ax.set_title(
            f"Heuristic Ablation: {node_reduction_pct:.1f}% Node Reduction\n{stamp()}",
            fontsize=9,
        )
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "part_e_ablation.png", dpi=150)
        plt.close(fig)

    return summary

