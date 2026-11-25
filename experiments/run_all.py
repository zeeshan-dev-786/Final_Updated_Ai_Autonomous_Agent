"""Single-command experiment pipeline reproducing all tables and figures for Parts A–E."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import RESULTS_DIR, stamp
from environment.world import GridWorld
from experiments.ablation import run_ablation_studies
from experiments.rival_experiments import run_rival_experiments
from experiments.route_experiments import run_route_30_scenarios
from part_a.peas import get_part_a_formalisation
from part_a.world_model import benchmark_cost_map
from part_b.comparisons import run_part_b_comparisons
from part_d.llm_experiments import run_part_d_experiments


def run_all_experiments() -> dict[str, object]:
    """Execute the full OEL experimental pipeline and save all JSON & PNG artifacts."""
    print("=" * 72)
    print(stamp())
    print("Running full CS-370 OEL experimental pipeline...")
    print("=" * 72)

    world = GridWorld.from_config()

    print("[1/6] Part A: Cost-map benchmark & PEAS formalisation...")
    part_a_bench = benchmark_cost_map(world, iterations=500, save_outputs=True)
    part_a_peas = get_part_a_formalisation(world)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "part_a_peas.json").open("w", encoding="utf-8") as f:
        json.dump(part_a_peas, f, indent=2)

    print("[2/6] Part B: 6 planners, custom MST heuristic, consistency, and memory limit...")
    part_b = run_part_b_comparisons(world, save_outputs=True)

    print("[3/6] Part C: Minimax vs Alpha-Beta & 30-game interceptor evaluation...")
    part_c = run_rival_experiments(world, save_outputs=True)

    print("[4/6] Part D: LLM Dispatcher (20 requests, validation ablation, traces)...")
    part_d = run_part_d_experiments(world, save_outputs=True)

    print("[5/6] Part E: 30-scenario route evaluation (95% CI)...")
    part_e_routes = run_route_30_scenarios(world, save_outputs=True)

    print("[6/6] Part E: Ablation studies (MST heuristic & temporary road blocks)...")
    part_e_ablation = run_ablation_studies(world, save_outputs=True)

    print("\n" + "=" * 72)
    print("ALL EXPERIMENTS COMPLETE —", stamp())
    print(f"  Part A speed-up: {part_a_bench['speedup']}x")
    mst = next(r for r in part_b["full_6_stops"]["astar_heuristics"] if r["heuristic_name"] == "mst_terrain")
    print(f"  Part B A* (mst_terrain) 6-stop: cost={mst['cost']}, nodes={mst['nodes_expanded']}")
    print(f"  Part C Depth-4 Alpha-Beta savings: {part_c['depth_pruning_comparison'][-1]['saved_pct']}%")
    print(f"  Part D Validation ON crashes: {part_d['validation_enabled']['runtime_crashes']} (caught {part_d['validation_enabled']['caught_invalid_before_exec']})")
    r_mst = part_e_routes["configurations"]["A*:mst_terrain"]["nodes_expanded"]
    print(f"  Part E 30-scenario A*(mst_terrain) nodes: {r_mst['mean']} ± {r_mst['margin']} (95% CI)")
    print(f"  Part E Ablation node reduction from MST: {part_e_ablation['heuristic_ablation_30_scenarios']['node_reduction_pct']}%")
    print("=" * 72)

    return {
        "part_a": part_a_bench,
        "part_b": part_b,
        "part_c": part_c,
        "part_d": part_d,
        "part_e_routes": part_e_routes,
        "part_e_ablation": part_e_ablation,
    }


if __name__ == "__main__":
    run_all_experiments()

