"""Phase 3 tests: all 6 Part B planners, heuristics, consistency, inadmissible gap, and IDS vs A*."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from environment.world import GridWorld
from part_b.comparisons import run_part_b_comparisons


def run_phase3_tests() -> None:
    world = GridWorld.from_config()
    summary = run_part_b_comparisons(world, save_outputs=True)

    full = summary["full_6_stops"]
    ucs = full["ucs"]
    mst = next(r for r in full["astar_heuristics"] if r["heuristic_name"] == "mst_terrain")
    man = next(r for r in full["astar_heuristics"] if r["heuristic_name"] == "manhattan_min")
    far = next(r for r in full["astar_heuristics"] if r["heuristic_name"] == "farthest_stop")
    inadm = next(r for r in full["astar_heuristics"] if r["heuristic_name"] == "weighted_mst")

    assert ucs["found"] and mst["found"], "Full 6-stop search failed!"
    assert abs(ucs["cost"] - mst["cost"]) < 1e-6, "Admissible A* cost must equal UCS optimal cost!"
    assert mst["nodes_expanded"] <= man["nodes_expanded"], "MST should expand <= manhattan_min nodes"

    mst_cons = next(c for c in full["consistency"] if c["heuristic"] == "mst_terrain")
    assert mst_cons["consistent"], f"MST heuristic had consistency violations: {mst_cons}"

    for algo_res in summary["all_six_algorithms_subproblem"]:
        assert algo_res["found"], f"{algo_res['algorithm']} failed on subproblem!"

    print(summary["stamp"])
    print("6-Stop Results:")
    print(f"  UCS:           cost={ucs['cost']:.1f}, nodes={ucs['nodes_expanded']}, time={ucs['runtime_ms']}ms, mem={ucs['peak_memory_kb']}KB")
    print(f"  Greedy (MST):  cost={full['greedy_mst']['cost']:.1f}, nodes={full['greedy_mst']['nodes_expanded']}, time={full['greedy_mst']['runtime_ms']}ms")
    print(f"  A* manhattan:  cost={man['cost']:.1f}, nodes={man['nodes_expanded']}, time={man['runtime_ms']}ms, mem={man['peak_memory_kb']}KB")
    print(f"  A* farthest:   cost={far['cost']:.1f}, nodes={far['nodes_expanded']}, time={far['runtime_ms']}ms, mem={far['peak_memory_kb']}KB")
    print(f"  A* mst_terrain:cost={mst['cost']:.1f}, nodes={mst['nodes_expanded']}, time={mst['runtime_ms']}ms, mem={mst['peak_memory_kb']}KB, consistent={mst_cons['consistent']}")
    print(f"  A* weighted:   cost={inadm['cost']:.1f}, nodes={inadm['nodes_expanded']}, time={inadm['runtime_ms']}ms, gap={full['inadmissible_gap_pct']}%")
    print("All 6 Algorithms (1-stop subproblem):")
    for r in summary["all_six_algorithms_subproblem"]:
        print(f"  {r['algorithm']:8s}: cost={r['cost']:.1f}, steps={r['steps']}, nodes={r['nodes_expanded']}, mem={r['peak_memory_kb']}KB")
    mem = summary["ids_vs_astar_memory"]
    print(f"Memory-limit ({mem['memory_limit_kb']}KB) IDS vs A*:")
    print(f"  IDS: found={mem['ids']['found']}, nodes={mem['ids']['nodes_expanded']}, mem={mem['ids']['peak_memory_kb']}KB, reason={mem['ids']['terminated_reason']}")
    print(f"  A*:  found={mem['astar']['found']}, nodes={mem['astar']['nodes_expanded']}, mem={mem['astar']['peak_memory_kb']}KB, reason={mem['astar']['terminated_reason']}")
    print("Phase 3 tests PASSED.")


if __name__ == "__main__":
    run_phase3_tests()
