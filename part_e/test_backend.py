"""Comprehensive backend test for AgentController, prompt priority, Part D integration, and Part B algorithms."""
import py_compile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from part_e.integration import AgentController


def test_backend_workflow() -> None:
    # 1. Compile check
    py_compile.compile("part_e/app.py", doraise=True)
    py_compile.compile("part_e/integration.py", doraise=True)
    py_compile.compile("part_e/visualizer.py", doraise=True)
    print("1. Syntax check: OK")

    ctrl = AgentController()
    ctrl.world.wind_drift_prob = 0.15
    ctrl.world.slip_probability = 0.29
    orig = list(ctrl._original_stops)

    # 2. Test prompt "deliver at stop 01 first" with A*
    ctrl.algorithm = "A*"
    ctrl.reorder_stops_for_prompt("deliver at stop 01 first")
    assert ctrl.priority_stop == orig[0], f"Expected {orig[0]}, got {ctrl.priority_stop}"
    res = ctrl.plan_route()
    assert res.found, "A* failed to find route with stop 1 first"
    for _ in range(300):
        r = ctrl.step(stochastic=True)
        if r["status"] != "running" or len(ctrl.delivered_order) >= 1:
            break
    assert len(ctrl.delivered_order) >= 1, "No stops delivered"
    first_stop_num = orig.index(ctrl.delivered_order[0]) + 1
    print(f"2. Prompt 'deliver at stop 01 first' (A*): first delivered = Stop {first_stop_num} {ctrl.delivered_order[0]}")
    assert first_stop_num == 1, f"Expected Stop 1 first, got Stop {first_stop_num}"

    # 3. Test Reset
    ctrl.reset()
    ctrl.world.wind_drift_prob = 0.15
    ctrl.world.slip_probability = 0.29
    assert ctrl.time_step == 0
    assert len(ctrl.delivered) == 0
    assert ctrl.priority_stop is None
    assert ctrl.world.delivery_stops == tuple(orig)
    print("3. Reset check: OK")

    # 4. Test Part D dispatch_nl integration with stop priority & avoid_terrains
    out = ctrl.dispatch_nl("Deliver stop 4 first using A* and avoid ford.")
    assert out["success"], f"Part D dispatch_nl failed: {out}"
    assert ctrl.priority_stop == orig[3], f"Expected Stop 4 {orig[3]}, got {ctrl.priority_stop}"
    assert "ford" in ctrl.avoid_terrains
    print("4. Part D dispatch_nl integration: OK")

    # 5. Test all 6 algorithms can plan_route cleanly
    for alg in ["A*", "UCS", "BFS", "Greedy", "IDS", "DLS"]:
        ctrl.reset()
        ctrl.algorithm = alg
        res = ctrl.plan_route()
        print(f"5. Algorithm {alg:6s}: found={res.found}, cost={res.cost:.1f}, steps={res.steps}, nodes={res.nodes_expanded}")
        assert res.found, f"{alg} failed to find a route"

    print("\n=== ALL BACKEND & ALGORITHM TESTS PASSED ===")


if __name__ == "__main__":
    test_backend_workflow()
