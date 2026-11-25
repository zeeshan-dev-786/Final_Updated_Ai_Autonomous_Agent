"""Phase 6 tests: AgentController integration and stamped visualizer output."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import REPORTS_DIR, stamp
from part_e.integration import AgentController
from part_e.visualizer import render_world_figure


def run_phase6_tests() -> None:
    ctrl = AgentController()
    plan_res = ctrl.plan_route()
    assert plan_res.found, "Initial A* route planning failed!"

    for _ in range(10):
        out = ctrl.step(stochastic=True)
        if out["status"] != "running":
            break

    nl_out = ctrl.dispatch_nl("Inspect active temporary road blocks at time 0.")
    assert nl_out["success"], "Dispatcher failed inside AgentController!"

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig = render_world_figure(ctrl)
    out_img = REPORTS_DIR / "part_e_ui_snapshot.png"
    fig.savefig(out_img, dpi=150)
    plt.close(fig)

    print(stamp())
    print(f"Initial plan: cost={plan_res.cost:.1f}, steps={plan_res.steps}, nodes={plan_res.nodes_expanded}")
    print(f"After 10 steps: pos={ctrl.agent_pos}, rival={ctrl.rival_pos}, cost={ctrl.total_cost:.1f}, slips={ctrl.slips}")
    print(f"Saved UI snapshot: {out_img}")
    print("Phase 6 tests PASSED.")


if __name__ == "__main__":
    run_phase6_tests()
