"""Part D: 20 dispatcher requests, validation ablation, direct-planner comparison, and traces."""

from __future__ import annotations

import json
from typing import Any

from config.settings import RESULTS_DIR, stamp
from environment.world import GridWorld
from part_d.dispatcher import LLMDispatcher
from part_d.tools import execute_plan_route, set_active_world

DISPATCHER_REQUESTS: list[dict[str, Any]] = [
    # 1-5: Basic
    {"id": 1, "group": "Basic", "text": "Plan a route to deliver stop 3 first.", "direct_args": {"algorithm": "A*", "stop_order": [3]}},
    {"id": 2, "group": "Basic", "text": "Plan a route to deliver all parcels using UCS.", "direct_args": {"algorithm": "UCS"}},
    {"id": 3, "group": "Basic", "text": "Deliver stop 1 then stop 4 using A*.", "direct_args": {"algorithm": "A*", "stop_order": [1, 4]}},
    {"id": 4, "group": "Basic", "text": "Inspect active temporary road blocks at time 0.", "direct_args": None},
    {"id": 5, "group": "Basic", "text": "Simulate the world for 5 steps.", "direct_args": None},
    # 6-10: Route constraints
    {"id": 6, "group": "Route constraints", "text": "Plan a route with A* and avoid mud.", "direct_args": {"algorithm": "A*", "avoid_terrains": ["mud"]}},
    {"id": 7, "group": "Route constraints", "text": "Plan a route with UCS and avoid ford.", "direct_args": {"algorithm": "UCS", "avoid_terrains": ["ford"]}},
    {"id": 8, "group": "Route constraints", "text": "Use Greedy to deliver stop 2 first.", "direct_args": {"algorithm": "Greedy", "stop_order": [2]}},
    {"id": 9, "group": "Route constraints", "text": "Plan a route with A* with cost under 200.", "direct_args": {"algorithm": "A*", "max_cost": 200.0}},
    {"id": 10, "group": "Route constraints", "text": "Simulate the world for 10 steps to check wind drift.", "direct_args": None},
    # 11-15: Multiple constraints (including 1 invalid/edge request)
    {"id": 11, "group": "Multiple constraints", "text": "Deliver stop 4 then stop 5 using A* and avoid mud.", "direct_args": {"algorithm": "A*", "stop_order": [4, 5], "avoid_terrains": ["mud"]}},
    {"id": 12, "group": "Multiple constraints", "text": "Deliver stop 6 then stop 1 using UCS with cost under 250.", "direct_args": {"algorithm": "UCS", "stop_order": [6, 1], "max_cost": 250.0}},
    {"id": 13, "group": "Multiple constraints", "text": "Inspect road blocks and one-way street status at time 3.", "direct_args": None},
    {"id": 14, "group": "Multiple constraints", "text": "Plan a route to deliver stop 9 first using A*.", "direct_args": None},  # Invalid stop 9
    {"id": 15, "group": "Multiple constraints", "text": "Deliver stop 2 then stop 3 using A* and avoid ford.", "direct_args": {"algorithm": "A*", "stop_order": [2, 3], "avoid_terrains": ["ford"]}},
    # 16-20: Complex (including invalid algorithm / terrain edge cases)
    {"id": 16, "group": "Complex", "text": "Plan a route using fast_astar and avoid mud.", "direct_args": None},  # Invalid algorithm
    {"id": 17, "group": "Complex", "text": "Deliver stop 5 then stop 2 using A* and avoid lava.", "direct_args": None},  # Invalid terrain
    {"id": 18, "group": "Complex", "text": "Deliver stop 1 then stop 3 then stop 6 using A* with cost under 220.", "direct_args": {"algorithm": "A*", "stop_order": [1, 3, 6], "max_cost": 220.0}},
    {"id": 19, "group": "Complex", "text": "Simulate 12 steps under wind drift and temporary road closures.", "direct_args": None},
    {"id": 20, "group": "Complex", "text": "Deliver stop 4 then stop 2 then stop 5 using A* and avoid mud.", "direct_args": {"algorithm": "A*", "stop_order": [4, 2, 5], "avoid_terrains": ["mud"]}},
]


def run_part_d_experiments(world: GridWorld, save_outputs: bool = True) -> dict[str, Any]:
    """Run all 20 requests with validation off/on and compare against direct planner."""
    set_active_world(world)
    disp_no_val = LLMDispatcher(world, use_validation=False)
    disp_with_val = LLMDispatcher(world, use_validation=True)

    no_val_runs = [disp_no_val.dispatch(req["text"]) for req in DISPATCHER_REQUESTS]
    with_val_runs = [disp_with_val.dispatch(req["text"]) for req in DISPATCHER_REQUESTS]

    # Direct planner comparison on the valid routing requests
    direct_comparisons = []
    for req, run in zip(DISPATCHER_REQUESTS, with_val_runs):
        if req["direct_args"] is not None:
            d_res = execute_plan_route(**req["direct_args"])
            llm_cost = run["result"]["cost"] if run["result"] else None
            direct_comparisons.append(
                {
                    "id": req["id"],
                    "direct_success": d_res["found"] and d_res["within_budget"],
                    "direct_cost": d_res["cost"],
                    "llm_success": run["success"],
                    "llm_cost": llm_cost,
                    "llm_tool_calls": run["tool_calls"],
                }
            )

    runtime_crashes_no_val = sum(1 for r in no_val_runs if "runtime_error" in r)
    caught_by_val = sum(1 for r in with_val_runs if r.get("rejected_by_validator"))

    summary: dict[str, Any] = {
        "stamp": stamp(),
        "backend": disp_with_val.backend,
        "total_requests": len(DISPATCHER_REQUESTS),
        "validation_disabled": {
            "success_count": sum(1 for r in no_val_runs if r["success"]),
            "runtime_crashes": runtime_crashes_no_val,
        },
        "validation_enabled": {
            "success_count": sum(1 for r in with_val_runs if r["success"]),
            "caught_invalid_before_exec": caught_by_val,
            "runtime_crashes": sum(1 for r in with_val_runs if "runtime_error" in r),
        },
        "direct_vs_llm_routing": {
            "routing_cases": len(direct_comparisons),
            "direct_success_rate": round(
                sum(1 for c in direct_comparisons if c["direct_success"]) / len(direct_comparisons), 4
            ),
            "llm_success_rate": round(
                sum(1 for c in direct_comparisons if c["llm_success"]) / len(direct_comparisons), 4
            ),
            "avg_llm_tool_calls": round(
                sum(c["llm_tool_calls"] for c in direct_comparisons) / len(direct_comparisons), 2
            ),
            "cases": direct_comparisons,
        },
        "sample_traces_sense_reason_act": [
            with_val_runs[0]["trace"],
            with_val_runs[10]["trace"],
            with_val_runs[13]["trace"],  # Shows validator catching invalid stop 9
        ],
    }

    if save_outputs:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with (RESULTS_DIR / "part_d_results.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary
