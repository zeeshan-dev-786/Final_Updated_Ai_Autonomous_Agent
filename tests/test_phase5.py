"""Phase 5 tests: Part D tools, validator, 20 dispatcher requests, and Sense-Reason-Act traces."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from environment.world import GridWorld
from part_d.llm_experiments import run_part_d_experiments


def run_phase5_tests() -> None:
    world = GridWorld.from_config()
    summary = run_part_d_experiments(world, save_outputs=True)

    assert summary["total_requests"] == 20
    assert summary["validation_disabled"]["runtime_crashes"] > 0
    assert summary["validation_enabled"]["runtime_crashes"] == 0
    assert summary["validation_enabled"]["caught_invalid_before_exec"] >= 3

    print(summary["stamp"])
    print(f"Backend: {summary['backend']}")
    print(
        f"Validation OFF: successes={summary['validation_disabled']['success_count']}/20, "
        f"runtime_crashes={summary['validation_disabled']['runtime_crashes']}"
    )
    print(
        f"Validation ON:  successes={summary['validation_enabled']['success_count']}/20, "
        f"caught_before_exec={summary['validation_enabled']['caught_invalid_before_exec']}, "
        f"runtime_crashes={summary['validation_enabled']['runtime_crashes']}"
    )
    d_cmp = summary["direct_vs_llm_routing"]
    print(
        f"Direct vs LLM ({d_cmp['routing_cases']} routing cases): "
        f"direct_success={d_cmp['direct_success_rate']*100:.1f}%, "
        f"llm_success={d_cmp['llm_success_rate']*100:.1f}%, "
        f"avg_tool_calls={d_cmp['avg_llm_tool_calls']}"
    )
    print("Phase 5 tests PASSED.")


if __name__ == "__main__":
    run_phase5_tests()
