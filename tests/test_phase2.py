"""Phase 2 tests: GridWorld, twists, transitions, slip simulator, Part A benchmark and PEAS."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from environment.slip_simulator import simulate_stochastic_step
from environment.transitions import WAIT_ACTION, apply_deterministic_action, get_legal_actions, is_move_legal
from environment.world import CARDINAL_DIRS, GridWorld
from part_a.peas import get_part_a_formalisation
from part_a.world_model import benchmark_cost_map


def run_phase2_tests() -> None:
    world = GridWorld.from_config()
    assert len(world.one_way_streets) > 0, "Expected one-way streets to be generated"
    assert world._all_stops_mutually_reachable(world.one_way_streets), "One-way streets broke reachability!"

    # Test one-way constraint enforcement
    ow_cell, allowed_dir = next(iter(world.one_way_streets.items()))
    for d in CARDINAL_DIRS:
        if d != allowed_dir:
            assert not is_move_legal(world, ow_cell, d), "Illegal outgoing one-way move was allowed!"

    # Test WAIT action
    legal = get_legal_actions(world, world.start, at_time=0, include_wait=True)
    assert WAIT_ACTION in legal
    nxt, cost = apply_deterministic_action(world, world.start, WAIT_ACTION)
    assert nxt == world.start and cost == 1.0

    # Test stochastic simulator over 100 steps
    rng = np.random.default_rng(486689)
    slips = 0
    drifts = 0
    for t in range(100):
        acts = [a for a in get_legal_actions(world, world.start, at_time=t, include_wait=False)]
        if acts:
            outcome = simulate_stochastic_step(world, world.start, acts[0], t, rng)
            assert world.is_traversable(outcome.actual_pos, at_time=t)
            slips += int(outcome.slipped)
            drifts += int(outcome.wind_drifted)
    assert slips > 0, "Expected at least one slip in 100 stochastic steps"

    # Part A benchmark
    bench = benchmark_cost_map(world, iterations=500, save_outputs=True)
    assert bench["speedup"] > 1.0, f"Expected NumPy speedup > 1.0, got {bench['speedup']}"

    # Part A PEAS & classification
    formal = get_part_a_formalisation(world)
    assert len(formal["environment_classification"]) == 6

    print(bench["stamp"])
    print(f"One-way streets: {len(world.one_way_streets)} road cells (reachability verified)")
    print(f"Stochastic test (100 steps): slips={slips}, wind_drifts={drifts}")
    print(
        f"Benchmark (500 iters, 26x26): Python={bench['python_avg_ms']} ms, "
        f"NumPy={bench['numpy_avg_ms']} ms, Speed-up={bench['speedup']}x"
    )
    print("Phase 2 tests PASSED.")


if __name__ == "__main__":
    run_phase2_tests()
