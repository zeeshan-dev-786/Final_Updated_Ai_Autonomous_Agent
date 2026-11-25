"""Phase 4 tests: Minimax, Alpha-Beta pruning, weight tuning, slip replanning, and 30 games."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from environment.world import GridWorld
from part_c.game_experiments import run_part_c_experiments


def run_phase4_tests() -> None:
    world = GridWorld.from_config()
    summary = run_part_c_experiments(world, n_games=30, save_outputs=True)

    print(summary["stamp"])
    print("Minimax vs Alpha-Beta Pruning:")
    for r in summary["depth_pruning_comparison"]:
        assert r["alpha_beta_nodes"] <= r["minimax_nodes"]
        print(
            f"  Depth {r['depth']}: Minimax={r['minimax_nodes']}, "
            f"Alpha-Beta={r['alpha_beta_nodes']}, Saved={r['saved_pct']}%"
        )

    gs = summary["games_summary"]
    assert gs["n_games"] == 30
    assert gs["total_slips"] > 0
    print("30-Game Interceptor Evaluation (Stochastic slip=0.29 + wind_drift + temp blocks):")
    print(f"  Wins:   {gs['wins']}/{gs['n_games']} ({gs['win_rate']*100:.1f}%, 95% CI {gs['win_ci_95']})")
    print(f"  Draws:  {gs['draws']}/{gs['n_games']} ({gs['draw_rate']*100:.1f}%, 95% CI {gs['draw_ci_95']})")
    print(f"  Losses: {gs['losses']}/{gs['n_games']} ({gs['loss_rate']*100:.1f}%, 95% CI {gs['loss_ci_95']})")
    print(
        f"  Avg Cost (Stochastic vs Deterministic): {gs['avg_cost_stochastic']} vs "
        f"{gs['avg_cost_deterministic']} (Extra={gs['extra_cost_due_to_slip']})"
    )
    print(f"  Avg Replans/Game: {gs['avg_replans_per_game']}, Total Slips: {gs['total_slips']}")
    print("Phase 4 tests PASSED.")


if __name__ == "__main__":
    run_phase4_tests()
