"""Part C: Depth pruning comparison, weight tuning, slip replanning, and 30-game evaluation."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from config.settings import REPORTS_DIR, RESULTS_DIR, stamp
from environment.slip_simulator import simulate_stochastic_step
from environment.transitions import WAIT_ACTION, apply_deterministic_action
from environment.world import GridWorld
from part_b.astar import astar_search
from part_b.search_problem import DeliverySearchProblem
from part_c.alpha_beta import alpha_beta_search
from part_c.evaluation import EvalWeights
from part_c.game_state import GameState
from part_c.minimax import minimax_search


def wilson_ci_95(wins: int, n: int) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    z = 1.96
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4))


def _spawn_rival_near_stops(world: GridWorld, rng: np.random.Generator) -> tuple[int, int]:
    """Pick a valid rival starting cell near the middle of the delivery stops."""
    free = [
        (int(r), int(c))
        for r, c in np.argwhere(world.grid >= 0)
        if (int(r), int(c)) != world.start and (int(r), int(c)) not in world.delivery_stops
    ]
    # Pick a cell at moderate distance (6 to 14 Manhattan steps from start)
    candidates = [
        cell
        for cell in free
        if 6 <= abs(cell[0] - world.start[0]) + abs(cell[1] - world.start[1]) <= 14
    ]
    pool = candidates if candidates else free
    return pool[int(rng.integers(0, len(pool)))]


def play_single_game(
    world: GridWorld,
    seed: int,
    weights: EvalWeights,
    stochastic: bool = True,
    max_steps: int = 80,
    search_depth: int | None = None,
) -> dict[str, Any]:
    """Play one full delivery-vs-interceptor game and record outcome and replanning stats."""
    rng = np.random.default_rng(seed)
    world.temp_blocks.reset(seed=seed)
    depth = search_depth if search_depth is not None else world.adversary_depth

    stop_to_idx = {s: i for i, s in enumerate(world.delivery_stops)}
    goal_mask = (1 << len(world.delivery_stops)) - 1

    agent_pos = world.start
    rival_pos = _spawn_rival_near_stops(world, rng)
    delivered_mask = 0
    total_cost = 0.0
    slips = 0
    wind_drifts = 0
    replans = 0
    outcome = "draw"

    planned_actions: list[tuple[int, int]] = []
    need_replan = True

    for t in range(max_steps):
        _, newly_closed = world.temp_blocks.step(current_time=t, agent_pos=agent_pos)
        if newly_closed:
            need_replan = True

        rival_dist = abs(agent_pos[0] - rival_pos[0]) + abs(agent_pos[1] - rival_pos[1])
        if rival_dist <= 5:
            # Local adversarial window: use Alpha-Beta search
            g_state = GameState(
                agent_pos=agent_pos,
                rival_pos=rival_pos,
                delivered_mask=delivered_mask,
                is_max_turn=True,
                time_step=t,
                steps_remaining=max_steps - t,
            )
            act, _, _ = alpha_beta_search(world, g_state, depth=min(depth, 3), weights=weights)
            if act is None:
                act = WAIT_ACTION
            need_replan = True
        else:
            if need_replan or not planned_actions:
                remaining_stops = [
                    s for i, s in enumerate(world.delivery_stops) if not (delivered_mask & (1 << i))
                ]
                nearest_stop = min(
                    remaining_stops,
                    key=lambda s: abs(agent_pos[0] - s[0]) + abs(agent_pos[1] - s[1]),
                )
                prob = DeliverySearchProblem(
                    world,
                    start=agent_pos,
                    stops=(nearest_stop,),
                    start_time=t,
                )
                res = astar_search(prob, heuristic_name="mst_terrain")
                planned_actions = list(res.actions) if res.found else []
                need_replan = False
            act = planned_actions.pop(0) if planned_actions else WAIT_ACTION

        if stochastic:
            step_out = simulate_stochastic_step(world, agent_pos, act, t, rng)
            agent_pos = step_out.actual_pos
            total_cost += step_out.step_cost
            if step_out.slipped:
                slips += 1
                replans += 1
                need_replan = True
            if step_out.wind_drifted:
                wind_drifts += 1
                need_replan = True
        else:
            agent_pos, c = apply_deterministic_action(world, agent_pos, act)
            total_cost += c

        if agent_pos in stop_to_idx:
            delivered_mask |= 1 << stop_to_idx[agent_pos]

        if delivered_mask == goal_mask:
            outcome = "win"
            break
        if agent_pos == rival_pos:
            outcome = "loss"
            break

        # MIN (interceptor) turn (patrols every 2nd time step so 6-stop delivery is winnable)
        if t % 2 == 0:
            r_state = GameState(
                agent_pos=agent_pos,
                rival_pos=rival_pos,
                delivered_mask=delivered_mask,
                is_max_turn=False,
                time_step=t + 1,
                steps_remaining=max_steps - t - 1,
            )
            r_act, _, _ = alpha_beta_search(world, r_state, depth=min(depth, 3), weights=weights)
            if r_act is not None:
                rival_pos = (rival_pos[0] + r_act[0], rival_pos[1] + r_act[1])

        if agent_pos == rival_pos:
            outcome = "loss"
            break

    return {
        "seed": seed,
        "outcome": outcome,
        "deliveries": bin(delivered_mask).count("1"),
        "total_cost": round(total_cost, 2),
        "slips": slips,
        "wind_drifts": wind_drifts,
        "replans": replans,
    }


def run_part_c_experiments(world: GridWorld, n_games: int = 30, save_outputs: bool = True) -> dict[str, Any]:
    """Run all Part C experiments: pruning comparison, weight tuning, slip analysis, and 30 games."""
    # 1. Node count & pruning comparison for depths 2..adversary_search_depth (4)
    rng = np.random.default_rng(486689)
    rival_start = _spawn_rival_near_stops(world, rng)
    sample_state = GameState(
        agent_pos=world.start,
        rival_pos=rival_start,
        delivered_mask=0,
        is_max_turn=True,
        time_step=0,
        steps_remaining=60,
    )
    depth_comparison = []
    for d in range(2, world.adversary_depth + 1):
        act_m, val_m, nodes_m = minimax_search(world, sample_state, depth=d)
        act_ab, val_ab, nodes_ab = alpha_beta_search(world, sample_state, depth=d)
        assert abs(val_m - val_ab) < 1e-6, f"Minimax/Alpha-Beta value mismatch at depth {d}!"
        saved_pct = (nodes_m - nodes_ab) / nodes_m * 100.0 if nodes_m > 0 else 0.0
        depth_comparison.append(
            {
                "depth": d,
                "minimax_nodes": nodes_m,
                "alpha_beta_nodes": nodes_ab,
                "saved_pct": round(saved_pct, 2),
            }
        )

    # 2. Small grid search over evaluation weights (8 games per candidate)
    candidates = [
        EvalWeights(w_progress=250.0, w_stop_dist=60.0, w_rival_dist=45.0, w_mobility=20.0, w_terrain=15.0),
        EvalWeights(w_progress=350.0, w_stop_dist=90.0, w_rival_dist=30.0, w_mobility=15.0, w_terrain=10.0),
        EvalWeights(w_progress=200.0, w_stop_dist=45.0, w_rival_dist=80.0, w_mobility=30.0, w_terrain=15.0),
    ]
    tuning_results = []
    best_weights = candidates[0]
    best_score = -1e9
    for idx, w in enumerate(candidates):
        games = [play_single_game(world, seed=486680 + g, weights=w, stochastic=True) for g in range(8)]
        wins = sum(1 for g in games if g["outcome"] == "win")
        avg_deliv = sum(g["deliveries"] for g in games) / len(games)
        score = wins * 10.0 + avg_deliv
        tuning_results.append(
            {"candidate_id": idx, "weights": asdict(w), "wins_of_8": wins, "avg_deliveries": round(avg_deliv, 2)}
        )
        if score > best_score:
            best_score = score
            best_weights = w

    # 3. 30 stochastic games vs 30 deterministic games (slip & replanning analysis)
    stoch_games = [
        play_single_game(world, seed=486689 + i, weights=best_weights, stochastic=True)
        for i in range(n_games)
    ]
    det_games = [
        play_single_game(world, seed=486689 + i, weights=best_weights, stochastic=False)
        for i in range(n_games)
    ]

    wins = sum(1 for g in stoch_games if g["outcome"] == "win")
    draws = sum(1 for g in stoch_games if g["outcome"] == "draw")
    losses = sum(1 for g in stoch_games if g["outcome"] == "loss")

    avg_stoch_cost = sum(g["total_cost"] for g in stoch_games) / n_games
    avg_det_cost = sum(g["total_cost"] for g in det_games) / n_games
    avg_replans = sum(g["replans"] for g in stoch_games) / n_games
    total_slips = sum(g["slips"] for g in stoch_games)

    summary: dict[str, Any] = {
        "stamp": stamp(),
        "instance_id": world.instance["instance_id"],
        "adversary": world.adversary_type,
        "adversary_depth": world.adversary_depth,
        "depth_pruning_comparison": depth_comparison,
        "weight_tuning": tuning_results,
        "best_weights": asdict(best_weights),
        "games_summary": {
            "n_games": n_games,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "win_rate": round(wins / n_games, 4),
            "win_ci_95": wilson_ci_95(wins, n_games),
            "draw_rate": round(draws / n_games, 4),
            "draw_ci_95": wilson_ci_95(draws, n_games),
            "loss_rate": round(losses / n_games, 4),
            "loss_ci_95": wilson_ci_95(losses, n_games),
            "avg_deliveries_stochastic": round(sum(g["deliveries"] for g in stoch_games) / n_games, 2),
            "avg_cost_stochastic": round(avg_stoch_cost, 2),
            "avg_cost_deterministic": round(avg_det_cost, 2),
            "extra_cost_due_to_slip": round(avg_stoch_cost - avg_det_cost, 2),
            "avg_replans_per_game": round(avg_replans, 2),
            "total_slips": total_slips,
        },
    }

    if save_outputs:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with (RESULTS_DIR / "part_c_results.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # Plot pruning savings across depths 2..4
        fig, ax = plt.subplots(figsize=(7, 4.2))
        depths = [r["depth"] for r in depth_comparison]
        m_nodes = [r["minimax_nodes"] for r in depth_comparison]
        ab_nodes = [r["alpha_beta_nodes"] for r in depth_comparison]
        x = np.arange(len(depths))
        w = 0.35
        ax.bar(x - w / 2, m_nodes, width=w, label="Minimax", color="#d95f02")
        ax.bar(x + w / 2, ab_nodes, width=w, label="Alpha-Beta (Ordered)", color="#1b9e77")
        ax.set_xticks(x)
        ax.set_xticklabels([f"Depth {d}" for d in depths])
        ax.set_ylabel("Nodes Evaluated")
        ax.set_yscale("log")
        ax.legend()
        ax.set_title(f"Part C Minimax vs Alpha-Beta Node Counts\n{stamp()}", fontsize=9)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "part_c_pruning.png", dpi=150)
        plt.close(fig)

    return summary
