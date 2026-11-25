"""Phase 1 verification script: cost map, temporary road blocks, and stamped grid plot."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    REPORTS_DIR,
    TEMP_BLOCK_DURATION,
    TEMP_BLOCK_MAX_ACTIVE,
    TEMP_BLOCK_PROB_PER_STEP,
    load_instance,
    stamp,
)
from environment.cost_map import build_cost_map_numpy, build_cost_map_python
from environment.temporary_blocks import TemporaryBlockManager


def verify_phase1() -> Path:
    instance, grid = load_instance()
    start = tuple(instance["start"])
    stops = [tuple(s) for s in instance["delivery_stops"]]

    # 1. Verify cost map consistency
    np_map = build_cost_map_numpy(grid, instance["terrain_cost"])
    py_map = build_cost_map_python(grid, instance["terrain_cost"])
    assert np.array_equal(np_map, np.array(py_map)), "NumPy and Python cost maps differ!"

    # 2. Verify temporary road-block lifecycle (spawn + expiry)
    mgr = TemporaryBlockManager(
        grid=grid,
        excluded_cells={start, *stops},
        duration=TEMP_BLOCK_DURATION,
        max_active=TEMP_BLOCK_MAX_ACTIVE,
        prob_per_step=1.0,  # force deterministic spawn for verification
        seed=486689,
    )
    _, closed_t0 = mgr.step(current_time=0, agent_pos=start)
    assert len(closed_t0) == 1, "Expected 1 temporary closure at t=0"
    blocked_cell = closed_t0[0]
    assert mgr.is_blocked(blocked_cell, at_time=0)
    assert not mgr.is_blocked(blocked_cell, at_time=TEMP_BLOCK_DURATION)
    opened, _ = mgr.step(current_time=TEMP_BLOCK_DURATION, agent_pos=start)
    assert blocked_cell in opened, "Expected temporary closure to expire at t=duration"

    # 3. Plot stamped grid visualization
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / f"phase1_grid_{instance['instance_id']}.png"

    # Map values: -1 -> 0 (black), 0 -> 1 (road), 1 -> 2 (grass), 2 -> 3 (mud), 3 -> 4 (ford)
    color_idx = grid + 1
    cmap = plt.matplotlib.colors.ListedColormap(
        ["#222222", "#d9d9d9", "#a1d99b", "#a6761d", "#6baed6"]
    )

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(color_idx, cmap=cmap, vmin=0, vmax=4)

    # Mark start and delivery stops
    ax.scatter(start[1], start[0], c="lime", edgecolors="black", s=180, marker="s", zorder=5, label="Depot (Start)")
    for idx, (sr, sc) in enumerate(stops, start=1):
        ax.scatter(sc, sr, c="red", edgecolors="black", s=160, marker="o", zorder=5)
        ax.text(sc, sr, str(idx), color="white", fontsize=8, fontweight="bold", ha="center", va="center", zorder=6)

    legend_patches = [
        mpatches.Patch(color="#222222", label="Blocked (-1)"),
        mpatches.Patch(color="#d9d9d9", label=f"Road ({instance['terrain_cost']['road']})"),
        mpatches.Patch(color="#a1d99b", label=f"Grass ({instance['terrain_cost']['grass']})"),
        mpatches.Patch(color="#a6761d", label=f"Mud ({instance['terrain_cost']['mud']})"),
        mpatches.Patch(color="#6baed6", label=f"Ford ({instance['terrain_cost']['ford']})"),
    ]
    ax.legend(handles=legend_patches, loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_title(
        f"Instance {instance['instance_id']} ({instance['grid_size']}x{instance['grid_size']}) — "
        f"Twists: {', '.join(instance['twists'])} + random_temporary_road_blocks\n"
        f"{stamp()}",
        fontsize=9,
    )
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

    print(stamp())
    print(f"Cost map verified: shape={np_map.shape}, min={np.min(np_map):.1f}, max_finite={np.max(np_map[np.isfinite(np_map)]):.1f}")
    print(f"Temporary road-block lifecycle verified: {blocked_cell} closed at t=0, expired at t={TEMP_BLOCK_DURATION}")
    print(f"Saved grid plot: {out_path}")
    return out_path


if __name__ == "__main__":
    verify_phase1()
