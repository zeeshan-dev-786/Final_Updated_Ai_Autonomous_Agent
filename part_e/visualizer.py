"""Part E: Grid, route, twist, and rival matplotlib visualizer with mandatory group stamp."""

from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from config.settings import stamp
from part_e.integration import AgentController


def render_world_figure(ctrl: AgentController) -> plt.Figure:
    """Render the current GridWorld, twists, planned/traveled route, stops, agent, and rival."""
    world = ctrl.world
    color_idx = world.grid + 1
    cmap = mcolors.ListedColormap(["#222222", "#d9d9d9", "#a1d99b", "#a6761d", "#6baed6"])

    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.imshow(color_idx, cmap=cmap, vmin=0, vmax=4)

    # One-way street arrows
    for (r, c), (dr, dc) in world.one_way_streets.items():
        ax.annotate(
            "",
            xy=(c + 0.35 * dc, r + 0.35 * dr),
            xytext=(c - 0.2 * dc, r - 0.2 * dr),
            arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0),
        )

    # Temporary road blocks
    for (br, bc), exp in world.temp_blocks.active_blocks.items():
        if ctrl.time_step < exp:
            ax.scatter(bc, br, c="#ff7f00", marker="X", s=160, edgecolors="black", zorder=5)

    # Planned route
    if len(ctrl.planned_path) > 1:
        pr = [p[0] for p in ctrl.planned_path]
        pc = [p[1] for p in ctrl.planned_path]
        ax.plot(pc, pr, "--", color="#1f78b4", lw=2.0, label="Planned Route", zorder=4)

    # Traveled path
    if len(ctrl.traveled_path) > 1:
        tr = [p[0] for p in ctrl.traveled_path]
        tc = [p[1] for p in ctrl.traveled_path]
        ax.plot(tc, tr, "-", color="#33a02c", lw=2.0, alpha=0.8, label="Traveled Path", zorder=4)

    # Depot
    ax.scatter(world.start[1], world.start[0], c="gold", edgecolors="black", s=170, marker="s", zorder=6, label="Depot")

    # Delivery stops (pending vs completed)
    for idx, stop in enumerate(world.delivery_stops, start=1):
        done = stop in ctrl.delivered
        color = "#2ca02c" if done else "#e31a1c"
        ax.scatter(stop[1], stop[0], c=color, edgecolors="black", s=150, marker="o", zorder=6)
        ax.text(stop[1], stop[0], str(idx), color="white", fontsize=8, fontweight="bold", ha="center", va="center", zorder=7)

    # Agent & Rival
    ax.scatter(ctrl.agent_pos[1], ctrl.agent_pos[0], c="#00e676", edgecolors="black", s=220, marker="*", zorder=8, label="Agent")
    ax.scatter(ctrl.rival_pos[1], ctrl.rival_pos[0], c="#6a3d9a", edgecolors="black", s=180, marker="^", zorder=8, label="Rival (Interceptor)")

    legend_handles = [
        mpatches.Patch(color="#222222", label="Permanent Block"),
        mpatches.Patch(color="#ff7f00", label="Temp Road Block"),
        mpatches.Patch(color="#e31a1c", label="Pending Stop"),
        mpatches.Patch(color="#2ca02c", label="Delivered Stop"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=7.5, framealpha=0.9)
    ax.set_title(
        f"Instance {world.instance['instance_id']} | t={ctrl.time_step} | "
        f"Cost={ctrl.total_cost:.1f} | Delivered={len(ctrl.delivered)}/{len(world.delivery_stops)}\n"
        f"{stamp()}",
        fontsize=8.5,
    )
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    plt.tight_layout()
    return fig
