"""Part E: Grid, route, twist, and rival matplotlib visualizer with mandatory group stamp."""

from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from config.settings import stamp
from part_e.integration import AgentController


def render_world_figure(ctrl: AgentController) -> plt.Figure:
    """Render the current GridWorld, twists, planned/traveled route, stops, agent, and rival."""
    world = ctrl.world
    size = world.size
    color_idx = world.grid + 1

    # Modern, clean terrain palette:
    # 0: Permanent block (#1e293b dark slate)
    # 1: Road (#f1f5f9 crisp light slate)
    # 2: Grass (#bbf7d0 soft mint)
    # 3: Mud (#d6b88d warm tan)
    # 4: Ford (#93c5fd soft sky blue)
    cmap = mcolors.ListedColormap(["#1e293b", "#f1f5f9", "#bbf7d0", "#d6b88d", "#93c5fd"])

    fig, ax = plt.subplots(figsize=(8.0, 8.2), dpi=130)
    fig.patch.set_facecolor("#ffffff")
    ax.imshow(color_idx, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")

    # Crisp cell gridlines
    ax.set_xticks(np.arange(-0.5, size, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, size, 1), minor=True)
    ax.grid(which="minor", color="#ffffff", linestyle="-", linewidth=0.7, alpha=0.85)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Major ticks every 5 cells
    major_ticks = np.arange(0, size, 5)
    ax.set_xticks(major_ticks)
    ax.set_yticks(major_ticks)
    ax.tick_params(axis="both", labelsize=8.5, colors="#475569")

    # One-way street arrows
    for (r, c), (dr, dc) in world.one_way_streets.items():
        ax.annotate(
            "",
            xy=(c + 0.34 * dc, r + 0.34 * dr),
            xytext=(c - 0.22 * dc, r - 0.22 * dr),
            arrowprops=dict(arrowstyle="-|>", color="#64748b", lw=1.1, mutation_scale=8),
            zorder=3,
        )

    # Temporary road blocks
    for (br, bc), exp in world.temp_blocks.active_blocks.items():
        if ctrl.time_step < exp:
            ax.scatter(bc, br, c="#f97316", marker="X", s=170, edgecolors="#1e293b", linewidths=1.0, zorder=5)

    # Planned route (dashed blue)
    if len(ctrl.planned_path) > 1:
        pr = [p[0] for p in ctrl.planned_path]
        pc = [p[1] for p in ctrl.planned_path]
        ax.plot(pc, pr, "--", color="#2563eb", lw=2.2, alpha=0.85, zorder=4)

    # Traveled path (solid green, or red if intercepted)
    if len(ctrl.traveled_path) > 1:
        tr = [p[0] for p in ctrl.traveled_path]
        tc = [p[1] for p in ctrl.traveled_path]
        is_intercepted = ctrl.agent_pos == ctrl.rival_pos
        path_color = "#dc2626" if is_intercepted else "#15803d"
        ax.plot(tc, tr, "-", color=path_color, lw=2.6, alpha=0.9, zorder=4)

    # Depot (start)
    ax.scatter(
        world.start[1], world.start[0],
        c="#eab308", edgecolors="#1e293b", linewidths=1.2, s=180, marker="s", zorder=6,
    )

    # Delivery stops (always labeled with fixed original stop numbers)
    stops_ordered = getattr(ctrl, "_original_stops", world.delivery_stops)
    for idx, stop in enumerate(stops_ordered, start=1):
        done = stop in ctrl.delivered
        is_priority = getattr(ctrl, "priority_stop", None) == stop and not done
        color = "#15803d" if done else ("#f59e0b" if is_priority else "#dc2626")
        ax.scatter(
            stop[1], stop[0],
            c=color, edgecolors="#ffffff", linewidths=1.3, s=210, marker="o", zorder=6,
        )
        ax.text(
            stop[1], stop[0], str(idx),
            color="white", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=7,
        )

    # Agent & Rival
    is_intercepted = ctrl.agent_pos == ctrl.rival_pos
    agent_color = "#ef4444" if is_intercepted else "#22c55e"
    ax.scatter(
        ctrl.agent_pos[1], ctrl.agent_pos[0],
        c=agent_color, edgecolors="#0f172a", linewidths=1.2, s=280, marker="*", zorder=8,
    )
    ax.scatter(
        ctrl.rival_pos[1], ctrl.rival_pos[0],
        c="#7c3aed", edgecolors="#0f172a", linewidths=1.2, s=200, marker="^", zorder=8,
    )

    # Clean bottom legend (never covers grid cells)
    legend_handles = [
        mpatches.Patch(color="#f1f5f9", label="Road (1)"),
        mpatches.Patch(color="#bbf7d0", label="Grass (2)"),
        mpatches.Patch(color="#d6b88d", label="Mud (4)"),
        mpatches.Patch(color="#93c5fd", label="Ford (6)"),
        mpatches.Patch(color="#1e293b", label="Blocked"),
        mpatches.Patch(color="#f97316", label="Temp Block"),
        mpatches.Patch(color="#dc2626", label="Pending Stop"),
        mpatches.Patch(color="#15803d", label="Delivered"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.07),
        ncol=4,
        fontsize=8,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
    )

    ax.set_title(
        f"Instance {world.instance['instance_id']}  |  t = {ctrl.time_step}  |  "
        f"Cost = {ctrl.total_cost:.1f}  |  Delivered = {len(ctrl.delivered)}/{len(world.delivery_stops)}\n"
        f"{stamp()}",
        fontsize=9.5,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )
    ax.set_xlabel("Column", fontsize=9, color="#334155")
    ax.set_ylabel("Row", fontsize=9, color="#334155")

    for spine in ax.spines.values():
        spine.set_edgecolor("#94a3b8")
        spine.set_linewidth(1.0)

    plt.tight_layout()
    return fig
