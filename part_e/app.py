"""Streamlit UI for the Autonomous Delivery Agent (Part E Integration).

Features:
  - Algorithm dropdown (A*, UCS, BFS, Greedy, IDS, DLS)
  - Heuristic selector (enabled only for A* and Greedy; defaults to mst_terrain)
  - Live Viva parameter controls (defaults match instance 0c94ebfd & settings.py)
  - Optional natural-language prompt wired to Part D LLMDispatcher + Validator
  - Controls: Start Journey (step-by-step), Full Journey, Reset
  - Crisp GridWorld visualization, Delivery Order, and chronological Activity Log
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

# ---------------------------------------------------------------------------
# Project setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    TEMP_BLOCK_DURATION,
    TEMP_BLOCK_MAX_ACTIVE,
    TEMP_BLOCK_PROB_PER_STEP,
    WIND_DRIFT_PROBABILITY,
    stamp,
)
from part_e.integration import AgentController
from part_e.visualizer import render_world_figure

# ---------------------------------------------------------------------------
# Default simulation parameters (from instance.json & settings.py)
# ---------------------------------------------------------------------------
DEFAULT_WIND_DRIFT = WIND_DRIFT_PROBABILITY   # 0.15
DEFAULT_SLIP = 0.29
DEFAULT_HEURISTIC = "mst_terrain"
DEFAULT_BLOCK_PROB = TEMP_BLOCK_PROB_PER_STEP  # 0.25
DEFAULT_MAX_BLOCKS = TEMP_BLOCK_MAX_ACTIVE     # 3
DEFAULT_BLOCK_DURATION = TEMP_BLOCK_DURATION   # 5
DEFAULT_ADVERSARY_DEPTH = 4

st.set_page_config(page_title="Autonomous Delivery Agent", layout="wide")


def _apply_params(
    ctrl: AgentController,
    slip: float,
    wind: float,
    block_prob: float,
    max_blocks: int,
    block_dur: int,
    adv_depth: int,
) -> None:
    ctrl.update_parameters(
        slip_probability=slip,
        wind_drift_prob=wind,
        temp_block_prob=block_prob,
        max_temp_blocks=max_blocks,
        temp_block_duration=block_dur,
        adversary_depth=adv_depth,
    )


def _is_finished(ctrl: AgentController) -> bool:
    return (
        len(ctrl.delivered) == len(ctrl.world.delivery_stops)
        or ctrl.agent_pos == ctrl.rival_pos
    )


# ---------------------------------------------------------------------------
# Session state init (runs once)
# ---------------------------------------------------------------------------
if "ctrl" not in st.session_state:
    st.session_state.ctrl = AgentController()
    _apply_params(
        st.session_state.ctrl,
        DEFAULT_SLIP,
        DEFAULT_WIND_DRIFT,
        DEFAULT_BLOCK_PROB,
        DEFAULT_MAX_BLOCKS,
        DEFAULT_BLOCK_DURATION,
        DEFAULT_ADVERSARY_DEPTH,
    )
    st.session_state.show_full = False
    st.session_state.animating = False
    st.session_state.prompt_text = ""

ctrl: AgentController = st.session_state.ctrl


def draw_map() -> plt.Figure:
    return render_world_figure(ctrl)


def render_activity_log() -> None:
    """Dedicated scrollable panel showing all activity log entries in chronological order."""
    st.markdown("---")
    st.subheader("📋 Activity Log (Chronological)")
    with st.container(height=280):
        for entry in ctrl.event_log:
            if "Delivered" in entry:
                st.success(f"📦 {entry}")
            elif "intercepted" in entry.lower() or "rejected" in entry.lower():
                st.error(f"🚨 {entry}")
            elif "Slipped" in entry:
                st.warning(f"⚠️ {entry}")
            elif "Wind drift" in entry:
                st.warning(f"💨 {entry}")
            elif "Temp road block" in entry:
                st.warning(f"🚧 {entry}")
            elif "Prompt priority" in entry or "Part D" in entry:
                st.info(f"🧠 {entry}")
            elif "Planned route" in entry:
                st.caption(f"🧭 {entry}")
            else:
                st.caption(entry)


def render_dispatcher_trace() -> None:
    """Show Part D Sense -> Reason -> Act trace if a prompt was dispatched."""
    if ctrl.last_dispatch is not None:
        out = ctrl.last_dispatch
        with st.expander(
            f"🧠 Part D Dispatcher Trace ({out.get('backend', 'local')}) — "
            f"Success: {out.get('success')}",
            expanded=bool(out.get("rejected_by_validator")),
        ):
            if out.get("rejected_by_validator"):
                st.error(f"Rejected by validator: {out.get('validation_errors')}")
            st.json(out.get("trace", []))


def render_delivery_order() -> None:
    if ctrl.delivered_order:
        st.markdown("---")
        st.subheader("📦 Delivery Order")
        original_stops = list(ctrl._original_stops)
        for i, pos in enumerate(ctrl.delivered_order, 1):
            stop_num = original_stops.index(pos) + 1
            st.write(f"**{i}.** Stop {stop_num} at `{pos}`")


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Planner Controls")

    algo = st.selectbox("Search Algorithm", ["A*", "UCS", "BFS", "Greedy", "IDS", "DLS"])
    ctrl.algorithm = algo

    # Heuristic selector enabled only for informed algorithms (A* and Greedy)
    is_informed = algo in ("A*", "Greedy")
    heur = st.selectbox(
        "Heuristic (A* / Greedy only)",
        ["mst_terrain", "manhattan_min", "farthest_stop", "weighted_mst"],
        index=0,
        disabled=not is_informed,
        help="Uninformed algorithms (BFS, UCS, DLS, IDS) do not use a heuristic.",
    )
    ctrl.heuristic = heur if is_informed else "none"

    # Optional natural-language prompt (wired to Part D LLMDispatcher)
    use_prompt = st.checkbox(
        "Enable natural-language prompt (Part D)",
        help="Tick to instruct the agent via Part D LLMDispatcher (e.g. 'deliver stop 1 first', 'use UCS and avoid mud').",
    )

    prompt_text = ""
    if use_prompt:
        prompt_text = st.text_input(
            "Your instruction",
            placeholder="e.g. deliver stop 1 first and avoid mud",
        )
    st.session_state.prompt_text = prompt_text

    # Live Viva Parameter Controls (collapsible, defaults match instance 0c94ebfd)
    st.markdown("---")
    with st.expander("⚙️ Simulation Parameters (Live Viva)", expanded=False):
        slip_val = st.slider("Slip Probability", 0.0, 0.50, float(DEFAULT_SLIP), 0.01)
        wind_val = st.slider("Wind Drift Prob (East)", 0.0, 0.50, float(DEFAULT_WIND_DRIFT), 0.01)
        block_prob_val = st.slider("Temp Block Spawn Prob", 0.0, 0.50, float(DEFAULT_BLOCK_PROB), 0.01)
        max_blocks_val = st.slider("Max Active Temp Blocks", 0, 6, int(DEFAULT_MAX_BLOCKS), 1)
        block_dur_val = st.slider("Temp Block Duration", 1, 10, int(DEFAULT_BLOCK_DURATION), 1)
        adv_depth_val = st.slider("Rival Search Depth", 2, 6, int(DEFAULT_ADVERSARY_DEPTH), 1)

    _apply_params(
        ctrl,
        slip_val,
        wind_val,
        block_prob_val,
        max_blocks_val,
        block_dur_val,
        adv_depth_val,
    )

    # ----- Legend -----
    st.markdown("---")
    st.subheader("Map Legend")
    st.markdown(
        """
| Symbol | Meaning |
|--------|---------|
| ⭐ Green star | Delivery agent |
| 🔺 Purple triangle | Rival interceptor |
| ⬛ Dark cell | Permanent block |
| ❌ Orange X | Temporary block |
| 🔴 Red circle | Pending delivery stop |
| 🟢 Green circle | Delivered stop |
| 🟦 Blue dashed | Planned route |
| 🟩 Green solid | Traveled path |
| ➡️ Grey arrow | One-way street |
| 🟨 Gold square | Depot (start) |
"""
    )

    # ----- Buttons -----
    st.markdown("---")
    b1, b2, b3 = st.columns(3)

    btn_start = b1.button("▶ Start Journey", use_container_width=True)
    btn_full = b2.button("⏩ Full Journey", use_container_width=True)
    btn_reset = b3.button("🔄 Reset", use_container_width=True)

# ---------------------------------------------------------------------------
# Handle RESET
# ---------------------------------------------------------------------------
if btn_reset:
    ctrl.reset()
    _apply_params(
        ctrl,
        slip_val,
        wind_val,
        block_prob_val,
        max_blocks_val,
        block_dur_val,
        adv_depth_val,
    )
    st.session_state.show_full = False
    st.session_state.animating = False
    st.session_state.prompt_text = ""
    st.rerun()


def _prepare_route_from_controls() -> bool:
    """Plan route via Part D LLMDispatcher (if prompt enabled) or directly via Part B.

    Returns True if ready to run journey, False if prompt was rejected or non-routing.
    """
    prompt = st.session_state.prompt_text.strip()
    if prompt:
        out = ctrl.dispatch_nl(prompt)
        if out.get("rejected_by_validator"):
            return False
        res = out.get("result") or {}
        if "all_actions" not in res:
            # Non-routing tool (e.g. inspect_road_blocks or simulate) — show trace only
            return False
        return bool(res.get("found", False))

    ctrl.plan_route()
    return True


# ---------------------------------------------------------------------------
# Handle START JOURNEY
# ---------------------------------------------------------------------------
if btn_start:
    if _is_finished(ctrl):
        ctrl.reset()
        _apply_params(
            ctrl,
            slip_val,
            wind_val,
            block_prob_val,
            max_blocks_val,
            block_dur_val,
            adv_depth_val,
        )
    if _prepare_route_from_controls():
        st.session_state.animating = True
        st.session_state.show_full = False

# ---------------------------------------------------------------------------
# Handle FULL JOURNEY
# ---------------------------------------------------------------------------
if btn_full:
    if _is_finished(ctrl):
        ctrl.reset()
        _apply_params(
            ctrl,
            slip_val,
            wind_val,
            block_prob_val,
            max_blocks_val,
            block_dur_val,
            adv_depth_val,
        )
    if _prepare_route_from_controls():
        st.session_state.show_full = True
        st.session_state.animating = False

# ---------------------------------------------------------------------------
# MAIN AREA
# ---------------------------------------------------------------------------
st.title("🛵 Autonomous Delivery Agent")
st.caption(f"**Group:** {stamp()}")

col_map, col_info = st.columns([3, 1])

# ---------------------------------------------------------------------------
# FULL JOURNEY MODE
# ---------------------------------------------------------------------------
if st.session_state.show_full:
    max_steps = 500
    for _ in range(max_steps):
        result = ctrl.step(stochastic=True)
        if result["status"] != "running":
            break

    st.session_state.show_full = False

    with col_map:
        fig = draw_map()
        st.pyplot(fig)
        plt.close(fig)

    with col_info:
        st.subheader("📊 Final Results")
        st.metric("Time Steps", ctrl.time_step)
        st.metric("Total Cost", f"{ctrl.total_cost:.1f}")
        st.metric("Delivered", f"{len(ctrl.delivered)}/{len(ctrl.world.delivery_stops)}")
        st.metric("Slips", ctrl.slips)
        st.metric("Wind Drifts", ctrl.wind_drifts)
        st.metric("Replans", ctrl.replans)

        st.markdown("---")
        if len(ctrl.delivered) == len(ctrl.world.delivery_stops):
            st.success("✅ All stops delivered successfully!")
            st.balloons()
        elif ctrl.agent_pos == ctrl.rival_pos:
            st.error("❌ Agent was intercepted by the rival!")
        else:
            st.warning("⚠️ Simulation ended (max steps reached).")

        render_delivery_order()

    render_dispatcher_trace()
    render_activity_log()

# ---------------------------------------------------------------------------
# STEP-BY-STEP ANIMATION MODE
# ---------------------------------------------------------------------------
elif st.session_state.animating:
    if _is_finished(ctrl):
        st.session_state.animating = False

        with col_map:
            fig = draw_map()
            st.pyplot(fig)
            plt.close(fig)

        with col_info:
            st.subheader("📊 Final Results")
            st.metric("Time Steps", ctrl.time_step)
            st.metric("Total Cost", f"{ctrl.total_cost:.1f}")
            st.metric("Delivered", f"{len(ctrl.delivered)}/{len(ctrl.world.delivery_stops)}")
            st.metric("Slips", ctrl.slips)
            st.metric("Wind Drifts", ctrl.wind_drifts)
            st.metric("Replans", ctrl.replans)

            st.markdown("---")
            if len(ctrl.delivered) == len(ctrl.world.delivery_stops):
                st.success("✅ All stops delivered successfully!")
                st.balloons()
            elif ctrl.agent_pos == ctrl.rival_pos:
                st.error("❌ Agent was intercepted by the rival!")

            render_delivery_order()

        render_dispatcher_trace()
        render_activity_log()
    else:
        ctrl.step(stochastic=True)

        with col_map:
            fig = draw_map()
            st.pyplot(fig)
            plt.close(fig)

        with col_info:
            st.subheader("📊 Live Metrics")
            st.metric("Time Step", ctrl.time_step)
            st.metric("Total Cost", f"{ctrl.total_cost:.1f}")
            st.metric("Delivered", f"{len(ctrl.delivered)}/{len(ctrl.world.delivery_stops)}")
            st.metric("Slips", ctrl.slips)
            st.metric("Wind Drifts", ctrl.wind_drifts)
            st.metric("Replans", ctrl.replans)

            if ctrl.priority_stop is not None:
                stop_num = list(ctrl._original_stops).index(ctrl.priority_stop) + 1
                st.info(f"🎯 Priority Stop: **Stop {stop_num}** `{ctrl.priority_stop}`")

            render_delivery_order()

            st.markdown("---")
            st.info("⏳ Animating... press **🔄 Reset** to stop.")

        render_dispatcher_trace()
        render_activity_log()

        time.sleep(0.3)
        st.rerun()

# ---------------------------------------------------------------------------
# IDLE MODE
# ---------------------------------------------------------------------------
else:
    with col_map:
        fig = draw_map()
        st.pyplot(fig)
        plt.close(fig)

    with col_info:
        st.subheader("📊 Metrics")
        st.metric("Time Step", ctrl.time_step)
        st.metric("Total Cost", f"{ctrl.total_cost:.1f}")
        st.metric("Delivered", f"{len(ctrl.delivered)}/{len(ctrl.world.delivery_stops)}")
        st.metric("Slips", ctrl.slips)
        st.metric("Wind Drifts", ctrl.wind_drifts)

        if ctrl.last_search:
            st.markdown("---")
            st.info(
                f"Last plan: **{ctrl.last_search.algorithm}** "
                f"({ctrl.last_search.heuristic_name}) | "
                f"found={ctrl.last_search.found} | "
                f"cost={ctrl.last_search.cost:.1f} | "
                f"nodes={ctrl.last_search.nodes_expanded}"
            )

        render_delivery_order()

    render_dispatcher_trace()
    render_activity_log()
