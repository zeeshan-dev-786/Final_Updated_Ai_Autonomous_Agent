"""Part E: Streamlit interactive UI for the Autonomous Delivery Agent."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import stamp
from part_e.integration import AgentController
from part_e.visualizer import render_world_figure

st.set_page_config(page_title="CS-370 OEL Delivery Agent", layout="wide")

st.title("CS-370 AI — Autonomous Delivery Agent under Uncertainty & Competition")
st.caption(f"**Group:** {stamp()}")

if "ctrl" not in st.session_state:
    st.session_state.ctrl = AgentController()

ctrl: AgentController = st.session_state.ctrl

with st.sidebar:
    st.header("Planner & Twist Controls")
    ctrl.algorithm = st.selectbox("Search Algorithm", ["A*", "UCS", "BFS", "Greedy", "IDS", "DLS"])
    ctrl.heuristic = st.selectbox(
        "Heuristic (A* / Greedy)",
        ["mst_terrain", "manhattan_min", "farthest_stop", "weighted_mst"],
    )

    slip_p = st.slider("Slip Probability", 0.0, 0.5, float(ctrl.world.slip_probability), 0.01)
    wind_p = st.slider("Wind Drift Probability", 0.0, 0.5, float(ctrl.world.wind_drift_prob), 0.01)
    block_p = st.slider("Temp Road-Block Spawn Prob", 0.0, 1.0, float(ctrl.world.temp_blocks.prob_per_step), 0.05)
    rival_d = st.slider("Rival Search Depth", 2, 6, int(ctrl.world.adversary_depth), 1)
    ctrl.update_parameters(slip_p, wind_p, block_p, rival_d)

    stochastic_mode = st.checkbox("Stochastic Execution (Slip + Wind)", value=True)

    c1, c2 = st.columns(2)
    if c1.button("Plan Route", use_container_width=True):
        ctrl.plan_route()
    if c2.button("Step (1)", use_container_width=True):
        ctrl.step(stochastic=stochastic_mode)

    c3, c4 = st.columns(2)
    if c3.button("Run 10 Steps", use_container_width=True):
        for _ in range(10):
            out = ctrl.step(stochastic=stochastic_mode)
            if out["status"] != "running":
                break
    if c4.button("Reset", use_container_width=True):
        ctrl.reset()

col_map, col_info = st.columns([1.2, 1.0])

with col_map:
    fig = render_world_figure(ctrl)
    st.pyplot(fig)
    plt.close(fig)

with col_info:
    st.subheader("Live Metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Time Step", ctrl.time_step)
    m2.metric("Total Cost", f"{ctrl.total_cost:.1f}")
    m3.metric("Delivered", f"{len(ctrl.delivered)}/{len(ctrl.world.delivery_stops)}")
    m4.metric("Slips / Replans", f"{ctrl.slips} / {ctrl.replans}")

    if ctrl.last_search is not None:
        st.info(
            f"Last Plan: **{ctrl.last_search.algorithm}** (`{ctrl.last_search.heuristic_name}`) | "
            f"Found={ctrl.last_search.found} | Cost={ctrl.last_search.cost:.1f} | "
            f"Nodes={ctrl.last_search.nodes_expanded} | Time={ctrl.last_search.runtime_ms} ms"
        )

    st.subheader("Active Temporary Road Blocks")
    if ctrl.world.temp_blocks.active_blocks:
        st.json(
            {
                str(cell): f"expires at t={exp}"
                for cell, exp in ctrl.world.temp_blocks.active_blocks.items()
            }
        )
    else:
        st.write("No active temporary road blocks.")

    st.subheader("Part D — LLM Dispatcher")
    nl_query = st.text_input(
        "Natural-Language Request",
        value="Plan a route to deliver stop 3 first.",
    )
    if st.button("Dispatch Request"):
        out = ctrl.dispatch_nl(nl_query)
        st.write(f"**Backend:** `{out['backend']}` | **Success:** `{out['success']}`")
        st.json(out["trace"])

    st.subheader("Event Log")
    for line in reversed(ctrl.event_log[-8:]):
        st.text(line)
