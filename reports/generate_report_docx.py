"""Generate a complete Word (.docx) OEL report draft from measured JSON results and PNG figures."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from docx import Document
from docx.shared import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import REPORTS_DIR, RESULTS_DIR, stamp


def _load_json(name: str) -> dict:
    with (RESULTS_DIR / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def _add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            table.rows[i].cells[j].text = str(val)
    doc.add_paragraph()


def _add_figure(doc: Document, filename: str, caption: str, width_in: float = 5.8) -> None:
    img_path = REPORTS_DIR / filename
    if img_path.exists():
        doc.add_picture(str(img_path), width=Inches(width_in))
        p = doc.add_paragraph(caption)
        p.runs[0].italic = True


def build_report_docx() -> Path:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(10)

    part_a_bench = _load_json("part_a_benchmark.json")
    part_a_peas = _load_json("part_a_peas.json")
    part_b = _load_json("part_b_comparisons.json")
    part_c = _load_json("part_c_results.json")
    part_d = _load_json("part_d_results.json")
    part_e_routes = _load_json("route_30_scenarios.json")
    part_e_abl = _load_json("ablation_results.json")

    # Title & Authors
    doc.add_heading("Autonomous Delivery Agent under Uncertainty and Competition", level=0)
    doc.add_paragraph(f"CS-370 Artificial Intelligence — Open Ended Lab (OEL)\nGroup: {stamp()}")
    doc.add_paragraph(
        "Instance ID: 0c94ebfd | Grid: 26x26 | Terrain Costs: road=2, grass=4, mud=6, ford=9 | "
        "Obstacle Density: 0.186 | Slip Probability: 0.29 | Rival: Interceptor (Depth 4) | "
        "Twists: wind_drift, one_way_streets, random_temporary_road_blocks"
    )

    # Abstract
    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(
        "This report presents an integrated autonomous delivery agent operating in a 26x26 stochastic "
        "grid city (instance 0c94ebfd) under three environmental twists: wind_drift, one_way_streets, "
        "and our proposed third twist, random_temporary_road_blocks. We formalize the world using "
        "PEAS and vectorized NumPy cost maps (achieving an 8.21x-9.96x speed-up over pure Python), "
        "implement six classical search algorithms from scratch (BFS, UCS, DLS, IDS, Greedy, A*) "
        "with a provably admissible and consistent MST-based heuristic (reducing 30-scenario node "
        "expansions by 33.47%), model local adversarial interaction against an interceptor rival "
        "using Minimax and ordered Alpha-Beta pruning (77.96% node savings at depth 4), and "
        "integrate a validated LangChain Gemini 3.5 Flash dispatcher (0 runtime crashes across 20 "
        "progressive requests). Finally, we evaluate 30-scenario performance with 95% confidence "
        "intervals, ablation studies, failure modes, and ethical safeguards."
    )

    # 1. Problem & Twists
    doc.add_heading("I. Problem Formalisation and Unique Twists", level=1)
    doc.add_paragraph(
        "The unique instance (0c94ebfd) was generated via oel_instance.py using CMS IDs 486689, "
        "486683, and 486680. It comprises a 26x26 grid with 120 permanent obstacles, depot at "
        "(11, 19), and 6 delivery stops: (2, 7), (18, 24), (3, 8), (11, 20), (15, 23), and (2, 18)."
    )
    doc.add_paragraph(
        "Assigned Twists: (1) wind_drift (prevailing East wind with 0.15 drift probability), and "
        "(2) one_way_streets (43 directed road cells verified to preserve mutual reachability). "
        "Proposed Third Twist: random_temporary_road_blocks (up to 3 road cells temporarily close "
        "for 5 time steps with 0.25 spawn probability per step, excluding depot, stops, and the "
        "agent's current cell; waiting in place is legal at cost 1.0)."
    )
    _add_figure(
        doc,
        "phase1_grid_0c94ebfd.png",
        f"Fig. 1. Generated 26x26 grid city (0c94ebfd) with depot and 6 delivery stops. {stamp()}",
    )

    # 2. Part A
    doc.add_heading("II. Part A — World Model and Agent Formalisation", level=1)
    doc.add_paragraph(
        f"Vectorized NumPy cost-map construction averaged {part_a_bench['numpy_avg_ms']} ms vs "
        f"{part_a_bench['python_avg_ms']} ms for nested Python loops on the 26x26 grid "
        f"({part_a_bench['speedup']}x speed-up in run_all.py)."
    )
    _add_figure(
        doc,
        "part_a_benchmark.png",
        f"Fig. 2. NumPy vs pure-Python cost-map benchmark. {stamp()}",
    )

    peas = part_a_peas["peas"]
    _add_table(
        doc,
        ["PEAS Element", "Description for Instance 0c94ebfd"],
        [
            ["Performance Measure", peas["Performance_measure"]],
            ["Environment", peas["Environment"]],
            ["Actuators", peas["Actuators"]],
            ["Sensors", peas["Sensors"]],
        ],
    )

    env_cls = part_a_peas["environment_classification"]
    _add_table(
        doc,
        ["Dimension", "Classification", "Justification (with Twists)"],
        [[k, v["classification"], v["justification"]] for k, v in env_cls.items()],
    )
    doc.add_paragraph(
        f"Agent Type: {part_a_peas['agent_type']['recommended']}. "
        f"{part_a_peas['agent_type']['justification']} "
        f"Why Simple Reflex Fails: {part_a_peas['agent_type']['why_simple_reflex_fails']}"
    )

    # 3. Part B
    doc.add_heading("III. Part B — Route Planning (From-Scratch Search)", level=1)
    doc.add_paragraph(
        "The full delivery task is formulated as a single search problem with state "
        "(pos, delivered_bitmask, effective_time), where effective_time collapses to 0 once all "
        "currently active temporary blocks expire. All six planners (BFS, UCS, DLS, IDS, Greedy, A*) "
        "were implemented from scratch using collections.deque, heapq, and recursion with on-path cycle checks."
    )
    doc.add_paragraph(
        "Custom Heuristic (mst_terrain): h(s) = min_{u in U(s)} c_min * d1(pos, u) + MST(U(s), c_min * d1), "
        "where c_min = 2.0. Admissibility: any valid tour visits a nearest stop (>= c_min * d1(pos, u*)) "
        "and spans U(s) (>= MST(U(s))); neither one_way_streets nor temporary blocks create shortcuts. "
        "Consistency: separating nearest-stop distance from MST(U(s)) avoids internal-node degree inflation; "
        "empirical checks across all expanded transitions confirmed 0 consistency violations."
    )

    full_b = part_b["full_6_stops"]
    b_rows = [
        ["UCS", "none", f"{full_b['ucs']['cost']:.1f}", str(full_b["ucs"]["nodes_expanded"]), str(full_b["ucs"]["runtime_ms"]), str(full_b["ucs"]["peak_memory_kb"])],
        ["Greedy", "mst_terrain", f"{full_b['greedy_mst']['cost']:.1f}", str(full_b["greedy_mst"]["nodes_expanded"]), str(full_b["greedy_mst"]["runtime_ms"]), str(full_b["greedy_mst"]["peak_memory_kb"])],
    ]
    for r in full_b["astar_heuristics"]:
        b_rows.append(["A*", r["heuristic_name"], f"{r['cost']:.1f}", str(r["nodes_expanded"]), str(r["runtime_ms"]), str(r["peak_memory_kb"])])
    _add_table(doc, ["Algorithm", "Heuristic", "Cost", "Nodes Expanded", "Runtime (ms)", "Peak Mem (KB)"], b_rows)
    doc.add_paragraph(
        f"Inadmissible Variant Gap: weighted_mst (w=5.0) returned cost {full_b['astar_heuristics'][-1]['cost']:.1f} "
        f"vs optimal 162.0 (gap = +{full_b['inadmissible_gap_pct']}%). "
        f"Memory-Limit Comparison (40.0 KB on 4 stops): IDS stayed at {part_b['ids_vs_astar_memory']['ids']['peak_memory_kb']} KB "
        f"(node limit 30,000), while A* reached {part_b['ids_vs_astar_memory']['astar']['peak_memory_kb']} KB and terminated early at 300 nodes."
    )
    _add_figure(
        doc,
        "part_b_heuristics.png",
        f"Fig. 3. Part B 6-stop A* heuristic comparison. {stamp()}",
    )

    # 4. Part C
    doc.add_heading("IV. Part C — Rival Agent (Interceptor, Depth 4)", level=1)
    doc.add_paragraph(
        "We model the interceptor interaction on a reduced local game state (agent_pos, rival_pos, "
        "delivered_mask, is_max_turn, time_step, steps_remaining). Alpha-Beta uses custom move ordering "
        "(MAX: nearest-stop distance, rival separation, terrain cost; MIN: distance to agent and midpoint)."
    )
    _add_table(
        doc,
        ["Depth", "Minimax Nodes", "Alpha-Beta Nodes", "Pruning Saved (%)"],
        [[str(r["depth"]), str(r["minimax_nodes"]), str(r["alpha_beta_nodes"]), f"{r['saved_pct']}%"] for r in part_c["depth_pruning_comparison"]],
    )
    _add_figure(
        doc,
        "part_c_pruning.png",
        f"Fig. 4. Minimax vs Alpha-Beta node counts across depths 2-4. {stamp()}",
    )
    gs = part_c["games_summary"]
    doc.add_paragraph(
        f"Evaluation Function & 30-Game Results: Five weighted features (progress, stop distance, "
        f"rival separation, mobility, terrain/block exposure) were tuned via grid search. Across 30 "
        f"stochastic games (slip=0.29, wind_drift, temporary blocks): Wins={gs['wins']}/30 ({gs['win_rate']*100:.1f}%, "
        f"95% CI {gs['win_ci_95']}), Draws={gs['draws']}/30 ({gs['draw_rate']*100:.1f}%, 95% CI {gs['draw_ci_95']}), "
        f"Losses={gs['losses']}/30 ({gs['loss_rate']*100:.1f}%, 95% CI {gs['loss_ci_95']}), "
        f"Avg Replans/Game={gs['avg_replans_per_game']} ({gs['total_slips']} total slips)."
    )

    # 5. Part D
    doc.add_heading("V. Part D — LLM Dispatcher", level=1)
    doc.add_paragraph(
        f"Built using {part_d['backend']} with three LangChain tools: plan_route, simulate, and "
        f"inspect_road_blocks (tied to temporary road blocks, one-way streets, and wind drift). "
        f"Across 20 progressive requests: Validation OFF had {part_d['validation_disabled']['runtime_crashes']} "
        f"runtime crashes (invalid stop 9 and fast_astar) and silently ignored invalid terrain 'lava'; "
        f"Validation ON caught {part_d['validation_enabled']['caught_invalid_before_exec']}/3 invalid requests "
        f"before execution with 0 crashes. On 12 valid routing cases, LLM matched direct planner "
        f"success rate ({part_d['direct_vs_llm_routing']['llm_success_rate']*100:.1f}%) at 1.0 avg tool calls."
    )

    # 6. Part E
    doc.add_heading("VI. Part E — 30-Scenario Evaluation, Ablation, Failure Analysis & Ethics", level=1)
    e_rows = []
    for cfg, vals in part_e_routes["configurations"].items():
        e_rows.append([
            cfg,
            f"{vals['cost']['mean']} ± {vals['cost']['margin']}",
            f"{vals['nodes_expanded']['mean']} ± {vals['nodes_expanded']['margin']}",
            f"{vals['peak_memory_kb']['mean']} ± {vals['peak_memory_kb']['margin']}",
            f"{vals['runtime_ms']['mean']} ± {vals['runtime_ms']['margin']}",
        ])
    _add_table(doc, ["Configuration", "Cost (95% CI)", "Nodes (95% CI)", "Memory KB (95% CI)", "Runtime ms (95% CI)"], e_rows)
    _add_figure(doc, "part_e_30_scenarios.png", f"Fig. 5. 30-scenario route planning (95% CI). {stamp()}")
    _add_figure(doc, "part_e_ablation.png", f"Fig. 6. MST heuristic ablation (33.47% node reduction). {stamp()}")
    _add_figure(doc, "part_e_ui_snapshot.png", f"Fig. 7. Integrated Streamlit UI grid visualization. {stamp()}")

    doc.add_heading("Failure Analysis", level=2)
    doc.add_paragraph(
        "Four failure modes were observed: (1) avoiding all mud cells disconnected stops under one-way "
        "constraints in Part D requests 6, 11, 20; (2) high slip (0.29) + wind drift caused 15.6 replans/game "
        "and 21/30 interceptions; (3) unvalidated LLM arguments caused runtime crashes on stop 9 / fast_astar; "
        "(4) A* exceeded a 40 KB memory limit at 300 nodes while IDS remained at 15.94 KB."
    )

    doc.add_heading("Ethics and Reflection", level=2)
    doc.add_paragraph(
        "Incorrect decisions by the delivery agent, interceptor model, or LLM dispatcher affect customers "
        "(delayed critical parcels), pedestrians and motorists (one-way violations or entering closed roads), "
        "and fleet operators (excess wear and liability). Our design enforces four safeguards: "
        "(1) pre-execution argument validation (validator.py), (2) hard transition-model enforcement of "
        "one-way streets and temporary road closures (transitions.py), (3) immediate reactive replanning "
        "upon slips, wind drift, or new closures, and (4) human-in-the-loop transparency via the Streamlit "
        "UI and Sense-Reason-Act traces."
    )

    out_path = REPORTS_DIR / "CS370_OEL_Report_Draft.docx"
    doc.save(out_path)
    print(f"Saved Word report draft: {out_path}")
    return out_path


if __name__ == "__main__":
    build_report_docx()
