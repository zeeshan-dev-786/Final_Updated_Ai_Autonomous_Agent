"""Part D: LLM Dispatcher agent (LangChain Gemini when API key is set, else deterministic fallback)."""

from __future__ import annotations

import os
import re
from typing import Any

from dotenv import load_dotenv

from config.settings import PROJECT_ROOT
from environment.world import GridWorld
from part_d.tools import (
    DISPATCHER_TOOLS,
    execute_inspect_road_blocks,
    execute_plan_route,
    execute_simulate,
    set_active_world,
)
from part_d.validator import validate_tool_call


def _parse_request_to_tool_call(request: str) -> tuple[str, dict[str, Any], str]:
    """Structured NLU parser fallback when no external LLM API key is configured."""
    low = request.lower()

    if any(k in low for k in ("road block", "closure", "one-way", "one way", "wind")):
        if "plan" not in low and "deliver" not in low and "route" not in low:
            m_t = re.search(r"time\s*(\d+)", low)
            at_t = int(m_t.group(1)) if m_t else 0
            return (
                "inspect_road_blocks",
                {"at_time": at_t},
                "User asked about temporary road closures / twist state; inspect_road_blocks is appropriate.",
            )

    if any(k in low for k in ("simulate", "rollout", "step the world")):
        m_s = re.search(r"(\d+)\s*step", low)
        steps = int(m_s.group(1)) if m_s else 5
        return (
            "simulate",
            {"steps": steps},
            f"User requested world simulation for {steps} steps; calling simulate.",
        )

    # Route planning
    alg = "A*"
    for cand in ("bfs", "ucs", "dls", "ids", "greedy", "fast_astar"):
        if cand in low:
            alg = cand.upper() if cand != "fast_astar" else "fast_astar"
            break

    stops = [int(x) for x in re.findall(r"stop\s*(\d+)", low)]
    avoid: list[str] = []
    for t in ("mud", "ford", "grass", "road", "lava"):
        if f"avoid {t}" in low or f"no {t}" in low:
            avoid.append(t)

    max_cost = None
    m_cost = re.search(r"(?:cost|budget)\s*(?:under|less than|<=|<)\s*(\d+(?:\.\d+)?)", low)
    if m_cost:
        max_cost = float(m_cost.group(1))

    args: dict[str, Any] = {"algorithm": alg}
    if stops:
        args["stop_order"] = stops
    if avoid:
        args["avoid_terrains"] = avoid
    if max_cost is not None:
        args["max_cost"] = max_cost

    thought = f"Extracted routing intent: algorithm={alg}, stops={stops or 'any'}, avoid={avoid or 'none'}, max_cost={max_cost}."
    return "plan_route", args, thought


class LLMDispatcher:
    """Dispatcher connecting natural-language requests to validated Part B/C/twist tools."""

    def __init__(self, world: GridWorld, use_validation: bool = True) -> None:
        self.world = world
        self.use_validation = use_validation
        set_active_world(world)
        self.backend = "local_structured_fallback"
        self.llm_with_tools = None

        load_dotenv(PROJECT_ROOT / ".env")
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if api_key:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI

                model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
                llm = ChatGoogleGenerativeAI(
                    model=model_name,
                    temperature=0,
                    google_api_key=api_key,
                    timeout=20,
                    max_retries=1,
                )
                self.llm_with_tools = llm.bind_tools(DISPATCHER_TOOLS)
                self.backend = f"langchain_google_genai:{model_name}"
            except Exception:
                self.llm_with_tools = None

    def dispatch(self, request: str) -> dict[str, Any]:
        """Process a natural-language request and return trace + execution outcome."""
        tool_name = ""
        args: dict[str, Any] = {}
        thought = ""

        fallback_note = ""
        if self.llm_with_tools is not None:
            try:
                ai_msg = self.llm_with_tools.invoke(request)
                if getattr(ai_msg, "tool_calls", None):
                    tc = ai_msg.tool_calls[0]
                    tool_name = tc["name"]
                    args = tc["args"]
                    thought = f"LLM selected tool '{tool_name}' with args {args}."
                else:
                    fallback_note = "LLM returned no tool_calls; "
            except Exception as exc:
                fallback_note = f"LLM call failed ({type(exc).__name__}); "

        if not tool_name:
            tool_name, args, parsed_thought = _parse_request_to_tool_call(request)
            thought = f"{fallback_note}{parsed_thought}"

        # Validation gate
        validation_errors: list[str] = []
        if self.use_validation:
            val = validate_tool_call(tool_name, args, self.world)
            if not val.valid:
                return {
                    "request": request,
                    "backend": self.backend,
                    "success": False,
                    "rejected_by_validator": True,
                    "tool_calls": 1,
                    "trace": [
                        {
                            "stage": "Sense",
                            "content": f"Received request: '{request}'",
                        },
                        {
                            "stage": "Reason",
                            "Thought": thought,
                            "Action": f"{tool_name}({args})",
                        },
                        {
                            "stage": "Act / Observation",
                            "Observation": f"Validation rejected call: {val.errors}",
                        },
                    ],
                    "validation_errors": val.errors,
                    "result": None,
                }
            args = val.sanitized_args

        # Execute tool
        try:
            if tool_name == "plan_route":
                obs = execute_plan_route(**args)
                success = bool(obs.get("found", False)) and bool(obs.get("within_budget", True))
            elif tool_name == "simulate":
                obs = execute_simulate(**args)
                success = True
            elif tool_name == "inspect_road_blocks":
                obs = execute_inspect_road_blocks(**args)
                success = True
            else:
                raise ValueError(f"Unknown tool: {tool_name}")
        except Exception as exc:
            return {
                "request": request,
                "backend": self.backend,
                "success": False,
                "rejected_by_validator": False,
                "tool_calls": 1,
                "runtime_error": str(exc),
                "trace": [
                    {"stage": "Sense", "content": f"Received request: '{request}'"},
                    {"stage": "Reason", "Thought": thought, "Action": f"{tool_name}({args})"},
                    {"stage": "Act / Observation", "Observation": f"Execution error: {exc}"},
                ],
                "result": None,
            }

        # Strip heavy path list from trace summary
        obs_summary = {k: v for k, v in obs.items() if k not in ("all_actions", "path")}
        return {
            "request": request,
            "backend": self.backend,
            "success": success,
            "rejected_by_validator": False,
            "tool_calls": 1,
            "trace": [
                {"stage": "Sense", "content": f"Received request: '{request}'"},
                {"stage": "Reason", "Thought": thought, "Action": f"{tool_name}({args})"},
                {"stage": "Act / Observation", "Observation": obs_summary},
            ],
            "result": obs,
        }
