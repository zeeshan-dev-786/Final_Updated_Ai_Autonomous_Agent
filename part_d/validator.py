"""Part D: Argument validation layer checking LLM-generated tool arguments against the instance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from environment.world import GridWorld

VALID_ALGORITHMS = {"BFS", "UCS", "DLS", "IDS", "GREEDY", "A*", "ASTAR"}
VALID_TERRAINS = {"road", "grass", "mud", "ford"}
VALID_HEURISTICS = {"zero", "manhattan_min", "farthest_stop", "mst_terrain", "weighted_mst"}


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str]
    sanitized_args: dict[str, Any]


def validate_tool_call(
    tool_name: str, args: dict[str, Any], world: GridWorld
) -> ValidationResult:
    """Validate tool name and arguments against the active GridWorld instance."""
    errors: list[str] = []
    clean = dict(args)
    num_stops = len(world.delivery_stops)

    if tool_name == "plan_route":
        alg = str(clean.get("algorithm", "A*")).strip().upper()
        if alg not in VALID_ALGORITHMS:
            errors.append(f"Invalid algorithm '{clean.get('algorithm')}'. Must be one of {sorted(VALID_ALGORITHMS)}.")
        else:
            clean["algorithm"] = "A*" if alg == "ASTAR" else alg

        heur = str(clean.get("heuristic", "mst_terrain")).strip()
        if heur not in VALID_HEURISTICS:
            errors.append(f"Invalid heuristic '{heur}'. Must be one of {sorted(VALID_HEURISTICS)}.")

        stop_order = clean.get("stop_order")
        if stop_order is not None:
            if not isinstance(stop_order, list) or not all(isinstance(x, int) for x in stop_order):
                errors.append("stop_order must be a list of integer stop indices.")
            else:
                bad = [s for s in stop_order if s < 1 or s > num_stops]
                if bad:
                    errors.append(f"Stop indices {bad} out of range 1..{num_stops}.")
                if len(set(stop_order)) != len(stop_order):
                    errors.append("stop_order contains duplicate stop indices.")

        avoid = clean.get("avoid_terrains")
        if avoid is not None:
            if not isinstance(avoid, list):
                errors.append("avoid_terrains must be a list of terrain names.")
            else:
                bad_t = [t for t in avoid if str(t).lower() not in VALID_TERRAINS]
                if bad_t:
                    errors.append(f"Unknown terrain(s) {bad_t}. Valid: {sorted(VALID_TERRAINS)}.")
                else:
                    clean["avoid_terrains"] = [str(t).lower() for t in avoid]

        max_cost = clean.get("max_cost")
        if max_cost is not None and (not isinstance(max_cost, (int, float)) or max_cost <= 0):
            errors.append("max_cost must be a positive number.")

    elif tool_name == "simulate":
        steps = clean.get("steps", 5)
        if not isinstance(steps, int) or steps <= 0 or steps > 200:
            errors.append("steps must be an integer between 1 and 200.")

    elif tool_name == "inspect_road_blocks":
        at_time = clean.get("at_time", 0)
        if not isinstance(at_time, int) or at_time < 0:
            errors.append("at_time must be a non-negative integer.")

    else:
        errors.append(f"Unknown tool '{tool_name}'.")

    return ValidationResult(valid=len(errors) == 0, errors=errors, sanitized_args=clean)
