"""Part A: PEAS description, environment classification, and agent-type justification."""

from __future__ import annotations

from typing import Any

from config.settings import PROPOSED_THIRD_TWIST, stamp
from environment.world import GridWorld


def get_part_a_formalisation(world: GridWorld) -> dict[str, Any]:
    """Return the complete Part A formalisation tailored to instance 0c94ebfd and its twists."""
    twists = world.instance["twists"]
    return {
        "stamp": stamp(),
        "instance_id": world.instance["instance_id"],
        "twists": twists + [PROPOSED_THIRD_TWIST],
        "peas": {
            "Performance_measure": (
                "Maximize completed parcel deliveries (all 6 stops) while minimizing cumulative "
                "terrain travel cost, avoiding permanent obstacles, respecting one-way street "
                "directions, adapting to wind drift and temporary road closures, and evading "
                "interception by the rival agent."
            ),
            "Environment": (
                f"{world.size}x{world.size} grid city with 4 terrain types (road=2, grass=4, "
                f"mud=6, ford=9), {world.instance['obstacle_density']*100:.1f}% permanent obstacles, "
                f"1 depot at {world.start}, 6 delivery stops, slip probability {world.slip_probability}, "
                f"interceptor rival (depth {world.adversary_depth}), assigned twists "
                f"({', '.join(twists)}), and proposed twist ({PROPOSED_THIRD_TWIST})."
            ),
            "Actuators": (
                "Cardinal movement actions (UP, DOWN, LEFT, RIGHT), WAIT in place (cost 1.0) "
                "to let temporary road closures expire, and route-replanning triggers."
            ),
            "Sensors": (
                "Agent grid coordinates, local/global terrain cost map, active one-way street "
                "orientations, active temporary road-block coordinates and expiry times, "
                "delivered parcel set, and rival interceptor coordinates."
            ),
        },
        "environment_classification": {
            "Observable": {
                "classification": "Fully observable (at each decision step)",
                "justification": (
                    "Neither assigned twist is fog_partial_observability; the agent observes the "
                    "26x26 grid, one-way street directions, active temporary road closures, and "
                    "the rival's position at each step (though future random events are unknown)."
                ),
            },
            "Deterministic": {
                "classification": "Stochastic",
                "justification": (
                    f"Movement has slip probability {world.slip_probability}, the wind_drift twist "
                    "randomly pushes the agent in the prevailing wind direction, and "
                    "random_temporary_road_blocks spawn closures probabilistically over time."
                ),
            },
            "Episodic_vs_Sequential": {
                "classification": "Sequential",
                "justification": (
                    "Every move changes the agent's position, delivered parcel set, time step "
                    "(affecting temporary block expiry), and exposure to one-way street detours."
                ),
            },
            "Static_vs_Dynamic": {
                "classification": "Dynamic",
                "justification": (
                    "The interceptor rival moves concurrently and temporary road blocks open and "
                    "close as time advances, changing traversability during execution."
                ),
            },
            "Discrete_vs_Continuous": {
                "classification": "Discrete",
                "justification": (
                    "Grid coordinates, cardinal/wait actions, terrain costs, and time steps are "
                    "all finite and discrete."
                ),
            },
            "Single_vs_Multi_agent": {
                "classification": "Multi-agent (competitive)",
                "justification": (
                    f"An adversarial {world.adversary_type} rival (search depth {world.adversary_depth}) "
                    "actively predicts and interferes with the delivery agent's route."
                ),
            },
        },
        "agent_type": {
            "recommended": "Utility-based agent",
            "justification": (
                "A utility-based agent is required because multiple valid routes exist to deliver "
                "all 6 parcels, and the agent must trade off terrain costs (2 to 9), one-way "
                "detours, waiting vs detouring around temporary road blocks, wind-drift/slip risk, "
                "and rival interception risk. A goal-based agent alone only checks whether all "
                "stops are visited without optimizing cost/risk trade-offs."
            ),
            "why_simple_reflex_fails": (
                "A simple reflex agent maps only the current percept to an action without memory "
                "or lookahead. It cannot track which of the 6 parcels have been delivered, cannot "
                "plan multi-stop paths around permanent obstacles or one-way streets (getting "
                "trapped in loops), and cannot anticipate temporary block expirations or the "
                "interceptor rival."
            ),
        },
    }
