# CS-370 Artificial Intelligence — Open Ended Lab (OEL)
**Title:** Autonomous Delivery Agent under Uncertainty and Competition

## Group Members
- **MUHAMMAD TALHA** — CMS ID: `486689`
- **Husnain Ishtiaq** — CMS ID: `486683`
- **MUHAMMAD Zeeshan Muzaffar** — CMS ID: `486680`

## Generated Instance (`0c94ebfd`)
Generated via `python oel_instance.py 486689 486683 486680`:
- **Grid Size:** `26 × 26`
- **Terrain Costs:** `road: 2`, `grass: 4`, `mud: 6`, `ford: 9`
- **Obstacle Density:** `0.186`
- **Start (Depot):** `[11, 19]`
- **Delivery Stops (6):** `[2, 7]`, `[18, 24]`, `[3, 8]`, `[11, 20]`, `[15, 23]`, `[2, 18]`
- **Rival Type & Depth:** `interceptor` (search depth `4`)
- **Slip Probability:** `0.29`
- **Assigned Twists:** `wind_drift`, `one_way_streets`
- **Proposed Third Twist:** `random_temporary_road_blocks`

### Proposed Third Twist Specification (`random_temporary_road_blocks`)
- **Eligible cells:** Normally traversable road cells (`grid == 0`) excluding the depot, delivery stops, and the agent's current cell.
- **Frequency & concurrency:** Up to 3 active closures at a time; new closure spawns with probability `0.25` per step.
- **Duration:** `5` time steps before automatically reopening.
- **Sensing & waiting:** Active closures and their expiry times are observable; waiting in place is a legal action (cost `1`).

## Project Structure
```
CS370_OEL/
├── config/          # Instance data (instance.json, grid_0c94ebfd.npy), settings.py
├── environment/     # World grid, cost map, transitions, temporary blocks, slip, rival
├── part_a/          # World model, NumPy vs Python benchmark, PEAS & environment analysis
├── part_b/          # Search problem & from-scratch planners (BFS, UCS, DLS, IDS, Greedy, A*)
├── part_c/          # Reduced rival game, Minimax, Alpha-Beta, evaluation & game experiments
├── part_d/          # LLM dispatcher, tools, argument validator & evaluation
├── part_e/          # Streamlit UI, visualizer & central agent integration
├── experiments/     # Experiment runners, ablation, results/
├── tests/           # Unit and integration tests
├── reports/         # Generated figures, tables, and IEEE report assets
├── run_all.py       # Single-command reproduction entry point
├── requirements.txt
└── README.md
```

## Quick Start
```bash
pip install -r requirements.txt
python run_all.py
```
