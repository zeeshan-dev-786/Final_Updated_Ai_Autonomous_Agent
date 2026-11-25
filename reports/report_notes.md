# CS-370 Artificial Intelligence — OEL Report & Viva Reference
**Group Stamp:** `MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)`  
**Instance ID:** `0c94ebfd` (`26 × 26` grid, `road=2, grass=4, mud=6, ford=9`, `obstacle_density=0.186`, `slip_probability=0.29`, `adversary=interceptor`, `adversary_search_depth=4`)  
**Twists:** `wind_drift`, `one_way_streets`, and proposed 3rd twist `random_temporary_road_blocks`

---

## 1. Part A — World Model & Agent Formalisation
- **Cost-Map Benchmark:** Pure-Python nested loop vs vectorized NumPy (`26 × 26`) achieved **`8.21x`** speed-up in `run_all.py` (`9.96x` in standalone `test_phase2.py`).
- **PEAS:**
  - *Performance:* Complete all 6 parcel deliveries, minimize cumulative terrain cost, respect one-way streets, adapt to wind drift and temporary road blocks, evade the interceptor rival.
  - *Environment:* `26 × 26` grid, 4 terrains, `18.6%` permanent obstacles, depot `(11, 19)`, 6 stops, `slip=0.29`, `interceptor` (depth `4`), `wind_drift`, `one_way_streets` (`43` road cells), `random_temporary_road_blocks`.
  - *Actuators:* `UP`, `DOWN`, `LEFT`, `RIGHT`, `WAIT` (cost `1.0`), replanning triggers.
  - *Sensors:* Agent coordinates, terrain cost map, one-way street orientations, active temporary closures & expiry times, delivered parcel set, rival coordinates.
- **Environment Classification:** Fully observable (at each decision step; no fog twist), Stochastic (`slip=0.29`, `wind_drift`, random temporary closures), Sequential, Dynamic (concurrent interceptor + expiring closures), Discrete, Multi-agent (competitive).
- **Agent Type:** **Utility-based agent** (trades off terrain cost, one-way detours, waiting vs detouring, slip/wind risk, and rival interception). A **simple reflex agent** fails because it has no memory of delivered parcels, gets trapped by one-way streets/obstacles, and cannot anticipate block expirations or the interceptor.

---

## 2. Part B — Route Planning
### Custom Heuristic (`mst_terrain`) Proof
$$h_{\text{MST}}(s) = \min_{u \in U(s)} \left(c_{\min} \cdot d_1(\text{pos}, u)\right) + \text{MST}(U(s), c_{\min} \cdot d_1)$$
where $c_{\min} = 2.0$ (`road`) and $U(s)$ is the set of undelivered stops.
- **Admissibility:** Every valid tour from `pos` visiting all stops in $U(s)$ visits some first stop $u^* \in U(s)$ (cost $\ge c_{\min} d_1(\text{pos}, u^*)$) and spans $U(s)$ with total cost $\ge \text{MST}(U(s), c_{\min} d_1)$. Neither `one_way_streets` nor `random_temporary_road_blocks` creates shortcuts. Thus $h_{\text{MST}}(s) \le h^*(s)$.
- **Consistency:** On any transition $s \to s'$ with cost $c(s, s')$:
  - `WAIT`: $h(s) - h(s') = 0 \le 1.0 = c(s, s')$.
  - Move without delivery ($U(s') = U(s)$): triangle inequality gives $\min_u c_{\min} d_1(\text{pos}, u) - \min_u c_{\min} d_1(\text{pos}', u) \le c_{\min} \le c(s, s')$, and $\text{MST}(U(s))$ is unchanged.
  - Move delivering stop $v \in U(s)$: connecting $v$ to its nearest neighbor in $U(s)\setminus\{v\}$ forms a spanning tree of $U(s)$, so $\text{MST}(U(s)) \le \min_{u \in U(s)\setminus\{v\}} c_{\min} d_1(v, u) + \text{MST}(U(s)\setminus\{v\}) = h(s')$, and $\min_u c_{\min} d_1(\text{pos}, u) \le c_{\min} \le c(s, s')$.
  - Empirically verified on `0c94ebfd`: **`0` consistency violations** across all expanded transitions.

### Measured Part B Results (`0c94ebfd`)
- **Full 6-Stop:**
  - `UCS`: `cost=162.0`, `nodes=8869`, `mem=3180.14 KB`
  - `A* (manhattan_min)`: `cost=162.0`, `nodes=6568`, `mem=2489.33 KB`
  - `A* (farthest_stop)`: `cost=162.0`, `nodes=4162`, `mem=1243.76 KB`
  - **`A* (mst_terrain)`:** `cost=162.0`, `nodes=2084`, `mem=583.28 KB` (`consistent=True`)
  - `A* (weighted_mst, w=5.0)`: `cost=174.0`, `nodes=103`, **`gap=+7.41%`**
  - `Greedy (mst_terrain)`: `cost=192.0`, `nodes=69`, **`gap=+18.52%`**
- **Memory-Limit (`40.0 KB`, 4-stop subproblem):** `IDS` stayed at **`15.94 KB`** (hit `30,000` node limit due to repeated depth iterations); `A*` hit **`62.57 KB`** and terminated early (`memory_limit`) at `300` nodes.

---

## 3. Part C — Rival Agent (`interceptor`, depth `4`)
- **Pruning Comparison (Depths 2–4):**
  - Depth 2: Minimax `21` vs Alpha-Beta `12` (**`42.86%` saved**)
  - Depth 3: Minimax `77` vs Alpha-Beta `29` (**`62.34%` saved**)
  - Depth 4: Minimax `245` vs Alpha-Beta `54` (**`77.96%` saved**)
- **Evaluation Function:** 5 weighted features (`w_progress=350`, `w_stop_dist=90`, `w_rival_dist=30`, `w_mobility=15`, `w_terrain=10` selected via grid search).
- **30-Game Interceptor Evaluation (Stochastic `slip=0.29` + `wind_drift` + `random_temporary_road_blocks`):**
  - Wins: `0/30` (`0.0%`, 95% CI `[0.0000, 0.1135]`)
  - Draws: `9/30` (`30.0%`, 95% CI `[0.1666, 0.4788]`)
  - Losses: `21/30` (`70.0%`, 95% CI `[0.5212, 0.8334]`)
  - Avg Replans/Game: `15.6` (`468` total slips); Avg Cost Stochastic `231.78` vs Deterministic `237.13` (stochastic games often ended earlier via interception).

---

## 4. Part D — LLM Dispatcher (`langchain_google_genai:gemini-3.5-flash`)
- **Tools:** `plan_route`, `simulate`, `inspect_road_blocks`.
- **20-Request Evaluation:**
  - **Validation OFF:** `14/20` successes, **`2` runtime crashes** (Request 14 `stop 9`, Request 16 `fast_astar`), and Request 17 (`avoid lava`) silently ignored the invalid terrain.
  - **Validation ON:** `13/20` successes, **`3/3` invalid requests caught before execution**, **`0` runtime crashes**.
  - **Direct vs LLM (12 valid routing requests):** `direct_success = 66.7%`, `llm_success = 66.7%`, `avg_tool_calls = 1.0`.

---

## 5. Part E — 30-Scenario Evaluation, Ablation, Failure Analysis & Ethics
### 30-Scenario Route Planning (Mean ± 95% CI, 29/30 solvable)
- `UCS`: `nodes = 2018.90 ± 202.90`, `mem = 499.30 ± 60.86 KB`
- `A* (manhattan_min)`: `nodes = 1511.83 ± 199.05`, `mem = 339.71 ± 59.16 KB`
- `A* (farthest_stop)`: `nodes = 1274.90 ± 205.00`, `mem = 288.32 ± 58.82 KB`
- **`A* (mst_terrain)`:** `nodes = 1005.76 ± 204.14`, `mem = 216.43 ± 57.35 KB`
- **MST Ablation:** Removing the MST component increases nodes expanded from `1005.76` to `1511.83` (MST provides a **`33.47%` node reduction**).
- **Temporary Road-Block Ablation:** Enabling closures causes **`3.70 ± 1.05`** closure-triggered replans per run (vs `0.00` when disabled).

### Failure Analysis
1. **Constraint-Induced Disconnects:** In Part D requests 6, 11, 20 (`avoid mud`), avoiding all mud cells disconnected at least one delivery stop from the depot under `one_way_streets`, causing `found=False`.
2. **High Stochasticity vs Interceptor:** With `slip=0.29` + `wind_drift=0.15`, the agent averaged `15.6` replans/game and was intercepted in `21/30` games when deterministic lookahead underestimated lateral drift.
3. **Invalid LLM Arguments:** Without `validator.py`, out-of-range stops (`stop 9`), hallucinated algorithms (`fast_astar`), and unknown terrains (`lava`) caused runtime exceptions or silent constraint drops.
4. **Memory-Limited Search:** Under a `40.0 KB` cap on 4 stops, `A*` exceeded the budget (`62.57 KB`) at `300` nodes while `IDS` stayed at `15.94 KB` but exhausted its `30,000`-node budget.

### Ethics & Reflection (Half-Page Summary)
If the autonomous delivery agent, interceptor model, or LLM dispatcher makes an incorrect decision in a real-world urban logistics deployment, multiple stakeholders are affected: **customers** face delayed or missed critical deliveries (e.g., medical parcels); **pedestrians and motorists** face safety hazards if the agent violates one-way street directions or enters closed construction zones; and **fleet operators** incur higher fuel/terrain wear and liability. Additionally, over-reliance on an unvalidated LLM dispatcher can translate ambiguous natural-language instructions into unsafe or infeasible routes.

To mitigate these risks, our design incorporates four concrete safeguards: (1) **Pre-execution argument validation** (`validator.py`) that rejects out-of-range stops, unknown terrains, and invalid algorithms before any planner or simulator runs; (2) **Hard transition-model constraints** (`transitions.py`) that strictly enforce one-way streets, permanent obstacles, and active temporary road closures regardless of heuristic or LLM preferences; (3) **Reactive replanning** triggered immediately upon slips, wind drift, or newly observed road closures; and (4) **Human-in-the-loop transparency** via the Streamlit UI and Sense–Reason–Act traces, allowing operators to inspect planned paths, active closures, and live parameters before execution.

---

## 6. Viva Quick-Reference Q&A
- **Why is `mst_terrain` admissible & consistent?** Every tour visits a nearest stop ($\ge c_{\min} d_1(\text{pos}, u)$) and spans $U(s)$ ($\ge \text{MST}(U(s))$); separating $\min_u c_{\min} d_1(\text{pos}, u)$ from $\text{MST}(U(s))$ prevents internal-node degree inflation, guaranteeing $h(s) \le c(s, s') + h(s')$ (`0` violations observed).
- **What breaks if `slip_probability = 0.5`?** Deterministic A* and Alpha-Beta plans become unreliable because half of all moves deflect orthogonally; the agent oscillates, triggers constant replanning, and is much more likely to be intercepted or pushed onto high-cost `ford`/`mud` cells.
- **Why does Alpha-Beta save fewer nodes without good move ordering?** Alpha-Beta only prunes when strong moves are evaluated first to tighten $\alpha$ and $\beta$ early; our ordering (`stop_d, -rival_d, terrain_c` for MAX; `d_agent, d_target` for MIN) achieved `77.96%` pruning at depth 4.
- **Why did the LLM fail on Request 14 (`stop 9`)?** The instance has only `6` delivery stops (`1..6`). Without `validator.py`, `stop_order=[9]` caused an `IndexError`; with `validator.py`, it is caught and rejected cleanly before execution.
