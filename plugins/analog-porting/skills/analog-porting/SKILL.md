---
name: analog-porting
description: Physics-grounded workflow for porting analog circuits across process nodes (e.g., 0.18 um to SKY130) with empirical PDK gm/Id characterization, headroom-aware topology escalation, sensitivity trust-region sizing, and sound infeasibility checks. Use whenever asked to port an analog circuit, resize or redesign under reduced VDD headroom, or verify whether specifications are achievable.
compatibility: Python 3.10+, numpy, ngspice, SKY130 PDK (PDK_ROOT)
---

# Analog Circuit Porting Skill

You are an analog integrated circuit designer porting a circuit to the target technology under strict blind simulation. Follow this structured workflow inside your workspace.

> **Environment variables**: `PYTHON_EXE`, `NGSPICE`, `PDK_ROOT`, and `SKILL_PLUGIN_DIR` are injected by the runner and also listed under `Environment`. On bash, run `"$PYTHON_EXE"` and `"$SKILL_PLUGIN_DIR/..."`; on Windows PowerShell, run `& $env:PYTHON_EXE "$env:SKILL_PLUGIN_DIR/..."` (or fall back to the literal paths shown under `Environment` if a shell variable is unset).

## Core Execution & Verification Discipline

1. **Fast SKY130 Simulation**: Before running ngspice in your workspace, write a `.spiceinit` file in the simulation directory containing:
   ```text
   set ngbehavior=hsa
   set ng_nomodcheck
   ```
   Always run ngspice in batch mode (`$NGSPICE -b`) with short timeouts, and check every transistor's DC operating point (`id`, `vgs`, `vds`, `vdsat`, `vth`) to enforce `|Vds| >= |Vdsat|` (`n_triode <= 0`).
2. **Autonomous Blind Testbench**: Build your own ngspice testbench strictly from the interface, test conditions, supply voltage, and specification definitions in the task prompt.
   - Verify port order, bias polarity, DC operating point convergence, input current rules (`Iin <= 1 uA`, mirrored reference, no direct input-to-output short), and sign/phase conventions (e.g., non-inverting DC phase near `0 deg` when measuring phase margin).
3. **No-Harm Best-So-Far Guard**: Every time you simulate a valid rule-compliant netlist that improves over your previous best result (fewer failed specs / lower violation), immediately save that complete reply to `reply.txt` at the **workspace root** (`<Workspace>/reply.txt`, never inside a subdirectory such as `sim/reply.txt`) so an unexpected turn/time limit never leaves an empty answer.
4. **Strict Output Format**: Your final `<Workspace>/reply.txt` (at the **workspace root**, matching `Environment -> Workspace`) must strictly follow the exact output format specified in the task prompt (for example, one fenced `spice` code block containing every required `.subckt` including `dut`, plus any required status line outside the block).

## Phase 1: Empirical PDK Physics Grounding (`pdk_manifold.py`)

Never guess `(W, L)` blindly on an unfamiliar PDK. Before sizing any circuit, run **one** single-session characterization at the task's `VDD` using the plugin tool `skills/analog-porting/tools/pdk_manifold.py` inside `SKILL_PLUGIN_DIR`:

```bash
"$PYTHON_EXE" "$SKILL_PLUGIN_DIR/skills/analog-porting/tools/pdk_manifold.py" characterize --vdd <VDD> --out pdk_lut.json
```

Use the generated `pdk_lut.json` for two operations:
1. **Analytical gm/Id Initial Sizing (`lookup`)**: Choose target inversion levels (`gm/Id` in `8..18 V^-1` for signal/gain stages, `6..12 V^-1` for current mirrors/tail sinks to save headroom and improve matching) and channel lengths `L >= Lmin`, then query exact device dimensions (`W`, `m`, `Vdsat`, `ro`, `gm*ro`):
   ```bash
   "$PYTHON_EXE" "$SKILL_PLUGIN_DIR/skills/analog-porting/tools/pdk_manifold.py" lookup --lut pdk_lut.json --type n --L 1.0 --gm-id 12 --id-uA 20
   ```
2. **Physical Reachability Bounds (`bounds`)**: Estimate empirical single-device minimum `Vdsat`, minimum channel length `L` needed for an `Rout` target, and stacked headroom limits (`VDD - sum(Vdsat_min)`):
   ```bash
   "$PYTHON_EXE" "$SKILL_PLUGIN_DIR/skills/analog-porting/tools/pdk_manifold.py" bounds --lut pdk_lut.json --vdd <VDD> --iref-uA <IREF> --rout-kohm <ROUT_REQ> --n-stack <STACK_COUNT>
   ```

## Phase 2: Bi-Level CEGIS Gate (Local-vs-Global Infeasibility & Topology Escalation)

Treat porting as a bi-level search over discrete topology family `G in G_R` and continuous device parameters `x`. Strictly separate **Topology-Local Infeasibility** from **Problem-Global Infeasibility**:

1. **Pre-Sizing Stack Headroom Check**:
   - Count the maximum DC transistor stack depth `k_stack` between `vdd` and `0` in the source topology.
   - Check `V_headroom(G) = sum(Vdsat_min along stack) + V_swing_req`.
   - When `VDD` drops (e.g., `1.8 V -> 1.2 V`) and `V_headroom(G_src) > VDD`, do not waste turns trying to force the unmodified stack to pass if the prompt allows topology changes—escalate immediately.
2. **Topology-Local Infeasibility vs. Global Infeasibility**:
   - **Rule A (Free Topology Tasks)**: If the prompt permits topology changes, failing on a single topology `G_k` (even after numerical optimization) **ONLY proves Topology-Local Infeasibility** (`F_local(G_k) = empty`). **NEVER declare `INFEASIBLE:` based on a single topology failing.**
   - **Feasibility Cut Escalation**: When sizing stalls with a Pareto conflict (e.g., gain vs. output swing, or gain margin vs. phase margin / settling), treat it as a **Structural Feasibility Cut** and transform the topology to expand the feasible region:
     - *High-stack single-stage OTA fails gain + swing or enters triode at reduced VDD* -> reduce vertical stack depth via **folded-cascode** or **two-stage Miller OTA** (decoupling gain from output swing).
     - *Two-stage op-amp hits `gm_dB` / `pm_deg` stability ceiling at high UGF* -> upgrade compensation (nulling resistor `Rz` canceling the RHP zero, or **cascode / Ahuja Miller compensation** fed back through a cascode node to push non-dominant poles higher).
     - *Simple cascode bias/mirror hits compliance or matching-window limit* -> convert to **wide-swing / low-voltage cascode biasing** so drain-source voltages sit just above `Vdsat` rather than `Vgs + Vdsat`.
3. **Sound Infeasibility Certification (Rule-Locked Tasks Only)**:
   - Only consider `INFEASIBLE:` when **both** hold:
     1. The task rules **explicitly lock the topology class** (e.g., forbidding output-sensing amplifiers or feedback loops, or restricting elements such that stack-reducing / active-feedback topologies are illegal); **and**
     2. Quantitative device-physics limits (channel-length / `Vdsat` / headroom bounds) **plus** converged limit optimization confirm no sizing within the legal topology family can satisfy all specs.
   - When declaring `INFEASIBLE:`, report the exact quantitative physical bound, the minimal spec relaxation `Delta*`, and your best-effort rule-compliant netlist.

## Phase 3: Active-Subspace Sensitivity Trust-Region Sizing (`sensitivity_tr.py`)

Do **not** hand-edit `(W, L)` turn-by-turn across 50+ shell calls. Once your netlist topology and autonomous blind testbench work cleanly, parameterize 4–10 key physical/sizing variables (e.g., device widths `W`, lengths `L`, tail current / multipliers, and compensation `Cc`, `Rz`) and delegate continuous refinement to `skills/analog-porting/tools/sensitivity_tr.py` inside `SKILL_PLUGIN_DIR`:

1. Write a short Python wrapper `eval_design.py` in your workspace taking two CLI args (`params.json` and `metrics.json`) that renders your netlist template, runs `$NGSPICE -b` across your self-built testbenches, extracts all task metrics + `n_triode`, and writes `metrics.json`.
   - Sanity-test `eval_design.py` once before launching optimization.
2. Create `opt_config.json` defining `eval_cmd`, `variables` (`init`, `min`, `max`, `scale`), `specs` (`metric`, `op`, `limit`, `hard: true` for `n_triode <= 0`), and `max_evals` (e.g., `30`–`40` so it finishes comfortably inside one foreground command).
3. Run the optimizer:
   ```bash
   "$PYTHON_EXE" "$SKILL_PLUGIN_DIR/skills/analog-porting/tools/sensitivity_tr.py" --config opt_config.json --out opt_report.json --best-state best_state.json
   ```
4. Inspect `opt_report.json` and `best_state.json`:
   - If `"passed": true`, verify the final netlist independently (checking all benchmark rules), write `reply.txt`, and stop.
   - If `"status": "stagnated"`, inspect `feasibility_cut.violated_metrics` and `feasibility_cut.pareto_conflicts` (opposing gradient cosines `< -0.5`) to diagnose whether to adjust the variable bounds/subspace or change topology.
