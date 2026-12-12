---
name: analog-porting
description: Workflow for porting analog circuits across process nodes (e.g., 0.18 um to SKY130) with empirical PDK gm/Id characterization and sensitivity trust-region sizing. Use whenever asked to port an analog circuit, resize devices for a target technology, or optimize circuit specifications in ngspice.
compatibility: Python 3.10+, numpy, ngspice, SKY130 PDK (PDK_ROOT)
---

# Analog Circuit Porting Skill

You are an analog integrated circuit designer porting a circuit to the target technology under strict blind simulation. Follow this structured workflow inside your workspace.

> **Environment variables**: `PYTHON_EXE`, `NGSPICE`, `PDK_ROOT`, `SKY130_LIB`, and `SKILL_PLUGIN_DIR` are injected by the runner and also listed under `Environment`. On bash, run `"$PYTHON_EXE"` and `"$SKILL_PLUGIN_DIR/..."`; on Windows PowerShell, run `& $env:PYTHON_EXE "$env:SKILL_PLUGIN_DIR/..."` (or fall back to the literal paths shown under `Environment` if a shell variable is unset).

## Core Execution & Verification Discipline

1. **Fast Canonical SKY130 Simulation**: Always `.lib` the canonical `SKY130_LIB` path (`libs.tech/combined/sky130.lib.spice`, never `libs.tech/ngspice/sky130.lib.spice`) so local measurements match the continuous SKY130 models. Before running ngspice in your workspace, write a `.spiceinit` file in the simulation directory containing:
   ```text
   set ngbehavior=hsa
   set ng_nomodcheck
   ```
   Always run ngspice in batch mode (`$NGSPICE -b`) with short timeouts, and check every transistor's DC operating point (`id`, `vgs`, `vds`, `vdsat`, `vth`) to enforce `|Vds| >= |Vdsat|` (`n_triode <= 0`).
2. **Autonomous Blind Testbench**: Build your own ngspice testbench strictly from the interface, test conditions, supply voltage, and specification definitions in the task prompt.
   - Verify port order, bias polarity, DC operating point convergence, input current rules (`Iin <= 1 uA`, mirrored reference, no direct input-to-output short), and sign/phase conventions (e.g., non-inverting DC phase near `0 deg` when measuring phase margin).
3. **No-Harm Best-So-Far Guard**: Write an initial baseline `<Workspace>/reply.txt` as soon as your **first working rule-compliant netlist** simulates cleanly—do not wait until the end of the run. Whenever a subsequent simulation achieves a strictly lower violation or fewer failed specs, immediately overwrite `<Workspace>/reply.txt` at the **workspace root** (never inside a subdirectory such as `sim/reply.txt`), and wrap up cleanly with the best design before approaching the turn budget.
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

## Phase 3: Active-Subspace Sensitivity Trust-Region Sizing (`sensitivity_tr.py`)

Do **not** write ad-hoc sweep scripts or hand-edit `(W, L)` turn-by-turn across 50+ shell calls. Once your netlist topology and autonomous blind testbench work cleanly, parameterize 4–10 key sizing variables (e.g., device widths `W`, lengths `L`, tail current / multipliers, and compensation `Cc`, `Rz`) and delegate continuous refinement directly to `skills/analog-porting/tools/sensitivity_tr.py` inside `SKILL_PLUGIN_DIR`:

1. Write a short Python wrapper `eval_design.py` in your workspace taking two CLI args (`params.json` and `metrics.json`) that renders your netlist template inside an isolated temporary directory (`tempfile.TemporaryDirectory()`), runs `$NGSPICE -b` across your self-built testbenches, extracts all task metrics + `n_triode`, and writes `metrics.json`.
   - Sanity-test `eval_design.py` once before launching optimization.
2. **Symmetry Preservation**: Bind matched differential input, active load, current-mirror, and cascode pairs to shared optimization variables (`W_in`, `W_load`, `L_cm`, etc.) so sizing steps preserve circuit symmetry and avoid artificial offset.
3. Create `opt_config.json` defining `eval_cmd`, `variables` (`init`, `min`, `max`, `scale`), `specs` (`metric`, `op`, `limit`, `hard: true` for `n_triode <= 0`), and `max_evals` (e.g., `40`–`50`; Broyden rank-1 Jacobian updates turn one `45`-eval run into 15–25 Hinge-Quadratic trust-region steps that refine violated specs while protecting already-satisfied margins).
4. Run the optimizer (pass `--workers 4` when `eval_design.py` uses per-call temp dirs for faster parallel finite-difference Jacobians):
   ```bash
   "$PYTHON_EXE" "$SKILL_PLUGIN_DIR/skills/analog-porting/tools/sensitivity_tr.py" --config opt_config.json --out opt_report.json --best-state best_state.json --workers 4
   ```
5. Immediately sync the winning `best_state.json` netlist into `<Workspace>/reply.txt` after each optimizer call, then inspect `opt_report.json`:
   - If `"passed": true`, verify the final netlist independently (checking all benchmark rules), update `<Workspace>/reply.txt`, and stop.
   - If `"status": "stagnated"`, inspect `feasibility_cut.violated_metrics` and `feasibility_cut.pareto_conflicts` (opposing gradient cosines `< -0.5`) to diagnose whether to adjust the variable bounds/subspace or change topology.
