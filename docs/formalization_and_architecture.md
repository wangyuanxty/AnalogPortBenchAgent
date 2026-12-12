# Physics-Grounded Bi-Level CEGIS for Cross-Technology Analog Circuit Porting

This document formalizes the analog circuit porting problem in **AnalogPortBench** and specifies our **Physics-Grounded Bi-Level CEGIS** agent architecture and plugin operators, designed for direct adaptation into top-tier EDA / AI venues (e.g., IEEE TCAD, IEEE TCAS-I, DAC, ICCAD, ICLR, NeurIPS).

---

## 1. Problem Formulation: Bi-Level Mixed-Discrete-Continuous CSP with Infeasibility Certification

Let a source analog circuit be given by $(G_{\text{src}}, x_{\text{src}}, \mathcal{P}_{\text{src}}, V_{\text{DD,src}})$, where $G_{\text{src}}$ is the circuit netlist topology, $x_{\text{src}} \in \mathbb{R}_{>0}^{d(G_{\text{src}})}$ are device sizes, $\mathcal{P}_{\text{src}}$ is the source process node (e.g., $0.18\,\mu\text{m}$ CMOS), and $V_{\text{DD,src}}$ is the nominal supply voltage. Given a target process design kit $\mathcal{P}_{\text{tgt}}$ (e.g., SkyWater SKY130 LVT), target supply $V_{\text{DD}} \le V_{\text{DD,src}}$, port/structural rule set $\mathcal{R}$ (interface preservation, valid device types, minimum feature sizes, reference-mirroring rules, and optional topology restrictions such as forbidding output feedback), and performance specifications $\mathcal{S} = \{g_i(y) \le 0\}_{i=1}^{m}$, cross-technology analog porting seeks a tuple $(\tau, G, x, \mathcal{C}, \Delta^*)$ under the blind evaluation simulator $\mathcal{F}_{\mathcal{P}_{\text{tgt}}, V_{\text{DD}}}(G, x) \mapsto (y, z)$ (where $y \in \mathbb{R}^m$ are measured circuit metrics and $z$ are device operating points):

1. **Feasible Porting ($\tau = \texttt{FEASIBLE}$)**: Find a rule-compliant topology $G \in \mathcal{G}_{\mathcal{R}}$ and sizing vector $x \in \mathcal{X}(G) \subset \mathbb{R}_{>0}^{d(G)}$ satisfying both **inner headroom constraints** and **outer specification constraints**:
   $$h_j(G, x) := |V_{\text{dsat},j}(G, x)| - |V_{\text{ds},j}(G, x)| \le 0, \qquad \forall j \in \mathcal{M}(G),$$
   $$g_i\big(y(G, x)\big) \le 0, \qquad \forall i \in \{1, \dots, m\}.$$
   For standard inequality limits, the normalized signed residual is defined as:
   $$r_i(G, x) := \begin{cases}
   \dfrac{y_i^{\min} - y_i}{\max(|y_i^{\min}|, \varepsilon)}, & \text{if } y_i \ge y_i^{\min}, \\[8pt]
   \dfrac{y_i - y_i^{\max}}{\max(|y_i^{\max}|, \varepsilon)}, & \text{if } y_i \le y_i^{\max}, \\[8pt]
   \dfrac{|y_i| - y_i^{\text{abs}}}{\max(|y_i^{\text{abs}}|, \varepsilon)}, & \text{if } |y_i| \le y_i^{\text{abs}},
   \end{cases}$$
   so that $r_i \le 0 \iff g_i(y) \le 0$. Combining specification and headroom violations yields the scalar violation functional:
   $$\Phi(G, x) := \sum_{i=1}^{m} w_i \max\big(0, r_i(G, x)\big)^2 + \sum_{j \in \mathcal{M}(G)} w_{\text{sat}} \max\big(0, h_j(G, x)\big)^2.$$

2. **Infeasibility Certification ($\tau = \texttt{INFEASIBLE}$)**: When $\Phi(G, x) > 0$ for all $G \in \mathcal{G}_{\mathcal{R}}$ and $x \in \mathcal{X}(G)$, output:
   - a calibrated device-physics infeasibility certificate $\mathcal{C}_{\text{phys}}$,
   - the minimal specification relaxation $\Delta^* = \arg\min_{\Delta \ge 0} \|\Delta\|$ under which $\mathcal{F}_{\text{global}}(\mathcal{S} + \Delta) \neq \emptyset$, and
   - a best-effort design $x_{\text{best}} \in \arg\min_{x \in \mathcal{X}(G)} \Phi(G, x)$.

---

## 2. Core Theoretical Framework

### 2.1 Local-vs-Global Infeasibility Separation

**Definition 1 (Topology-Local vs. Global Feasible Sets).**  
For a fixed rule-compliant topology $G \in \mathcal{G}_{\mathcal{R}}$, define its topology-local feasible set as
$$\mathcal{F}_{\text{local}}(G) := \left\{ x \in \mathcal{X}(G) \;\middle|\; \Phi(G, x) = 0 \right\}.$$
The global feasible set over the admissible topology family $\mathcal{G}_{\mathcal{R}}$ is the union
$$\mathcal{F}_{\text{global}} := \bigcup_{G \in \mathcal{G}_{\mathcal{R}}} \mathcal{F}_{\text{local}}(G).$$

**Definition 2 (Vertical Stack Headroom Bound).**  
Let $\mathcal{P}_{\text{stack}}(G)$ denote the set of DC supply-to-ground transistor paths in $G$. Under target technology $\mathcal{P}_{\text{tgt}}$, let $V_{\text{dsat},j}^{\min}(\mathcal{P}_{\text{tgt}}, I_j, L_j)$ be the minimum achievable saturation voltage of transistor $j$ needed to support bias current $I_j$ and output-resistance requirement (via channel length $L_j$). The minimum headroom demand of topology $G$ under required output swing $V_{\text{swing,req}}$ is:
$$V_{\text{headroom}}(G) := \max_{p \in \mathcal{P}_{\text{stack}}(G)} \left(\sum_{j \in p} V_{\text{dsat},j}^{\min}(\mathcal{P}_{\text{tgt}}, I_j, L_j)\right) + V_{\text{swing,req}}.$$
Whenever $V_{\text{headroom}}(G) > V_{\text{DD}}$, we have $\mathcal{F}_{\text{local}}(G) = \emptyset$.

**Proposition 1 (Non-Equivalence of Local and Global Infeasibility).**  
*Let $G_{\text{src}} \in \mathcal{G}_{\mathcal{R}}$ satisfy $\mathcal{F}_{\text{local}}(G_{\text{src}}) = \emptyset$ (i.e., $\min_{x} \Phi(G_{\text{src}}, x) > 0$). Whenever $\mathcal{R}$ permits stack-depth-reducing or compensation-order-increasing structural transformations $T: G_{\text{src}} \mapsto G' \in \mathcal{G}_{\mathcal{R}}$ such that $V_{\text{headroom}}(G') \le V_{\text{DD}}$ (or the gain-bandwidth-margin feasible region strictly expands), $\mathcal{F}_{\text{local}}(G_{\text{src}}) = \emptyset$ does not imply $\mathcal{F}_{\text{global}} = \emptyset$.*

*Proof Sketch.*  
Suppose $G_{\text{src}}$ is a $k$-stacked single-stage amplifier (e.g., $k=5$ in a telescopic OTA) with $V_{\text{headroom}}(G_{\text{src}}) > V_{\text{DD}}$. Every $x \in \mathcal{X}(G_{\text{src}})$ either pushes output/cascode devices into triode ($h_j > 0$), collapsing $g_m r_o$ and DC gain, or collapses $V_{\text{swing}}$ below $V_{\text{swing,req}}$, hence $\mathcal{F}_{\text{local}}(G_{\text{src}}) = \emptyset$. Applying a port-preserving folded or two-stage transformation $G' = T(G_{\text{src}}) \in \mathcal{G}_{\mathcal{R}}$ reduces the maximum output-stage stack depth from $k=5$ to $k'=2$ or $k'=4$ (decoupling input pair, gain stage, and output swing), lowering $V_{\text{headroom}}(G')$ below $V_{\text{DD}}$ while decoupling gain ($A_0 = A_1 A_2$) from swing. Thus $\mathcal{F}_{\text{local}}(G') \neq \emptyset$ and $\mathcal{F}_{\text{global}} \neq \emptyset$. $\blacksquare$

*Empirical Validation.* In our 12-task Bare Agent study (`deepseek-flash`, `effort=medium`), all 3 false-alarm `INFEASIBLE` declarations occurred precisely because the agent conflated $\mathcal{F}_{\text{local}}(G_{\text{src}}) = \emptyset$ with $\mathcal{F}_{\text{global}} = \emptyset$ (e.g., concluding *"this single-stage topology cannot simultaneously deliver dc_gain_dB and swing_V"* on `T2__ota_tele__p0_as_source` and `T3__ota_tele__hard_5_allround_power`, or failing to escalate compensation structure on `T3__opamp_2stg__hard_1_gain_ugf`).

---

### 2.2 Sound Device-Physics Infeasibility Certification

**Theorem 1 (Sound Sufficient Condition for Global Infeasibility under Topology-Locked Rules).**  
*Suppose rule set $\mathcal{R}$ constrains the admissible topology family $\mathcal{G}_{\mathcal{R}}$ to open-loop / non-feedback structures (e.g., prohibiting output-sensing amplifiers or feedback loops in current-mirror/bias tasks). Let $\mathcal{L}_{\mathcal{P}_{\text{tgt}}}$ be the empirical device characterization table measured on $\mathcal{P}_{\text{tgt}}$ over all valid lengths $L \ge L_{\min}(\mathcal{P}_{\text{tgt}})$ and inversion levels $g_m/I_D$. Define the device-physics reachability bound:*
1. *For compliance voltage $V_{\min}$ with output resistance target $R_{\text{out}}^{\text{req}}$ at bias $I_{\text{ref}}$:*
   $$L_{\text{req}} := \inf\left\{ L \ge L_{\min} \;\middle|\; r_o^{\max}(L, I_{\text{ref}}) \ge R_{\text{out}}^{\text{req}} \right\}, \qquad V_{\min}^{\text{LB}} := \alpha_{\text{triode}} \cdot \inf_{L \ge L_{\text{req}}} V_{\text{dsat}}(L, I_{\text{ref}}),$$
   *(where $\alpha_{\text{triode}} \in (0, 1]$ reflects the fraction of $V_{\text{dsat}}$ required for $95\%$ of $I_{\text{ref}}$).*
2. *For cascode source/sink current-matching window $W_{\text{match}}$ over $[0, V_{\text{DD}}]$ with $n_{\text{stack}}$ stacked devices per rail:*
   $$W_{\text{match}}^{\text{UB}} := V_{\text{DD}} - \sum_{j \in \text{sink}} V_{\text{dsat},j}^{\min}(\mathcal{P}_{\text{tgt}}) - \sum_{j \in \text{source}} V_{\text{dsat},j}^{\min}(\mathcal{P}_{\text{tgt}}).$$
*If $\mathcal{G}_{\mathcal{R}}$ is locked against active output-impedance boosting and either $V_{\min}^{\text{req}} < V_{\min}^{\text{LB}}$ or $W_{\text{match}}^{\text{req}} > W_{\text{match}}^{\text{UB}}$ (verified jointly by $\mathcal{L}_{\mathcal{P}_{\text{tgt}}}$ and stalled numerical limit optimization), then $\mathcal{F}_{\text{global}} = \emptyset$, and $\Delta^* \ge \max(V_{\min}^{\text{LB}} - V_{\min}^{\text{req}},\, W_{\text{match}}^{\text{req}} - W_{\text{match}}^{\text{UB}})$ provides a quantitative lower bound on the minimal feasible relaxation.*

---

### 2.3 Sensitivity-Based Structural Feasibility Cut

When the inner continuous optimizer stalls on topology $G$ at iterate $u^* \in [0, 1]^d$ with $\Phi(G, \Psi(u^*)) > 0$, let $J \in \mathbb{R}^{m \times d}$ be the local residual Jacobian $J_{i,k} = \frac{\partial r_i}{\partial u_k}(u^*)$, and let $\mathcal{A}(u^*) = \{ i : r_i(u^*) > -\delta_{\text{act}} \}$ be the set of violated or near-active constraints.

**Proposition 2 (Local Pareto Conflict / Feasibility Cut).**  
*If the linearized trust-region subproblem exhibits either:*
1. *(Farkas-type conflict) there exists $\lambda \in \mathbb{R}_{\ge 0}^{|\mathcal{A}|} \setminus \{0\}$ such that $\|J_{\mathcal{A}}^\top \lambda\|_\infty \le \epsilon$, or*
2. *(Pairwise opposing sensitivities) there exists a violated constraint $a$ ($r_a > 0$) and an active/violated constraint $b \in \mathcal{A}$ such that*
   $$\cos\big(\nabla_u r_a(u^*), \nabla_u r_b(u^*)\big) = \frac{\langle \nabla_u r_a, \nabla_u r_b \rangle}{\|\nabla_u r_a\|_2 \|\nabla_u r_b\|_2} < -\tau_{\text{cut}} \quad (\text{e.g., } \tau_{\text{cut}} = 0.5),$$
*then no infinitesimal perturbation $\delta u$ inside the current continuous parameterization can strictly reduce both $r_a$ and $r_b$ simultaneously. The tuple $\kappa(G) = \big(u^*, \mathcal{V}, \{(\text{metric}_a, \text{metric}_b, \cos)\}, J_{\mathcal{A}}\big)$ constitutes a **Structural Feasibility Cut** pruning topology class $G$ (under its current compensation/stack configuration) and triggering outer CEGIS escalation.*

---

## 3. Physics-Grounded Bi-Level CEGIS Architecture

```mermaid
flowchart TD
    Task["Task Prompt: Source Netlist, Rules R, Specs S, Target VDD"] --> Init["Phase 1: PDK Physics Grounding (pdk_manifold.py)"]
    Init -->|"Empirical LUT + Bounds"| Gate{"Phase 2: Topology-Locked & Reachability Gate"}
    Gate -->|"Rule-Locked + Bound Violated"| Cert["Verify Limit via Inner Solver -> Output INFEASIBLE + Delta* + x_best"]
    Gate -->|"Admissible Topology G_k"| TB["Phase 3: Autonomous Blind Testbench Synthesis (Self-TB)"]
    TB --> Param["Reparameterize Active Subspace u in [0,1]^d via gm/Id LUT"]
    Param --> TR["Phase 4: Inner Sensitivity Trust-Region Solver (sensitivity_tr.py)"]
    TR -->|"Update best_state.json (No-Harm)"| Check{"Phi(G_k, x*) == 0?"}
    Check -->|"Yes: All Specs + Saturation Met"| Done["Sync reply.txt & Optional 5-Corner Check -> FEASIBLE Output"]
    Check -->|"No: Stagnated / Feasibility Cut kappa(G_k)"| Esc{"Can Escalate Topology / Compensation in G_R?"}
    Esc -->|"Yes (Never Declare Infeasible on 1 Topology)"| NextG["CEGIS Escalation: G_k -> G_{k+1} (Reduce Stack / Upgrade Compensation)"]
    NextG --> TB
    Esc -->|"No (G_R Exhausted + Physical Bound Confirmed)"| Cert
```

### 3.1 Physical Manifold Reparameterization $\Psi_{\mathcal{P}_{\text{tgt}}}$

Rather than searching over poorly conditioned, multi-order-of-magnitude $(W, L)$ coordinates, the agent selects a compact active physical vector $u \in [0, 1]^d$ encoding:
- inversion level $(g_m / I_D)_k \in [5, 22]\,\text{V}^{-1}$ for key signal/bias branches,
- channel length $L_k \ge L_{\min}(\mathcal{P}_{\text{tgt}})$ (in log-scale),
- branch current ratios / tail current $I_{\text{tail}}$, and
- compensation network parameters $(C_c, R_z)$ where applicable.

Using the pre-characterized LUT $\mathcal{L}_{\mathcal{P}_{\text{tgt}}}$, `pdk_manifold.py lookup` maps each $((g_m/I_D)_k, L_k, I_{D,k})$ via $\Psi_{\mathcal{P}_{\text{tgt}}}$ to exact $(W_k, L_k, m_k)$ with $nf=1$, decoupling gain ($g_m r_o$), headroom ($V_{\text{dsat}}$), and speed ($g_m/C$) prior to numerical refinement.

### 3.2 Algorithm 1: Bi-Level CEGIS Outer Loop & Algorithm 2: Inner Sensitivity Trust-Region Solver

**Algorithm 1 (Outer CEGIS Controller — LLM Structural Reasoning)**
1. **Grounding**: Run `pdk_manifold.py characterize` once per $(V_{\text{DD}}, \text{corner})$ to construct $\mathcal{L}_{\mathcal{P}_{\text{tgt}}}$.
2. **Initial Candidate**: Check headroom bound (Definition 2). If $V_{\text{headroom}}(G_{\text{src}}) > V_{\text{DD}}$ and $\mathcal{R}$ allows topology change, immediately escalate $G_0 \neq G_{\text{src}}$; otherwise initialize $G_0 = G_{\text{src}}$ with $g_m/I_D$-derived sizes.
3. **Blind Verification Wrapper**: Construct an autonomous ngspice testbench from the prompt test conditions wrapped as `eval_design(params.json) -> metrics.json`.
4. **Inner Solve & No-Harm**: Invoke `sensitivity_tr.py` over active variables $u$; immediately sync `best_state` to `reply.txt` whenever $\Phi$ improves.
5. **Feasibility-Cut Escalation**:
   - If $\Phi = 0$: stop and emit final reply.
   - If stalled with Feasibility Cut $\kappa(G_k)$:
     - **Case A ($\mathcal{G}_{\mathcal{R}}$ allows redesign)**: Never declare `INFEASIBLE`. Apply a structural transformation guided by $\kappa(G_k)$ (e.g., gain–swing conflict in high-stack OTA $\to$ Folded-Cascode or Miller 2-Stage; `gm_dB` / `pm_deg` conflict $\to$ nulling resistor $R_z$ or cascode-Miller compensation; bias matching swing conflict $\to$ wide-swing cascode bias). Repeat from step 3.
     - **Case B ($\mathcal{G}_{\mathcal{R}}$ is topology-locked)**: Invoke `pdk_manifold.py bounds`, verify Theorem 1 physical certificate against numerical convergence limit, and emit `INFEASIBLE: <certificate>`, minimal relaxation $\Delta^*$, and $x_{\text{best}}$.

**Algorithm 2 (Inner Sensitivity Trust-Region Solver — `sensitivity_tr.py`)**
- Normalize symmetry-grouped active parameters $x \in [x_{\min}, x_{\max}] \leftrightarrow u \in [0, 1]^d$ (log-scale for positive variables, linear otherwise).
- Repeat for $k = 0, \dots, K_{\max}-1$ (default $K_{\max}=20$, within evaluation budget $B_{\text{eval}}$, default $45$):
  1. Compute residual vector $r(u_k)$ and penalty $\Phi(u_k) = \sum_i w_i \max(0, r_i(u_k))^2$; stop if $\Phi(u_k) = 0$.
  2. Estimate Jacobian $J_k \in \mathbb{R}^{m \times d}$ via parallelizable coordinate finite differences $u_k \pm \delta e_j$ (clipped to $[0, 1]^d$) at $k = 0$, every `refresh_every` accepted steps (default $5$), or when a Broyden step stalls; between refreshes, maintain $J_k$ with $\mathcal{O}(1)$ extra simulation cost via Broyden rank-1 updates (cutting sample complexity from $\mathcal{O}(K d)$ to $\mathcal{O}(d + K)$).
  3. Solve the exact **Hinge-Quadratic Trust-Region subproblem** via pure-`numpy` coordinate-wise safeguarded Newton/bisection, preserving already-satisfied margins ($r_i + J_i \delta u \le 0$ incurs zero gradient):
     $$\delta u^* = \arg\min_{\|\delta u\|_\infty \le \Delta_k,\, u_k + \delta u \in [0,1]^d} \frac{1}{2}\sum_{i=1}^m w_i \max\!\big(0,\, r_i(u_k) + J_i \delta u\big)^2 + \frac{\mu}{2}\|\delta u\|_2^2.$$
  4. Evaluate backtracking step sizes $\alpha \in \{1.0, 0.5, 0.25\}$; accept the first step reducing $\Phi$, apply the Broyden rank-1 update
     $$J_{k+1} = J_k + \frac{\big(\Delta r_k - J_k \delta u_k\big)\,\delta u_k^\top}{\|\delta u_k\|_2^2},$$
     update `best_state.json`, and adjust trust radius $\Delta_k$ (grow up to $0.5$ on $>25\%$ reduction, halve otherwise).
  5. If $\Delta_k < 0.02$ or relative improvement $< \epsilon_{\text{stag}}$ on a fresh Jacobian, halt and compute Feasibility Cut $\kappa(G)$ (violated constraints, top sensitivities, and opposing gradient pairs $\cos(\nabla r_a, \nabla r_b) < -0.5$).

---

## 4. Architecture-to-Theory Mapping & Zero-Leakage Ablation Design

| Mathematical Component | Plugin Artifact (`plugin_templates/analog-porting/`) | Ablation Variant (`scripts/build_ablation_plugins.py`) | Expected Scientific Effect |
|---|---|---|---|
| Empirical PDK Manifold $\Psi_{\mathcal{P}_{\text{tgt}}}$ & Reachability Bounds | `tools/pdk_manifold.py` + `SKILL.md` (`MODULE:pdk`) | `analog-porting-no-pdk` (physically removes `pdk_manifold.py` & `MODULE:pdk`) | Eliminates blind $(W,L)$ guessing; provides sound Theorem 1 bounds |
| Bi-Level CEGIS Escalation & Local-vs-Global Gate | `SKILL.md` (`MODULE:cegis`) | `analog-porting-no-cegis` (physically removes `MODULE:cegis`) | Eliminates topology-local `INFEASIBLE` false alarms; drives G2/G3 topology jumps |
| Sensitivity Trust-Region Solver & Feasibility Cuts | `tools/sensitivity_tr.py` + `SKILL.md` (`MODULE:sizing`) | `analog-porting-no-sizing` (physically removes `sensitivity_tr.py` & `MODULE:sizing`) | Compresses 100+ turn LLM manual tuning to 10–30 turns; solves multi-stage op-amp coupling |
| Full Framework (`Ours`) | All modules combined | `plugins/analog-porting/` | Joint improvement in Pass Rate, T4 Accuracy, Zero/Low False Alarms, and Token Efficiency |

All variants share identical `setting_sources=[]`, `tools` isolation, and `PreToolUse` read-only plugin sandboxing so that ablated components are **physically absent and unreachable** during evaluation.
