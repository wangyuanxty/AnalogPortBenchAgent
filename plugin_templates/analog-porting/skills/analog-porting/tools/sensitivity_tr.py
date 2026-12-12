#!/usr/bin/env python3
"""Circuit-agnostic Sensitivity Trust-Region optimizer with Feasibility-Cut diagnostics.

Given a JSON config specifying:
  - eval_cmd: command invoked as `<eval_cmd> <params_json> <metrics_json>`
  - variables: [{"name", "init", "min", "max", "scale": "log"|"linear"}]
  - specs: [{"metric", "op": ">="|"<="|"abs<=", "limit", "weight": 1.0, "hard": false}]

Performs normalized trust-region Gauss-Newton optimization (pure-numpy box-constrained solver)
with finite-difference local Jacobians, maintains a strict No-Harm `best_state.json`,
and emits a `feasibility_cut` diagnostic (including Pareto gradient conflicts) whenever
optimization stalls without satisfying all constraints.
"""
import argparse
import json
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

FAIL_PENALTY = 1e6


def _norm_scale(var: dict) -> str:
    scale = str(var.get("scale", "")).lower()
    if scale in ("log", "linear"):
        return scale
    return "log" if float(var["min"]) > 0 else "linear"


def to_unit(x: np.ndarray, variables: list[dict]) -> np.ndarray:
    u = np.zeros(len(variables), dtype=float)
    for i, v in enumerate(variables):
        lo, hi = float(v["min"]), float(v["max"])
        if hi <= lo:
            u[i] = 0.5
            continue
        val = float(np.clip(x[i], lo, hi))
        if _norm_scale(v) == "log":
            u[i] = (np.log(val) - np.log(lo)) / (np.log(hi) - np.log(lo))
        else:
            u[i] = (val - lo) / (hi - lo)
    return np.clip(u, 0.0, 1.0)


def from_unit(u: np.ndarray, variables: list[dict]) -> dict[str, float]:
    out: dict[str, float] = {}
    u_clipped = np.clip(u, 0.0, 1.0)
    for i, v in enumerate(variables):
        lo, hi = float(v["min"]), float(v["max"])
        if hi <= lo:
            val = lo
        elif _norm_scale(v) == "log":
            val = float(np.exp(np.log(lo) + u_clipped[i] * (np.log(hi) - np.log(lo))))
        else:
            val = float(lo + u_clipped[i] * (hi - lo))
        if v.get("integer"):
            val = int(round(val))
        else:
            val = round(val, 6)
        out[str(v["name"])] = val
    return out


def compute_residuals(metrics: dict, specs: list[dict]) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Return (residuals, weights, scalar_phi, all_passed).

    residual > 0 means violated; residual <= 0 means satisfied (negative = margin).
    """
    m = len(specs)
    res = np.zeros(m, dtype=float)
    weights = np.ones(m, dtype=float)
    passed = True

    for i, sp in enumerate(specs):
        name = sp["metric"]
        op = sp["op"]
        limit = float(sp["limit"])
        w = float(sp.get("weight", 1.0))
        if sp.get("hard") and "weight" not in sp:
            w = 10.0
        weights[i] = max(w, 1e-6)

        raw = metrics.get(name)
        if raw is None or not isinstance(raw, (int, float)) or not np.isfinite(float(raw)):
            res[i] = 10.0
            passed = False
            continue

        val = float(raw)
        denom = max(abs(limit), 1.0 if abs(limit) < 1e-9 else abs(limit), 1e-12)
        if op == ">=":
            r = (limit - val) / denom
        elif op == "<=":
            r = (val - limit) / denom
        elif op == "abs<=":
            r = (abs(val) - limit) / denom
        else:
            raise ValueError(f"Unsupported spec operator: {op!r}")

        res[i] = float(r)
        if r > 0.0:
            passed = False

    phi = float(np.sum(weights * np.square(np.maximum(0.0, res))))
    return res, weights, phi, passed


class Evaluator:
    def __init__(self, config: dict, work_root: Path, best_state_path: Path):
        self.config = config
        self.variables = config["variables"]
        self.specs = config["specs"]
        self.timeout_s = float(config.get("eval_timeout_s", 90.0))
        self.cwd = str(Path(config["cwd"]).resolve()) if config.get("cwd") else str(work_root)
        raw_cmd = config["eval_cmd"]
        if isinstance(raw_cmd, str):
            self.base_cmd = shlex.split(raw_cmd, posix=(sys.platform != "win32"))
        else:
            self.base_cmd = [str(x) for x in raw_cmd]
        self.tmp_dir = work_root / "_tr_eval_tmp"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.best_state_path = best_state_path
        self.eval_count = 0
        self.history: list[dict] = []
        self.best: dict | None = None
        self.cache: dict[tuple, dict] = {}
        self._lock = threading.Lock()

    def _update_best(self, entry: dict) -> None:
        if entry["error"] is not None:
            return
        if self.best is None:
            is_better = True
        else:
            # Prefer passed > smaller phi > smaller max residual
            cur_key = (0 if entry["passed"] else 1, round(entry["phi"], 12), entry["max_residual"])
            best_key = (0 if self.best["passed"] else 1, round(self.best["phi"], 12), self.best["max_residual"])
            is_better = cur_key < best_key
        if is_better:
            self.best = dict(entry)
            self.best_state_path.parent.mkdir(parents=True, exist_ok=True)
            self.best_state_path.write_text(
                json.dumps(self.best, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    def evaluate(self, u: np.ndarray) -> dict:
        params = from_unit(u, self.variables)
        cache_key = tuple((k, params[k]) for k in sorted(params))
        with self._lock:
            if cache_key in self.cache:
                return self.cache[cache_key]
            self.eval_count += 1
            idx = self.eval_count

        p_file = self.tmp_dir / f"params_{idx}.json"
        m_file = self.tmp_dir / f"metrics_{idx}.json"
        p_file.write_text(json.dumps(params, indent=2), encoding="utf-8")
        if m_file.exists():
            m_file.unlink()

        cmd = self.base_cmd + [str(p_file), str(m_file)]
        err_msg: str | None = None
        metrics: dict = {}

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=self.cwd,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
            if proc.returncode != 0:
                err_msg = f"eval_cmd failed (rc={proc.returncode}): {proc.stderr.strip()[:300]}"
            elif not m_file.exists():
                err_msg = "eval_cmd exited 0 without writing metrics json"
            else:
                metrics = json.loads(m_file.read_text(encoding="utf-8"))
                if isinstance(metrics, dict) and metrics.get("error"):
                    err_msg = str(metrics["error"])
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
        elapsed = round(time.monotonic() - t0, 3)

        if err_msg is not None:
            res = np.full(len(self.specs), 10.0, dtype=float)
            weights = np.ones(len(self.specs), dtype=float)
            phi = FAIL_PENALTY
            passed = False
        else:
            res, weights, phi, passed = compute_residuals(metrics, self.specs)

        entry = {
            "eval_id": idx,
            "u": [round(float(v), 6) for v in np.clip(u, 0.0, 1.0)],
            "params": params,
            "metrics": metrics,
            "residuals": [round(float(r), 6) for r in res],
            "weights": [float(w) for w in weights],
            "phi": round(float(phi), 8),
            "max_residual": round(float(np.max(res)) if len(res) else 0.0, 6),
            "passed": bool(passed),
            "elapsed_s": elapsed,
            "error": err_msg,
        }
        with self._lock:
            self.history.append(entry)
            self._update_best(entry)
            self.cache[cache_key] = entry
        return entry

    def evaluate_batch(self, u_list: list[np.ndarray], workers: int = 1) -> list[dict]:
        if workers <= 1 or len(u_list) <= 1:
            return [self.evaluate(u) for u in u_list]
        with ThreadPoolExecutor(max_workers=min(workers, len(u_list))) as pool:
            return list(pool.map(self.evaluate, u_list))


def build_feasibility_cut(
    best_entry: dict,
    jacobian: np.ndarray | None,
    variables: list[dict],
    specs: list[dict],
    status: str,
) -> dict:
    res = np.asarray(best_entry["residuals"], dtype=float)
    metrics = best_entry["metrics"]
    var_names = [str(v["name"]) for v in variables]

    violated = []
    for i, sp in enumerate(specs):
        if res[i] > 0:
            item = {
                "metric": sp["metric"],
                "op": sp["op"],
                "limit": sp["limit"],
                "measured": metrics.get(sp["metric"]),
                "normalized_residual": round(float(res[i]), 4),
            }
            if jacobian is not None and i < jacobian.shape[0]:
                row = jacobian[i]
                top_idx = np.argsort(-np.abs(row))[:3]
                item["top_sensitivities"] = [
                    {"var": var_names[j], "d_res_du": round(float(row[j]), 4)}
                    for j in top_idx
                    if abs(row[j]) > 1e-6
                ]
            violated.append(item)

    jacobian_summary = {}
    pareto_conflicts = []
    if jacobian is not None and jacobian.shape[0] == len(specs):
        for i, sp in enumerate(specs):
            jacobian_summary[sp["metric"]] = {
                var_names[j]: round(float(jacobian[i, j]), 4) for j in range(len(var_names))
            }

        # Identify pairs where one metric is violated and another is violated or tight (r > -0.10)
        # and their residual gradients strongly oppose each other (cos < -0.5).
        active_idx = [i for i in range(len(specs)) if res[i] > -0.10]
        for a_pos in range(len(active_idx)):
            for b_pos in range(a_pos + 1, len(active_idx)):
                ia, ib = active_idx[a_pos], active_idx[b_pos]
                if res[ia] <= 0 and res[ib] <= 0:
                    continue
                ga, gb = jacobian[ia], jacobian[ib]
                na, nb = float(np.linalg.norm(ga)), float(np.linalg.norm(gb))
                if na < 1e-8 or nb < 1e-8:
                    continue
                cos_sim = float(np.dot(ga, gb) / (na * nb))
                if cos_sim < -0.5:
                    pareto_conflicts.append(
                        {
                            "metric_a": specs[ia]["metric"],
                            "residual_a": round(float(res[ia]), 4),
                            "metric_b": specs[ib]["metric"],
                            "residual_b": round(float(res[ib]), 4),
                            "gradient_cosine": round(cos_sim, 4),
                        }
                    )

    return {
        "status": status,
        "best_phi": best_entry["phi"],
        "violated_metrics": violated,
        "pareto_conflicts": pareto_conflicts,
        "jacobian_summary": jacobian_summary,
    }


def _solve_hinge_tr(
    res: np.ndarray,
    weights: np.ndarray,
    J: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    mu: float = 0.05,
    max_sweeps: int = 40,
    tol: float = 1e-7,
) -> np.ndarray:
    """Solve exact Hinge-Quadratic Trust-Region subproblem using pure numpy.

    Minimizes 0.5 * sum_i w_i * max(0, r_i + J_i @ du)^2 + 0.5 * mu * ||du||_2^2
    subject to lb <= du <= ub via coordinate-wise safeguarded Newton/bisection.
    """
    d = len(lb)
    x = np.clip(np.zeros(d, dtype=float), lb, ub)
    lin = np.asarray(res, dtype=float).copy() + J @ x

    for _ in range(max_sweeps):
        max_delta = 0.0
        for j in range(d):
            lo = float(lb[j])
            hi = float(ub[j])
            if hi <= lo + 1e-12:
                t_opt = lo
            else:
                a = J[:, j]
                c = lin - a * float(x[j])

                def _deriv_hess(t: float) -> tuple[float, float]:
                    pred = c + a * t
                    mask = pred > 0.0
                    grad = float(np.sum(weights[mask] * a[mask] * pred[mask])) + mu * t
                    hess = float(np.sum(weights[mask] * np.square(a[mask]))) + mu
                    return grad, hess

                g_lo, _ = _deriv_hess(lo)
                if g_lo >= 0.0:
                    t_opt = lo
                else:
                    g_hi, _ = _deriv_hess(hi)
                    if g_hi <= 0.0:
                        t_opt = hi
                    else:
                        a_lo, b_hi = lo, hi
                        t = float(np.clip(x[j], lo, hi))
                        for _inner in range(25):
                            g, h = _deriv_hess(t)
                            if abs(g) <= 1e-10:
                                break
                            if g < 0.0:
                                a_lo = t
                            else:
                                b_hi = t
                            if b_hi - a_lo <= 1e-11:
                                break
                            t_new = t - g / max(h, mu)
                            if a_lo < t_new < b_hi:
                                t = t_new
                            else:
                                t = 0.5 * (a_lo + b_hi)
                        t_opt = float(np.clip(t, lo, hi))

            diff = t_opt - float(x[j])
            if diff != 0.0:
                lin += J[:, j] * diff
                x[j] = t_opt
                if abs(diff) > max_delta:
                    max_delta = abs(diff)
        if max_delta < tol:
            break
    return x


def optimize(
    config: dict,
    best_state_path: Path,
    report_path: Path,
    workers_override: int | None = None,
) -> dict:
    variables = config["variables"]
    specs = config["specs"]
    max_evals = int(config.get("max_evals", 45))
    max_iters = int(config.get("max_iters", 20))
    refresh_every = max(1, int(config.get("refresh_every", 5)))
    workers = max(1, int(workers_override if workers_override is not None else config.get("workers", 1)))
    radius = float(config.get("init_radius", 0.25))
    fd_step = float(config.get("fd_step", 0.05))
    stag_tol = float(config.get("stagnation_tol", 1e-3))

    evaluator = Evaluator(config, report_path.resolve().parent, best_state_path)
    x0 = np.array([float(v["init"]) for v in variables], dtype=float)
    u_cur = to_unit(x0, variables)

    cur_entry = evaluator.evaluate(u_cur)
    last_jacobian: np.ndarray | None = None
    J: np.ndarray | None = None
    need_fd = True
    J_is_fresh = False
    steps_since_fd = 0
    jacobian_evals = 0
    broyden_updates = 0
    status = "converged" if cur_entry["passed"] else "improving"

    for _it in range(max_iters):
        if cur_entry["passed"] or evaluator.eval_count >= max_evals:
            break
        if cur_entry["error"] is not None:
            status = "eval_error"
            break

        d = len(variables)
        m = len(specs)
        res_cur = np.asarray(cur_entry["residuals"], dtype=float)
        weights = np.asarray(cur_entry["weights"], dtype=float)

        if need_fd or J is None or steps_since_fd >= refresh_every:
            remaining = max_evals - evaluator.eval_count
            if remaining <= 0:
                break
            fd_tasks: list[tuple[int, float, np.ndarray]] = []
            for j in range(d):
                if len(fd_tasks) >= remaining:
                    break
                step = fd_step if u_cur[j] + fd_step <= 1.0 else -fd_step
                u_pert = u_cur.copy()
                u_pert[j] = float(np.clip(u_cur[j] + step, 0.0, 1.0))
                actual_step = float(u_pert[j] - u_cur[j])
                if abs(actual_step) < 1e-8:
                    continue
                fd_tasks.append((j, actual_step, u_pert))

            if not fd_tasks:
                status = "stagnated"
                break

            pert_entries = evaluator.evaluate_batch([t[2] for t in fd_tasks], workers=workers)
            J_new = np.zeros((m, d), dtype=float)
            valid_cols = 0
            for (j, actual_step, _u_pert), pert_entry in zip(fd_tasks, pert_entries):
                if pert_entry["error"] is None:
                    res_pert = np.asarray(pert_entry["residuals"], dtype=float)
                    J_new[:, j] = (res_pert - res_cur) / actual_step
                    valid_cols += 1
                if pert_entry["passed"] and not cur_entry["passed"]:
                    cur_entry = pert_entry
                    u_cur = np.asarray(pert_entry["u"], dtype=float)
                    status = "converged"

            if valid_cols > 0:
                J = J_new
                last_jacobian = J
                jacobian_evals += 1
                need_fd = False
                J_is_fresh = True
                steps_since_fd = 0

            if cur_entry["passed"] or evaluator.eval_count >= max_evals:
                break
            if valid_cols == 0:
                status = "stagnated"
                break

        lb = np.maximum(-radius, -u_cur)
        ub = np.minimum(radius, 1.0 - u_cur)
        ub = np.maximum(ub, lb + 1e-9)

        step_dir = _solve_hinge_tr(res_cur, weights, J, lb, ub, mu=0.05)
        if float(np.linalg.norm(step_dir, ord=np.inf)) < 1e-6:
            if not J_is_fresh and evaluator.eval_count < max_evals:
                need_fd = True
                continue
            status = "stagnated"
            break

        accepted = False
        best_phi_before = cur_entry["phi"]
        for alpha in (1.0, 0.5, 0.25):
            if evaluator.eval_count >= max_evals:
                break
            u_cand = np.clip(u_cur + alpha * step_dir, 0.0, 1.0)
            cand_entry = evaluator.evaluate(u_cand)
            if cand_entry["error"] is None and (
                cand_entry["passed"] or cand_entry["phi"] < best_phi_before * (1.0 - stag_tol)
            ):
                reduction = best_phi_before - cand_entry["phi"]
                u_next = np.asarray(cand_entry["u"], dtype=float)
                du = u_next - u_cur
                dr = np.asarray(cand_entry["residuals"], dtype=float) - res_cur
                du_norm2 = float(np.dot(du, du))
                if du_norm2 > 1e-14:
                    J = J + np.outer(dr - J @ du, du) / du_norm2
                    last_jacobian = J
                    broyden_updates += 1

                u_cur = u_next
                cur_entry = cand_entry
                accepted = True
                J_is_fresh = False
                steps_since_fd += 1
                if cand_entry["passed"]:
                    status = "converged"
                elif best_phi_before > 0 and reduction / best_phi_before > 0.25 and alpha == 1.0:
                    radius = min(0.5, radius * 1.5)
                break

        if cur_entry["passed"]:
            break
        if not accepted:
            if not J_is_fresh and evaluator.eval_count < max_evals:
                need_fd = True
                continue
            radius *= 0.5
            need_fd = False
            if radius < 0.02:
                status = "stagnated"
                break

    best_entry = evaluator.best or cur_entry
    if best_entry["passed"]:
        status = "converged"
    elif status == "improving":
        status = "stagnated" if radius < 0.05 else "budget_exhausted"

    feasibility_cut = build_feasibility_cut(best_entry, last_jacobian, variables, specs, status)
    report = {
        "status": status,
        "passed": bool(best_entry["passed"]),
        "eval_count": evaluator.eval_count,
        "jacobian_evals": jacobian_evals,
        "broyden_updates": broyden_updates,
        "best_phi": best_entry["phi"],
        "best_params": best_entry["params"],
        "best_metrics": best_entry["metrics"],
        "best_residuals": best_entry["residuals"],
        "best_state_file": str(best_state_path.resolve()),
        "feasibility_cut": feasibility_cut,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Sensitivity Trust-Region Optimizer with Feasibility Cuts.")
    parser.add_argument("--config", required=True, help="Path to optimization config JSON.")
    parser.add_argument("--out", default="opt_report.json", help="Output report JSON path.")
    parser.add_argument("--best-state", default="best_state.json", help="No-Harm best state JSON path.")
    parser.add_argument("--workers", type=int, default=None, help="Parallel finite-difference evaluation workers.")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    report = optimize(cfg, Path(args.best_state), Path(args.out), workers_override=args.workers)
    print(
        json.dumps(
            {
                "status": report["status"],
                "passed": report["passed"],
                "eval_count": report["eval_count"],
                "jacobian_evals": report["jacobian_evals"],
                "broyden_updates": report["broyden_updates"],
                "best_phi": report["best_phi"],
                "best_params": report["best_params"],
                "violated_metrics": report["feasibility_cut"]["violated_metrics"],
                "pareto_conflicts": report["feasibility_cut"]["pareto_conflicts"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
