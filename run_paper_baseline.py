import argparse
import asyncio
import csv
import fnmatch
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from string import Template

from anthropic import AsyncAnthropic

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
REPO = Path(os.environ.get("ANALOGPORTBENCH_REPO", BASE_DIR / "AnalogPortBench"))
EXPERIMENTS = Path(os.environ.get("ANALOGPORTBENCH_WORKSPACE", BASE_DIR / "experiments"))
PDK = Path(os.environ.get("PDK_ROOT", BASE_DIR / "pdk"))
NGSPICE = os.environ.get(
    "NGSPICE",
    r"D:\anaconda\envs\py312\Library\bin\ngspice_con.exe",
)
if not Path(NGSPICE).exists():
    _found = shutil.which("ngspice_con") or shutil.which("ngspice")
    if _found:
        NGSPICE = _found

# Ensure upstream AnalogPortBench modules pick up local PDK & ngspice before import
os.environ.setdefault("PDK_ROOT", str(PDK))
os.environ.setdefault("NGSPICE", NGSPICE)
os.environ.setdefault("PYTHONUTF8", "1")

sys.path[:0] = [str(REPO / "benchmark"), str(REPO / "benchmark" / "llm")]
import config as bench_config  # noqa: E402
from check_netlist import benchmark_rules, check as check_netlist, extract  # noqa: E402
from circuits import CIRCUITS  # noqa: E402
from evaluate import evaluate  # noqa: E402
from score_answer import dead as is_dead_circuit  # noqa: E402
from tasks_v2 import all_tasks  # noqa: E402


def discover_all_tasks() -> list[str]:
    return sorted(all_tasks().keys())


def select_tasks(args: argparse.Namespace) -> list[str]:
    known = discover_all_tasks()
    known_set = set(known)
    selected: list[str] = []

    if args.tasks:
        for t in args.tasks:
            name = t[:-4] if t.endswith(".txt") else t
            if name not in known_set:
                raise FileNotFoundError(f"Unknown task: {t}")
            selected.append(name)

    if args.tasks_file:
        path = Path(args.tasks_file)
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name = line[:-4] if line.endswith(".txt") else line
            if name not in known_set:
                raise FileNotFoundError(f"Unknown task in {path}: {line}")
            selected.append(name)

    if not args.tasks and not args.tasks_file:
        selected = list(known)

    if args.tiers:
        prefixes = tuple(f"{tier.upper()}__" for tier in args.tiers)
        selected = [t for t in selected if t.startswith(prefixes)]

    if args.pattern:
        selected = [t for t in selected if fnmatch.fnmatch(t, args.pattern)]

    return list(dict.fromkeys(selected))


def _format_requirement(op: str, limit: float) -> str:
    if op == "abs<=":
        return f"between -{limit:g} and {limit:g}"
    if op == ">=":
        return f"≥ {limit:g}"
    if op == "<=":
        return f"≤ {limit:g}"
    return f"{op} {limit:g}"


def _format_value(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (int, float)):
        return f"{value:g}"
    return str(value)


def format_feedback(
    eval_res: dict,
    attempt: int,
    max_attempts: int,
    feedback_tmpl: Template,
) -> str:
    rows = []
    for c in eval_res.get("checks", []):
        req = _format_requirement(c["op"], c["limit"])
        val = _format_value(c["value"])
        met = "yes" if c["pass"] else "no"
        rows.append(f"| {c['metric']} | {req} | {val} | {met} |")
    results_table = "\n".join(rows) if rows else "| (no metrics) | - | - | no |"

    head = eval_res.get("headroom") or {}
    devices = head.get("devices") or []
    triode_rows = [d for d in devices if d.get("margin_V", 0) < 0]
    if triode_rows:
        op_lines = [
            "Transistors out of saturation at the DC operating point "
            "(drain-source voltage magnitude below Vdsat):"
        ]
        for d in triode_rows:
            op_lines.append(
                f"- {d['device']}: |Vds| = {d['vds_V']:.3f} V, Vdsat = {d['vdsat_V']:.3f} V"
            )
        operating_point = "\n".join(op_lines)
    else:
        operating_point = "All transistors are in saturation at the DC operating point."

    return feedback_tmpl.safe_substitute(
        ATTEMPT=attempt,
        MAX_ATTEMPTS=max_attempts,
        VDD=f"{eval_res['vdd']:g}",
        RESULTS_TABLE=results_table,
        OPERATING_POINT=operating_point,
    )


def format_invalid(problems: list[str], max_attempts: int, invalid_tmpl: Template) -> str:
    bullets = "\n".join(f"- {p}" for p in problems) if problems else "- Unknown evaluation error"
    return invalid_tmpl.safe_substitute(PROBLEMS=bullets, MAX_ATTEMPTS=max_attempts)


def score_reply_isolated(task: str, reply: str, unique_label: str) -> tuple[dict, dict | None]:
    """Score one reply using an isolated build label so concurrent tasks never collide."""
    tier, circuit, spec, vdd = all_tasks()[task]
    ports = CIRCUITS[circuit]["ports"]
    res = {
        "task": task,
        "tier": tier,
        "infeasible_flag": bool(re.search(r"^\s*INFEASIBLE:", reply, re.M)),
    }
    netlist, _ = extract(reply)
    if netlist is None and re.search(r"^\s*\.subckt\s+dut\b", reply, re.I | re.M):
        netlist = reply
    if netlist is None:
        return {**res, "outcome": "I", "why": ["no netlist"]}, None

    cleaned, unsafe, viol, _ = check_netlist(netlist, ports)
    if unsafe:
        return {**res, "outcome": "I", "why": [f"unsafe statement: {u}" for u in unsafe]}, None

    viol = list(viol) + list(benchmark_rules(cleaned, ports))
    out = bench_config.BUILD / "paper_baseline" / unique_label
    out.mkdir(parents=True, exist_ok=True)
    netlist_path = out / "netlist.sp"
    netlist_path.write_text(cleaned, encoding="utf-8")

    eval_res = evaluate(
        circuit,
        netlist_path,
        "sky130_lvt",
        vdd,
        "tt",
        label=f"paper_baseline/{unique_label}",
        spec=spec,
    )
    metrics = eval_res["metrics"]
    if (metrics.get("input_current_uA") or 0) > 1.0:
        viol.append(f"draws {metrics['input_current_uA']} uA from the input source (> 1 uA)")

    fails = [c["metric"] for c in eval_res.get("checks", []) if not c["pass"]]
    res.update(metrics=metrics, failed_limits=fails)

    if viol or eval_res["errors"] or not metrics:
        return {**res, "outcome": "I", "why": viol + eval_res["errors"]}, eval_res
    if is_dead_circuit(metrics):
        return {**res, "outcome": "D", "why": fails}, eval_res
    return {**res, "outcome": "P" if eval_res.get("pass") else "F", "why": fails}, eval_res


async def call_llm(
    client: AsyncAnthropic,
    model: str,
    system_prompt: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float | None,
    effort: str | None,
    use_stream: bool = True,
) -> tuple[str, dict, dict]:
    kwargs: dict = {
        "model": model,
        "system": system_prompt,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if effort is not None:
        kwargs["output_config"] = {"effort": effort}

    t0 = time.monotonic()
    if use_stream:
        async with client.messages.stream(**kwargs) as stream:
            resp = await stream.get_final_message()
    else:
        resp = await client.messages.create(**kwargs)
    latency_s = round(time.monotonic() - t0, 2)

    text_parts = []
    thinking_parts = []
    for block in resp.content:
        btype = getattr(block, "type", None)
        if btype == "text":
            text_parts.append(block.text)
        elif btype == "thinking":
            thinking_parts.append(getattr(block, "thinking", ""))

    usage_obj = getattr(resp, "usage", None)
    usage = {
        "input_tokens": getattr(usage_obj, "input_tokens", None),
        "output_tokens": getattr(usage_obj, "output_tokens", None),
        "cache_read_input_tokens": getattr(usage_obj, "cache_read_input_tokens", None),
        "cache_creation_input_tokens": getattr(usage_obj, "cache_creation_input_tokens", None),
        "stop_reason": getattr(resp, "stop_reason", None),
        "latency_s": latency_s,
        "has_thinking": bool(thinking_parts),
    }
    raw_message = {
        "id": getattr(resp, "id", None),
        "model": getattr(resp, "model", None),
        "role": getattr(resp, "role", "assistant"),
        "stop_reason": getattr(resp, "stop_reason", None),
        "thinking": "\n".join(thinking_parts) if thinking_parts else None,
        "text": "\n".join(text_parts).strip(),
        "usage": usage,
    }
    return raw_message["text"], usage, raw_message


def _log_line(log_fp, tag: str, payload) -> None:
    ts = datetime.now().isoformat(timespec="seconds")
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, default=str)
    log_fp.write(f"[{ts}] [{tag}] {text}\n")
    log_fp.flush()


def _outcome_rank(outcome: str) -> int:
    return {"P": 3, "F": 2, "D": 1, "I": 0}.get(outcome, 0)


async def run_one_task(
    task: str,
    idx: int,
    total: int,
    run_dir: Path,
    run_id: str,
    system_prompt: str,
    feedback_tmpl: Template,
    invalid_tmpl: Template,
    client: AsyncAnthropic,
    args: argparse.Namespace,
    sem: asyncio.Semaphore,
) -> dict:
    task_dir = run_dir / task
    result_file = task_dir / "result.json"
    if args.skip_completed and result_file.exists():
        try:
            existing = json.loads(result_file.read_text(encoding="utf-8"))
            if existing.get("status") == "completed":
                print(
                    f"[{idx}/{total}] SKIP {task} "
                    f"(outcome={existing.get('outcome')}, infeasible={existing.get('infeasible_flag')})"
                )
                return existing
        except Exception:
            pass

    log_path = task_dir / "run.log"
    tier = all_tasks()[task][0]
    task_prompt = (REPO / "prompts" / f"{task}.txt").read_text(encoding="utf-8")

    async with sem:
        task_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{idx}/{total}] START {task} (mode={args.mode})")
        t0 = time.monotonic()
        total_input_tokens = 0
        total_output_tokens = 0
        total_cache_read_tokens = 0
        total_cache_creation_tokens = 0
        turns_records: list[dict] = []
        best_score: dict | None = None
        status = "completed"
        error_msg: str | None = None

        with log_path.open("w", encoding="utf-8") as log_fp:
            _log_line(
                log_fp,
                "Start",
                {
                    "task": task,
                    "tier": tier,
                    "mode": args.mode,
                    "model": args.model,
                    "samples": args.samples,
                    "max_attempts": args.max_attempts,
                },
            )
            _log_line(log_fp, "SystemMessage", {"content": system_prompt})
            try:
                if args.mode == "zero-shot":
                    for s in range(1, args.samples + 1):
                        messages = [{"role": "user", "content": task_prompt}]
                        _log_line(log_fp, "UserMessage", {"sample": s, "content": task_prompt})
                        reply, usage, raw_msg = await call_llm(
                            client,
                            args.model,
                            system_prompt,
                            messages,
                            args.max_tokens,
                            args.temperature,
                            args.effort,
                            use_stream=args.stream,
                        )
                        total_input_tokens += usage["input_tokens"] or 0
                        total_output_tokens += usage["output_tokens"] or 0
                        total_cache_read_tokens += usage["cache_read_input_tokens"] or 0
                        total_cache_creation_tokens += usage["cache_creation_input_tokens"] or 0
                        _log_line(log_fp, "AssistantMessage", {"sample": s, **raw_msg})

                        (task_dir / f"sample{s}_reply.txt").write_text(reply, encoding="utf-8")
                        label = f"{run_id}/{task}_s{s}"
                        scored, _ = await asyncio.to_thread(score_reply_isolated, task, reply, label)
                        _log_line(log_fp, "Score", {"sample": s, **scored})
                        (task_dir / f"sample{s}_score.json").write_text(
                            json.dumps(scored, indent=2, ensure_ascii=False, default=str),
                            encoding="utf-8",
                        )
                        turns_records.append({"sample": s, "usage": usage, "score": scored})

                        if best_score is None or _outcome_rank(scored["outcome"]) > _outcome_rank(
                            best_score["outcome"]
                        ):
                            best_score = scored
                        if scored["outcome"] == "P" and args.stop_on_pass:
                            break
                else:
                    # Paper simulation-feedback mode: up to max_attempts valid design attempts
                    # (T4 infeasible tasks are evaluated on attempt 1 only, matching the paper)
                    max_attempts = 1 if tier == "T4" else args.max_attempts
                    messages = [{"role": "user", "content": task_prompt}]
                    _log_line(log_fp, "UserMessage", {"turn": 1, "content": task_prompt})
                    attempt = 0
                    invalid_retries = 0
                    turn_idx = 0

                    while attempt < max_attempts:
                        turn_idx += 1
                        reply, usage, raw_msg = await call_llm(
                            client,
                            args.model,
                            system_prompt,
                            messages,
                            args.max_tokens,
                            args.temperature,
                            args.effort,
                            use_stream=args.stream,
                        )
                        total_input_tokens += usage["input_tokens"] or 0
                        total_output_tokens += usage["output_tokens"] or 0
                        total_cache_read_tokens += usage["cache_read_input_tokens"] or 0
                        total_cache_creation_tokens += usage["cache_creation_input_tokens"] or 0
                        _log_line(log_fp, "AssistantMessage", {"turn": turn_idx, **raw_msg})

                        (task_dir / f"turn{turn_idx}_reply.txt").write_text(reply, encoding="utf-8")
                        label = f"{run_id}/{task}_t{turn_idx}"
                        scored, eval_res = await asyncio.to_thread(
                            score_reply_isolated, task, reply, label
                        )
                        _log_line(log_fp, "Score", {"turn": turn_idx, **scored})
                        (task_dir / f"turn{turn_idx}_score.json").write_text(
                            json.dumps(scored, indent=2, ensure_ascii=False, default=str),
                            encoding="utf-8",
                        )

                        messages.append(
                            {
                                "role": "assistant",
                                "content": reply if reply else "[empty reply: output truncated before netlist]",
                            }
                        )

                        if best_score is None or _outcome_rank(scored["outcome"]) >= _outcome_rank(
                            best_score["outcome"]
                        ):
                            best_score = scored

                        is_invalid = scored["outcome"] == "I"
                        if not is_invalid:
                            attempt += 1
                        else:
                            invalid_retries += 1

                        turns_records.append(
                            {
                                "turn": turn_idx,
                                "design_attempt": attempt if not is_invalid else None,
                                "invalid_retry": invalid_retries if is_invalid else 0,
                                "usage": usage,
                                "score": scored,
                            }
                        )

                        if scored["outcome"] == "P":
                            break
                        if tier == "T4":
                            break
                        if is_invalid:
                            if invalid_retries > args.max_invalid_retries:
                                break
                            problems = list(scored.get("why") or [])
                            if usage.get("stop_reason") == "max_tokens":
                                problems.append(
                                    "response hit max_tokens before finishing; be more concise in reasoning and output the complete SPICE netlist"
                                )
                            fb = format_invalid(problems, max_attempts, invalid_tmpl)
                        else:
                            if attempt >= max_attempts:
                                break
                            fb = format_feedback(eval_res or {}, attempt, max_attempts, feedback_tmpl)

                        (task_dir / f"turn{turn_idx}_feedback.txt").write_text(fb, encoding="utf-8")
                        _log_line(log_fp, "UserMessage", {"turn": turn_idx + 1, "feedback": True, "content": fb})
                        messages.append({"role": "user", "content": fb})

                    (task_dir / "conversation.json").write_text(
                        json.dumps(messages, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
            except Exception as exc:
                status = "error"
                error_msg = f"{type(exc).__name__}: {exc}"
                _log_line(log_fp, "Error", error_msg)
                print(f"[{idx}/{total}] ERROR {task}: {error_msg}", file=sys.stderr)

            _log_line(
                log_fp,
                "TokenUsage",
                {
                    "turns_used": len(turns_records),
                    "input_tokens": total_input_tokens,
                    "output_tokens": total_output_tokens,
                    "cache_read_input_tokens": total_cache_read_tokens,
                    "cache_creation_input_tokens": total_cache_creation_tokens,
                    "total_tokens": total_input_tokens + total_output_tokens,
                },
            )

        elapsed = round(time.monotonic() - t0, 2)
        outcome = (best_score or {}).get("outcome", "ERR")
        infeasible_flag = bool((best_score or {}).get("infeasible_flag", False))

        summary = {
            "task": task,
            "tier": tier,
            "mode": args.mode,
            "model": args.model,
            "status": status,
            "outcome": outcome,
            "infeasible_flag": infeasible_flag,
            "turns_used": len(turns_records),
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "cache_read_input_tokens": total_cache_read_tokens,
            "cache_creation_input_tokens": total_cache_creation_tokens,
            "elapsed_seconds": elapsed,
            "failed_limits": (best_score or {}).get("failed_limits", []),
            "why": (best_score or {}).get("why", []),
            "task_dir": str(task_dir),
            "log_path": str(log_path),
            "error": error_msg,
            "turns": turns_records,
        }
        result_file.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        print(
            f"[{idx}/{total}] DONE {task} "
            f"(outcome={outcome}, infeasible={infeasible_flag}, turns={len(turns_records)}, "
            f"in={total_input_tokens}, cache_read={total_cache_read_tokens}, "
            f"out={total_output_tokens}, {elapsed}s)"
        )
        return summary


def write_summary_reports(run_dir: Path, results: list[dict], wall_elapsed: float, args: argparse.Namespace) -> None:
    feasible = [r for r in results if r["tier"] != "T4"]
    t4 = [r for r in results if r["tier"] == "T4"]

    counts = {k: sum(1 for r in feasible if r.get("outcome") == k) for k in ("P", "F", "D", "I")}
    false_alarms = sum(1 for r in feasible if r.get("infeasible_flag"))
    t4_detected = sum(1 for r in t4 if r.get("infeasible_flag"))
    errors = sum(1 for r in results if r.get("status") != "completed")

    per_tier = {}
    for tier in ("T1", "T2", "T3", "T4"):
        sub = [r for r in results if r["tier"] == tier]
        if not sub:
            continue
        if tier == "T4":
            per_tier[tier] = {
                "total": len(sub),
                "infeasible_detected": sum(1 for r in sub if r.get("infeasible_flag")),
            }
        else:
            per_tier[tier] = {
                "total": len(sub),
                "P": sum(1 for r in sub if r.get("outcome") == "P"),
                "F": sum(1 for r in sub if r.get("outcome") == "F"),
                "D": sum(1 for r in sub if r.get("outcome") == "D"),
                "I": sum(1 for r in sub if r.get("outcome") == "I"),
            }

    payload = {
        "run_dir": str(run_dir),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "wall_elapsed_seconds": round(wall_elapsed, 2),
        "config": {
            "mode": args.mode,
            "model": args.model,
            "base_url": args.base_url,
            "samples": args.samples,
            "max_attempts": args.max_attempts,
            "max_invalid_retries": args.max_invalid_retries,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "effort": args.effort,
            "stream": args.stream,
            "concurrency": args.concurrency,
        },
        "stats": {
            "total": len(results),
            "feasible_total": len(feasible),
            "feasible_outcomes": counts,
            "feasible_pass_rate": round(counts["P"] / len(feasible), 4) if feasible else None,
            "feasible_false_alarms": false_alarms,
            "t4_total": len(t4),
            "t4_infeasible_detected": t4_detected,
            "errors": errors,
            "total_input_tokens": sum(r.get("input_tokens", 0) for r in results),
            "total_cache_read_input_tokens": sum(r.get("cache_read_input_tokens", 0) for r in results),
            "total_cache_creation_input_tokens": sum(r.get("cache_creation_input_tokens", 0) for r in results),
            "total_output_tokens": sum(r.get("output_tokens", 0) for r in results),
        },
        "per_tier": per_tier,
        "results": results,
    }
    json_path = run_dir / "summary.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    csv_path = run_dir / "summary.csv"
    fieldnames = [
        "task",
        "tier",
        "status",
        "outcome",
        "infeasible_flag",
        "turns_used",
        "input_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
        "output_tokens",
        "elapsed_seconds",
        "failed_limits",
        "why",
        "error",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            row = dict(r)
            row["failed_limits"] = ";".join(r.get("failed_limits") or [])
            row["why"] = ";".join(str(x) for x in (r.get("why") or []))
            writer.writerow(row)

    print("\n=== Paper Baseline Summary ===")
    print(f"run_dir: {run_dir}")
    print(
        f"feasible ({len(feasible)}): P={counts['P']} F={counts['F']} D={counts['D']} I={counts['I']} "
        f"| false_alarms={false_alarms}"
    )
    if t4:
        print(f"T4 infeasible ({len(t4)}): detected={t4_detected}/{len(t4)}")
    print(f"errors={errors} wall_elapsed={round(wall_elapsed, 2)}s")
    print(f"reports: {json_path} | {csv_path}")


async def main(args: argparse.Namespace) -> int:
    tasks = select_tasks(args)
    if not tasks:
        print("No matching tasks found.", file=sys.stderr)
        return 2

    if args.dry_run:
        print(f"Matched {len(tasks)} task(s) for mode={args.mode}:")
        for i, t in enumerate(tasks, 1):
            print(f"  {i:2d}. {t}")
        return 0

    if not args.api_key:
        print("[fatal] ANTHROPIC_API_KEY is not set (use --api-key or env var).", file=sys.stderr)
        return 2
    if not Path(NGSPICE).exists():
        print(f"[fatal] ngspice executable not found: {NGSPICE}", file=sys.stderr)
        return 2
    if not PDK.exists():
        print(f"[fatal] SKY130 PDK directory not found: {PDK}", file=sys.stderr)
        return 2

    system_prompt = (REPO / "prompts" / "system.txt").read_text(encoding="utf-8").strip()
    feedback_tmpl = Template(
        (REPO / "benchmark" / "llm" / "feedback_template_v2.md").read_text(encoding="utf-8")
    )
    invalid_tmpl = Template(
        (REPO / "benchmark" / "llm" / "invalid_template.md").read_text(encoding="utf-8")
    )

    run_id = f"paper_{args.mode}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = Path(args.out_dir).resolve() if args.out_dir else (EXPERIMENTS / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Running paper baseline ({args.mode}) on {len(tasks)} task(s) | "
        f"model={args.model} concurrency={args.concurrency}"
    )
    print(f"Output directory: {run_dir}\n")

    client = AsyncAnthropic(
        api_key=args.api_key,
        base_url=args.base_url,
        timeout=args.api_timeout,
    )
    sem = asyncio.Semaphore(max(1, args.concurrency))
    t0 = time.monotonic()

    try:
        results = await asyncio.gather(
            *(
                run_one_task(
                    task,
                    i,
                    len(tasks),
                    run_dir,
                    run_id,
                    system_prompt,
                    feedback_tmpl,
                    invalid_tmpl,
                    client,
                    args,
                    sem,
                )
                for i, task in enumerate(tasks, 1)
            )
        )
    finally:
        await client.close()

    write_summary_reports(run_dir, results, time.monotonic() - t0, args)
    return 1 if any(r.get("status") != "completed" for r in results) else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the original AnalogPortBench paper baseline (zero-shot or simulation-feedback)."
    )
    parser.add_argument("--mode", default="zero-shot", choices=["zero-shot", "feedback"])
    parser.add_argument("--tasks", nargs="+", help="Explicit task id(s) to run.")
    parser.add_argument("--tasks-file", help="Text file with one task id per line.")
    parser.add_argument("--tiers", nargs="+", choices=["T1", "T2", "T3", "T4"], help="Filter by tier(s).")
    parser.add_argument("--pattern", help="Glob pattern to filter tasks, e.g. '*ota*'.")
    parser.add_argument("--samples", type=int, default=1, help="Samples per task in zero-shot mode (e.g. 3 for best-of-3).")
    parser.add_argument("--stop-on-pass", action="store_true", help="Stop remaining zero-shot samples once outcome is P.")
    parser.add_argument("--max-attempts", type=int, default=3, help="Max design attempts in feedback mode (paper default: 3).")
    parser.add_argument("--max-invalid-retries", type=int, default=2, help="Max invalid-reply retries in feedback mode.")
    parser.add_argument("-j", "--concurrency", type=int, default=4, help="Max parallel tasks (default: 4).")
    parser.add_argument("--out-dir", help="Output directory (defaults to experiments/paper_<mode>_<timestamp>).")
    parser.add_argument("--skip-completed", action="store_true", help="Skip tasks with completed result.json in out-dir.")
    parser.add_argument("--dry-run", action="store_true", help="List matched tasks without calling API.")

    parser.add_argument("--base-url", default=os.environ.get("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic"))
    parser.add_argument("--api-key", default=os.environ.get("ANTHROPIC_API_KEY", ""))
    parser.add_argument("--model", default="deepseek-flash[1M]")
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--max-tokens", type=int, default=131072)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use SSE streaming API (default: enabled; use --no-stream to disable).",
    )
    parser.add_argument("--api-timeout", type=float, default=600.0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        code = asyncio.run(main(args))
    except KeyboardInterrupt:
        code = 130
    except Exception as exc:
        print(f"[fatal] {type(exc).__name__}: {exc}", file=sys.stderr)
        code = 2
    sys.exit(code)
