import argparse
import asyncio
import csv
import fnmatch
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from run_claude_agent_sdk import load_session_id

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
RUNNER_SCRIPT = BASE_DIR / "run_claude_agent_sdk.py"
REPO = Path(os.environ.get("ANALOGPORTBENCH_REPO", BASE_DIR / "AnalogPortBench"))
WORKSPACE = Path(os.environ.get("ANALOGPORTBENCH_WORKSPACE", BASE_DIR / "experiments"))


def discover_all_tasks() -> list[str]:
    prompts_dir = REPO / "prompts"
    if not prompts_dir.exists():
        raise FileNotFoundError(f"Prompts directory not found: {prompts_dir}")
    return sorted(p.stem for p in prompts_dir.glob("*.txt") if p.stem != "system")


def select_tasks(args: argparse.Namespace) -> list[str]:
    all_tasks = discover_all_tasks()
    all_set = set(all_tasks)
    selected: list[str] = []

    if args.tasks:
        for t in args.tasks:
            name = t[:-4] if t.endswith(".txt") else t
            if name not in all_set:
                raise FileNotFoundError(f"Unknown task: {t}")
            selected.append(name)

    if args.tasks_file:
        path = Path(args.tasks_file)
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name = line[:-4] if line.endswith(".txt") else line
            if name not in all_set:
                raise FileNotFoundError(f"Unknown task in {path}: {line}")
            selected.append(name)

    if not args.tasks and not args.tasks_file:
        selected = list(all_tasks)

    if args.tiers:
        prefixes = tuple(f"{tier.upper()}__" for tier in args.tiers)
        selected = [t for t in selected if t.startswith(prefixes)]

    if args.pattern:
        selected = [t for t in selected if fnmatch.fnmatch(t, args.pattern)]

    # Preserve order while deduplicating
    return list(dict.fromkeys(selected))


def find_existing_completed(batch_dir: Path, task: str) -> dict | None:
    candidates = sorted(batch_dir.glob(f"{task}_*/summary.json"), reverse=True)
    for summary_file in candidates:
        try:
            data = json.loads(summary_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data.get("status") == "completed" and data.get("reply_exists"):
            data["workdir"] = str(summary_file.parent)
            data["exit_code"] = 0
            data["skipped"] = True
            return data
    return None


def find_latest_resumable_workdir(batch_dir: Path, task: str) -> Path | None:
    """Return the latest incomplete task directory in batch_dir that has a saved session ID."""
    candidates = sorted(
        (p for p in batch_dir.glob(f"{task}_*") if p.is_dir()),
        reverse=True,
    )
    for workdir in candidates:
        summary_file = workdir / "summary.json"
        if summary_file.exists():
            try:
                data = json.loads(summary_file.read_text(encoding="utf-8"))
                if data.get("status") == "completed" and data.get("reply_exists"):
                    continue
            except Exception:
                pass
        if load_session_id(workdir):
            return workdir
    return None


def find_latest_summary(batch_dir: Path, task: str, started_after: float) -> tuple[dict | None, Path | None]:
    candidates = sorted(batch_dir.glob(f"{task}_*/summary.json"), reverse=True)
    for summary_file in candidates:
        try:
            if summary_file.stat().st_mtime + 2.0 < started_after:
                continue
            data = json.loads(summary_file.read_text(encoding="utf-8"))
            return data, summary_file.parent
        except Exception:
            continue
    return None, None


async def run_one_task(
    task: str,
    idx: int,
    total: int,
    batch_dir: Path,
    args: argparse.Namespace,
    sem: asyncio.Semaphore,
    active_procs: set[asyncio.subprocess.Process],
) -> dict:
    if args.skip_completed:
        existing = find_existing_completed(batch_dir, task)
        if existing is not None:
            print(f"[{idx}/{total}] SKIP {task} (already completed at {existing['workdir']})")
            return existing

    runner_logs_dir = batch_dir / "_runner_logs"
    runner_logs_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["ANALOGPORTBENCH_WORKSPACE"] = str(batch_dir)

    base_cmd = [
        sys.executable,
        str(RUNNER_SCRIPT),
        task,
        "--model",
        args.model,
        "--effort",
        args.effort,
        "--max-turns",
        str(args.max_turns),
        "--max-seconds",
        str(args.max_seconds),
        "--max-command-ms",
        str(args.max_command_ms),
    ]
    if args.skill_plugin:
        base_cmd.extend(["--skill-plugin", str(Path(args.skill_plugin).resolve())])

    max_attempts = 1 + max(0, args.retries)
    last_record: dict = {}

    async with sem:
        for attempt in range(1, max_attempts + 1):
            resume_workdir = find_latest_resumable_workdir(batch_dir, task) if args.auto_resume else None
            cmd = list(base_cmd)
            if resume_workdir is not None:
                cmd.extend(["--workdir", str(resume_workdir), "--auto-resume"])
                if args.resume_prompt:
                    cmd.extend(["--resume-prompt", args.resume_prompt])

            suffix = "" if attempt == 1 else f".retry{attempt - 1}"
            runner_log = runner_logs_dir / f"{task}{suffix}.log"
            if resume_workdir is not None:
                print(
                    f"[{idx}/{total}] RESUME {task} "
                    f"(from {resume_workdir.name}, attempt {attempt}/{max_attempts})"
                )
            else:
                print(f"[{idx}/{total}] START {task} (attempt {attempt}/{max_attempts})")
            wall_start = time.time()
            t0 = time.monotonic()

            with runner_log.open("w", encoding="utf-8") as log_fp:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=log_fp,
                    stderr=asyncio.subprocess.STDOUT,
                    env=env,
                    cwd=str(BASE_DIR),
                )
                active_procs.add(proc)
                try:
                    exit_code = await proc.wait()
                finally:
                    active_procs.discard(proc)

            elapsed = round(time.monotonic() - t0, 2)
            summary: dict | None = None
            workdir: Path | None = None
            if resume_workdir is not None:
                summary_file = resume_workdir / "summary.json"
                if summary_file.exists() and summary_file.stat().st_mtime + 2.0 >= wall_start:
                    try:
                        summary = json.loads(summary_file.read_text(encoding="utf-8"))
                        workdir = resume_workdir
                    except Exception:
                        summary = None
            if summary is None:
                summary, workdir = find_latest_summary(batch_dir, task, wall_start)

            if summary is not None:
                record = dict(summary)
                record["workdir"] = str(workdir)
                record["exit_code"] = exit_code
                record["attempts"] = attempt
                record["runner_log"] = str(runner_log)
                record["skipped"] = False
            else:
                record = {
                    "task": task,
                    "model": args.model,
                    "effort": args.effort,
                    "status": "error" if exit_code != 0 else "unknown",
                    "subtype": None,
                    "cost_usd": None,
                    "num_turns": None,
                    "elapsed_seconds": elapsed,
                    "reply_exists": False,
                    "reply_bytes": 0,
                    "error": f"runner exited with code {exit_code} without summary.json",
                    "workdir": None,
                    "exit_code": exit_code,
                    "attempts": attempt,
                    "runner_log": str(runner_log),
                    "skipped": False,
                }

            last_record = record
            cost_str = f"${record['cost_usd']:.4f}" if isinstance(record.get("cost_usd"), (int, float)) else "n/a"
            reply_str = "ok" if record.get("reply_exists") else "missing"
            print(
                f"[{idx}/{total}] DONE {task} "
                f"(status={record.get('status')}, reply={reply_str}, "
                f"turns={record.get('num_turns')}, cost={cost_str}, {record.get('elapsed_seconds')}s)"
            )

            succeeded = record.get("status") == "completed" and record.get("reply_exists")
            if succeeded:
                return record
            if record.get("status") == "timeout" and not args.retry_on_timeout:
                return record
            if attempt < max_attempts:
                print(f"[{idx}/{total}] RETRY {task} in 3s...")
                await asyncio.sleep(3)

    return last_record


def write_batch_reports(batch_dir: Path, results: list[dict], wall_elapsed: float, args: argparse.Namespace) -> None:
    total = len(results)
    completed = sum(1 for r in results if r.get("status") == "completed")
    with_reply = sum(1 for r in results if r.get("reply_exists"))
    timeouts = sum(1 for r in results if r.get("status") == "timeout")
    errors = sum(1 for r in results if r.get("status") not in ("completed", "timeout"))
    total_cost = round(
        sum(r["cost_usd"] for r in results if isinstance(r.get("cost_usd"), (int, float))),
        6,
    )
    total_input_tokens = sum(
        r["input_tokens"] for r in results if isinstance(r.get("input_tokens"), (int, float))
    )
    total_output_tokens = sum(
        r["output_tokens"] for r in results if isinstance(r.get("output_tokens"), (int, float))
    )

    summary_payload = {
        "batch_dir": str(batch_dir),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "wall_elapsed_seconds": round(wall_elapsed, 2),
        "config": {
            "model": args.model,
            "effort": args.effort,
            "concurrency": args.concurrency,
            "max_turns": args.max_turns,
            "max_seconds": args.max_seconds,
            "max_command_ms": args.max_command_ms,
            "retries": args.retries,
            "skip_completed": args.skip_completed,
            "auto_resume": args.auto_resume,
            "skill_plugin": str(Path(args.skill_plugin).resolve()) if args.skill_plugin else None,
        },
        "stats": {
            "total": total,
            "completed": completed,
            "with_reply": with_reply,
            "timeouts": timeouts,
            "errors": errors,
            "total_cost_usd": total_cost,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
        },
        "results": results,
    }
    json_path = batch_dir / "batch_summary.json"
    json_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = batch_dir / "batch_summary.csv"
    fieldnames = [
        "task",
        "session_id",
        "status",
        "reply_exists",
        "reply_bytes",
        "num_turns",
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
        "cost_usd",
        "elapsed_seconds",
        "exit_code",
        "attempts",
        "skipped",
        "workdir",
        "error",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    print("\n=== Batch Summary ===")
    print(f"batch_dir: {batch_dir}")
    print(
        f"total={total} completed={completed} with_reply={with_reply} "
        f"timeouts={timeouts} errors={errors}"
    )
    print(
        f"total_cost_usd=${total_cost:.4f} "
        f"input_tokens={total_input_tokens} output_tokens={total_output_tokens} "
        f"wall_elapsed={round(wall_elapsed, 2)}s"
    )
    print(f"reports: {json_path} | {csv_path}")


async def run_batch(args: argparse.Namespace) -> int:
    tasks = select_tasks(args)
    if not tasks:
        print("No matching tasks found.", file=sys.stderr)
        return 2

    if args.dry_run:
        print(f"Matched {len(tasks)} task(s):")
        for i, t in enumerate(tasks, 1):
            print(f"  {i:2d}. {t}")
        return 0

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("[fatal] ANTHROPIC_API_KEY environment variable is not set.", file=sys.stderr)
        return 2

    if args.skill_plugin:
        plugin_path = Path(args.skill_plugin).resolve()
        if not (plugin_path / ".claude-plugin" / "plugin.json").exists():
            print(f"[fatal] Invalid --skill-plugin directory: {plugin_path}", file=sys.stderr)
            return 2

    batch_dir = (
        Path(args.batch_dir).resolve()
        if args.batch_dir
        else (WORKSPACE / f"batch_{datetime.now():%Y%m%d_%H%M%S}").resolve()
    )
    batch_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Running {len(tasks)} task(s) with concurrency={args.concurrency}, "
        f"model={args.model}, effort={args.effort}"
    )
    print(f"Batch directory: {batch_dir}\n")

    sem = asyncio.Semaphore(max(1, args.concurrency))
    active_procs: set[asyncio.subprocess.Process] = set()
    t0 = time.monotonic()

    coros = [
        run_one_task(task, i, len(tasks), batch_dir, args, sem, active_procs)
        for i, task in enumerate(tasks, 1)
    ]

    results: list[dict] = []
    interrupted = False
    try:
        results = await asyncio.gather(*coros)
    except (KeyboardInterrupt, asyncio.CancelledError):
        interrupted = True
        print("\n[interrupted] terminating running child processes...", file=sys.stderr)
        for proc in list(active_procs):
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
        await asyncio.gather(*(proc.wait() for proc in list(active_procs)), return_exceptions=True)

    if results:
        write_batch_reports(batch_dir, results, time.monotonic() - t0, args)

    if interrupted:
        return 130
    failed = any(not (r.get("status") == "completed" and r.get("reply_exists")) for r in results)
    return 1 if failed else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multiple AnalogPortBench tasks in parallel.")
    parser.add_argument("--tasks", nargs="+", help="Explicit list of task names to run.")
    parser.add_argument("--tasks-file", help="Path to a text file with one task name per line.")
    parser.add_argument("--tiers", nargs="+", choices=["T1", "T2", "T3", "T4"], help="Filter by tier(s).")
    parser.add_argument("--pattern", help="Glob pattern to filter task names, e.g. '*ota*'.")
    parser.add_argument("-j", "--concurrency", type=int, default=4, help="Max parallel tasks (default: 4).")
    parser.add_argument("--batch-dir", help="Output directory for this batch (reusable for --skip-completed).")
    parser.add_argument("--skip-completed", action="store_true", help="Skip tasks already completed in batch-dir.")
    parser.add_argument("--auto-resume", action="store_true", help="Resume incomplete task directories with saved session_id.")
    parser.add_argument("--resume-prompt", default=None, help="Custom continuation prompt forwarded when resuming.")
    parser.add_argument("--retries", type=int, default=0, help="Retries for failed tasks (default: 0).")
    parser.add_argument("--retry-on-timeout", action="store_true", help="Also retry tasks that timed out.")
    parser.add_argument("--dry-run", action="store_true", help="List matched tasks without running them.")

    # Passed through to run_claude_agent_sdk.py
    parser.add_argument("--model", default="deepseek-flash[1m]")
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--max-turns", type=int, default=200)
    parser.add_argument("--max-seconds", type=int, default=3600)
    parser.add_argument("--max-command-ms", type=int, default=120000)
    parser.add_argument("--skill-plugin", default=None, help="Path to local read-only skill plugin directory.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        code = asyncio.run(run_batch(args))
    except KeyboardInterrupt:
        code = 130
    except Exception as exc:
        print(f"[fatal] {type(exc).__name__}: {exc}", file=sys.stderr)
        code = 2
    sys.exit(code)
