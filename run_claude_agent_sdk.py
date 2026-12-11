import argparse
import asyncio
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    HookMatcher,
    ResultMessage,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ToolUseBlock,
    query,
)

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
REPO = Path(os.environ.get("ANALOGPORTBENCH_REPO", BASE_DIR / "AnalogPortBench"))
WORKSPACE = Path(os.environ.get("ANALOGPORTBENCH_WORKSPACE", BASE_DIR / "experiments"))
PDK = Path(os.environ.get("PDK_ROOT", BASE_DIR / "pdk"))
NGSPICE = os.environ.get(
    "NGSPICE",
    r"D:\anaconda\envs\py312\Library\bin\ngspice_con.exe",
)
if not Path(NGSPICE).exists():
    _found = shutil.which("ngspice_con") or shutil.which("ngspice")
    if _found:
        NGSPICE = _found

BASE_URL = os.environ.get("ANTHROPIC_BASE_URL", "http://103.221.143.59:52135")
API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
MAX_COMMAND_MS = 120000
WALL_CLOCK_SECONDS = 3600
SHELL_TOOL = "PowerShell" if os.name == "nt" else "Bash"
TOOLS = [SHELL_TOOL, "Read", "Write", "Edit", "Glob", "Grep"]

BLOCKED_PS_PATTERNS = [
    re.compile(r"\b(?:start-process|saps|start-job|sajb|start-threadjob)\b", re.IGNORECASE),
    re.compile(r"-asjob\b", re.IGNORECASE),
    re.compile(r"diagnostics\.process", re.IGNORECASE),
    re.compile(r"\bcmd(?:\.exe)?\s+/c\s+start\b", re.IGNORECASE),
    re.compile(r"\b(?:nohup|setsid|disown)\b", re.IGNORECASE),
    re.compile(r"(?<![&>])&(?!&|>)"),
    re.compile(r"score_answer", re.IGNORECASE),
    re.compile(r"benchmark[\\/]llm", re.IGNORECASE),
    re.compile(r"(?:^|[\s'\"\\/])(?:references|results)(?:[\\/]|[\s'\"]|$)", re.IGNORECASE),
]


def _deny(reason: str) -> dict:
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


def _allow(reason: str, updated_input: dict | None = None) -> dict:
    output = {
        "hookEventName": "PreToolUse",
        "permissionDecision": "allow",
        "permissionDecisionReason": reason,
    }
    if updated_input is not None:
        output["updatedInput"] = updated_input
    return {"hookSpecificOutput": output}


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _resolve_tool_path(raw_path: str, workdir: Path) -> Path:
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = workdir / candidate
    return candidate.resolve()


def make_hooks(workdir: Path, pdk: Path, max_command_ms: int) -> dict:
    workdir_resolved = workdir.resolve()
    pdk_resolved = pdk.resolve()
    base_dir_resolved = BASE_DIR.resolve()
    base_dir_norm = str(base_dir_resolved).replace("\\", "/").rstrip("/").lower()
    workdir_norm = str(workdir_resolved).replace("\\", "/").rstrip("/").lower()
    pdk_norm = str(pdk_resolved).replace("\\", "/").rstrip("/").lower()

    base_path_re = re.compile(
        re.escape(str(base_dir_resolved)).replace(r"\\", r"[\\/]") + r"(?:[\\/][^\s'\"`;|&<>]*)?",
        re.IGNORECASE,
    )

    async def guard_powershell(data, tool_use_id, context):
        tool_input = dict((data or {}).get("tool_input") or {})
        command = str(tool_input.get("command", ""))
        if tool_input.get("run_in_background"):
            return _deny("run_in_background is disabled; run every command in the foreground.")

        for pattern in BLOCKED_PS_PATTERNS:
            if pattern.search(command):
                return _deny("background helpers, scoring scripts, and benchmark directories are disabled.")

        for match in base_path_re.finditer(command):
            ref = match.group(0).replace("\\", "/").rstrip("/").lower()
            allowed_ref = (
                ref == workdir_norm
                or ref.startswith(workdir_norm + "/")
                or ref == pdk_norm
                or ref.startswith(pdk_norm + "/")
            )
            if ref.startswith(base_dir_norm) and not allowed_ref:
                return _deny(f"access outside workspace and PDK is disabled: {match.group(0)}")

        updated = dict(tool_input)
        try:
            timeout = int(updated.get("timeout") or 0)
        except (TypeError, ValueError):
            timeout = 0
        updated["timeout"] = min(timeout, max_command_ms) if timeout > 0 else max_command_ms
        return _allow("command validated and timeout capped", updated_input=updated)

    async def guard_file_tools(data, tool_use_id, context):
        tool_name = str((data or {}).get("tool_name", ""))
        tool_input = dict((data or {}).get("tool_input") or {})

        if tool_name in ("Write", "Edit"):
            raw = tool_input.get("file_path") or tool_input.get("path")
            if not raw:
                return _deny(f"{tool_name} requires a target file path inside the workspace.")
            target = _resolve_tool_path(str(raw), workdir_resolved)
            if not _is_within(target, workdir_resolved):
                return _deny(f"{tool_name} is restricted to workspace: {workdir_resolved}")
            return _allow("write path inside workspace")

        if tool_name == "Read":
            raw = tool_input.get("file_path") or tool_input.get("path")
            if not raw:
                return _deny("Read requires a file path.")
            target = _resolve_tool_path(str(raw), workdir_resolved)
            if not (_is_within(target, workdir_resolved) or _is_within(target, pdk_resolved)):
                return _deny("Read is restricted to workspace and SKY130 PDK.")
            return _allow("read path inside workspace or PDK")

        if tool_name in ("Glob", "Grep"):
            raw = tool_input.get("path")
            target = _resolve_tool_path(str(raw), workdir_resolved) if raw else workdir_resolved
            if not (_is_within(target, workdir_resolved) or _is_within(target, pdk_resolved)):
                return _deny(f"{tool_name} is restricted to workspace and SKY130 PDK.")
            pattern = str(tool_input.get("pattern") or "")
            if tool_name == "Glob" and (
                ".." in Path(pattern).parts
                or Path(pattern).is_absolute()
                or pattern.startswith(("/", "\\"))
            ):
                return _deny("Glob pattern cannot escape the search root.")
            return _allow("search path inside workspace or PDK")

        return _allow("tool permitted")

    return {
        "PreToolUse": [
            HookMatcher(matcher=SHELL_TOOL, hooks=[guard_powershell], timeout=10.0),
            HookMatcher(matcher="Read|Write|Edit|Glob|Grep", hooks=[guard_file_tools], timeout=10.0),
        ]
    }


def make_system_prompt(task: str, workdir: Path, max_command_ms: int) -> str:
    timeout_s = max(1, max_command_ms // 1000)
    return f"""You are an analog integrated circuit designer. Work autonomously.

Environment:
- Task id: {task}
- Workspace: {workdir}
- You may read and write only inside the workspace.
- The SKY130 PDK at {PDK} is read-only simulation data.
- Tools: {", ".join(TOOLS)}.
- ngspice: {NGSPICE}

Rules:
- Do not read, list, search, or inspect anything outside the workspace except the SKY130 PDK.
- Do not read or use reference designs, hidden testbenches, scoring scripts, or results.
- Do not call, search for, or use any external scoring script.
- Do not use run_in_background, Start-Process, nohup, setsid, or a trailing `&`; run every command in the foreground.
- Every command is killed after {timeout_s} seconds. Keep simulations short and use timeouts in scripts.
- Do not modify anything outside the workspace.

Verification:
1. Build your own ngspice testbench from the task conditions.
2. Iterate until your own measurements satisfy every specification.
3. Follow the exact output format specified in the task prompt.
4. Write your final complete reply to {workdir / 'reply.txt'}.
5. Stop when you believe the design meets the specifications (or you have completed the required report).
"""


def make_options(
    model: str,
    task: str,
    workdir: Path,
    effort: str,
    max_turns: int,
    max_command_ms: int,
) -> ClaudeAgentOptions:
    env = {
        "ANTHROPIC_BASE_URL": BASE_URL,
        "ANTHROPIC_API_KEY": API_KEY,
        "PDK_ROOT": str(PDK),
        "NGSPICE": NGSPICE,
        "API_TIMEOUT_MS": "180000",
    }
    return ClaudeAgentOptions(
        system_prompt=make_system_prompt(task, workdir, max_command_ms),
        tools=TOOLS,
        allowed_tools=TOOLS,
        permission_mode="dontAsk",
        setting_sources=[],
        skills=[],
        plugins=[],
        mcp_servers={},
        strict_mcp_config=True,
        model=model,
        effort=effort,
        max_turns=max_turns,
        include_partial_messages=False,
        hooks=make_hooks(workdir, PDK, max_command_ms),
        cwd=str(workdir),
        env=env,
    )


def _log_line(log, tag: str, content: str) -> None:
    ts = datetime.now().isoformat(timespec="seconds")
    log.write(f"[{ts}] [{tag}] {content}\n")
    log.flush()


IGNORED_SYSTEM_SUBTYPES = {"thinking_tokens", "status"}


async def run_agent(prompt: str, options: ClaudeAgentOptions, log, state: dict) -> None:
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, StreamEvent):
            continue
        if isinstance(message, SystemMessage) and message.subtype in IGNORED_SYSTEM_SUBTYPES:
            continue
        _log_line(log, type(message).__name__, repr(message))
        if isinstance(message, SystemMessage) and message.subtype == "init":
            data = message.data or {}
            init_env = {
                "claude_code_version": data.get("claude_code_version"),
                "model": data.get("model"),
                "permissionMode": data.get("permissionMode"),
                "cwd": data.get("cwd"),
                "tools": data.get("tools", []),
                "plugins": data.get("plugins", []),
                "skills": data.get("skills", []),
                "slash_commands": data.get("slash_commands", []),
                "mcp_servers": data.get("mcp_servers", []),
                "agents": data.get("agents", []),
            }
            state["init_env"] = init_env
            _log_line(log, "InitEnv", json.dumps(init_env, ensure_ascii=False))
            print(
                f"[Init] tools={init_env['tools']} "
                f"plugins={init_env['plugins']} "
                f"skills={init_env['skills']} "
                f"mcp_servers={init_env['mcp_servers']} "
                f"slash_commands={init_env['slash_commands']}"
            )
        elif isinstance(message, AssistantMessage):
            texts = []
            for block in message.content:
                if isinstance(block, TextBlock):
                    print(block.text)
                    texts.append(block.text)
                elif isinstance(block, ToolUseBlock):
                    print(f"[tool] {block.name}")
            if texts:
                state["last_assistant_text"] = "\n".join(texts)
        elif isinstance(message, ResultMessage):
            usage = getattr(message, "usage", None) or {}
            state["subtype"] = message.subtype
            state["cost_usd"] = message.total_cost_usd
            state["num_turns"] = message.num_turns
            state["duration_ms"] = getattr(message, "duration_ms", None)
            state["usage"] = usage
            state["input_tokens"] = usage.get("input_tokens") if isinstance(usage, dict) else None
            state["output_tokens"] = usage.get("output_tokens") if isinstance(usage, dict) else None
            state["cache_read_input_tokens"] = (
                usage.get("cache_read_input_tokens") if isinstance(usage, dict) else None
            )
            state["cache_creation_input_tokens"] = (
                usage.get("cache_creation_input_tokens") if isinstance(usage, dict) else None
            )
            token_summary = {
                "input_tokens": state["input_tokens"],
                "output_tokens": state["output_tokens"],
                "cache_read_input_tokens": state["cache_read_input_tokens"],
                "cache_creation_input_tokens": state["cache_creation_input_tokens"],
                "cost_usd": state["cost_usd"],
                "num_turns": state["num_turns"],
                "duration_ms": state["duration_ms"],
            }
            _log_line(log, "TokenUsage", json.dumps(token_summary, ensure_ascii=False))
            print(
                f"[Result] subtype={message.subtype} "
                f"cost_usd={message.total_cost_usd} turns={message.num_turns} "
                f"input_tokens={state['input_tokens']} output_tokens={state['output_tokens']} "
                f"cache_read={state['cache_read_input_tokens']} cache_create={state['cache_creation_input_tokens']}"
            )


def validate_environment(task: str) -> tuple[str, Path]:
    if not API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")
    if not Path(NGSPICE).exists():
        raise FileNotFoundError(f"ngspice executable not found: {NGSPICE}")
    if not PDK.exists():
        raise FileNotFoundError(f"SKY130 PDK directory not found: {PDK}")

    task_name = task[:-4] if task.endswith(".txt") else task
    prompts_dir = REPO / "prompts"
    prompt_path = prompts_dir / f"{task_name}.txt"
    if not prompt_path.exists():
        available = sorted(p.stem for p in prompts_dir.glob("*.txt") if p.stem != "system")
        sample = ", ".join(available[:5])
        raise FileNotFoundError(
            f"Prompt not found: {prompt_path} (found {len(available)} tasks, e.g. {sample})"
        )
    return task_name, prompt_path


async def main(
    task: str,
    model: str,
    max_seconds: int,
    effort: str,
    max_turns: int,
    max_command_ms: int,
) -> int:
    task_name, prompt_path = validate_environment(task)
    workdir = WORKSPACE / f"{task_name}_{datetime.now():%Y%m%d_%H%M%S}"
    workdir.mkdir(parents=True, exist_ok=True)
    log_path = workdir / "run.log"
    reply_path = workdir / "reply.txt"
    summary_path = workdir / "summary.json"

    prompt = prompt_path.read_text(encoding="utf-8")
    options = make_options(model, task_name, workdir, effort, max_turns, max_command_ms)

    started_at = datetime.now().isoformat(timespec="seconds")
    t0 = time.monotonic()
    state: dict = {
        "status": "completed",
        "subtype": None,
        "cost_usd": None,
        "num_turns": None,
        "duration_ms": None,
        "input_tokens": None,
        "output_tokens": None,
        "cache_read_input_tokens": None,
        "cache_creation_input_tokens": None,
        "usage": None,
        "init_env": None,
        "last_assistant_text": None,
        "error": None,
    }

    with log_path.open("w", encoding="utf-8") as log:
        _log_line(
            log,
            "Start",
            f"task={task_name} model={model} effort={effort} "
            f"max_turns={max_turns} max_seconds={max_seconds} max_command_ms={max_command_ms}",
        )
        try:
            await asyncio.wait_for(run_agent(prompt, options, log, state), timeout=max_seconds)
        except asyncio.TimeoutError:
            state["status"] = "timeout"
            state["error"] = f"exceeded {max_seconds} seconds"
            _log_line(log, "Timeout", state["error"])
            print(f"[timeout] {state['error']}")
        except KeyboardInterrupt:
            state["status"] = "interrupted"
            state["error"] = "interrupted by user"
            _log_line(log, "Interrupted", state["error"])
            print("[interrupted] stopped by user")
        except Exception as exc:
            state["status"] = "error"
            state["error"] = f"{type(exc).__name__}: {exc}"
            _log_line(log, "Error", state["error"])
            print(f"[error] {state['error']}", file=sys.stderr)

    elapsed = round(time.monotonic() - t0, 2)
    reply_exists = reply_path.exists() and reply_path.stat().st_size > 0
    fallback_path = workdir / "last_assistant_reply.txt"
    if not reply_exists and state["last_assistant_text"]:
        fallback_path.write_text(state["last_assistant_text"], encoding="utf-8")
        print(f"[warn] reply.txt missing or empty; saved fallback to {fallback_path}")

    summary = {
        "task": task_name,
        "model": model,
        "effort": effort,
        "max_turns": max_turns,
        "max_seconds": max_seconds,
        "max_command_ms": max_command_ms,
        "status": state["status"],
        "subtype": state["subtype"],
        "cost_usd": state["cost_usd"],
        "num_turns": state["num_turns"],
        "duration_ms": state["duration_ms"],
        "input_tokens": state["input_tokens"],
        "output_tokens": state["output_tokens"],
        "cache_read_input_tokens": state["cache_read_input_tokens"],
        "cache_creation_input_tokens": state["cache_creation_input_tokens"],
        "usage": state["usage"],
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds": elapsed,
        "reply_exists": reply_exists,
        "reply_bytes": reply_path.stat().st_size if reply_path.exists() else 0,
        "fallback_reply": str(fallback_path) if fallback_path.exists() else None,
        "init_env": state["init_env"],
        "error": state["error"],
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"workspace: {workdir}")
    print(f"log: {log_path}")
    print(f"summary: {summary_path}")
    print(f"reply: {reply_path} ({'ok' if reply_exists else 'missing'})")

    if state["status"] == "timeout":
        return 124
    if state["status"] == "interrupted":
        return 130
    if state["status"] != "completed":
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an AnalogPortBench task with Claude Agent SDK.")
    parser.add_argument("task", help="Task prompt name (with or without .txt)")
    parser.add_argument("--model", default="deepseek-flash[1m]")
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--max-turns", type=int, default=200)
    parser.add_argument("--max-seconds", type=int, default=WALL_CLOCK_SECONDS)
    parser.add_argument("--max-command-ms", type=int, default=MAX_COMMAND_MS)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        code = asyncio.run(
            main(
                args.task,
                args.model,
                args.max_seconds,
                args.effort,
                args.max_turns,
                args.max_command_ms,
            )
        )
    except Exception as exc:
        print(f"[fatal] {type(exc).__name__}: {exc}", file=sys.stderr)
        code = 2
    sys.exit(code)
