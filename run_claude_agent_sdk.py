import argparse
import asyncio
import os
import sys
from datetime import datetime
from pathlib import Path

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    HookMatcher,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
    query,
)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(r"D:\research\AnalogPortBenchAgent\AnalogPortBench")
WORKSPACE = Path(r"D:\research\AnalogPortBenchAgent\workspace")
NGSPICE = r"D:\anaconda\envs\py312\Library\bin\ngspice_con.exe"
PDK = r"D:\research\AnalogPortBenchAgent\pdk"
BASE_URL = os.environ.get("ANTHROPIC_BASE_URL", "http://103.221.143.59:52135")
API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
MAX_COMMAND_MS = 120000
WALL_CLOCK_SECONDS = 3600


async def guard_powershell(data, tool_use_id, context):
    tool_input = dict((data or {}).get("tool_input") or {})
    command = str(tool_input.get("command", ""))
    if tool_input.get("run_in_background"):
        return {"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": "run_in_background is disabled; run every command in the foreground.",
        }}
    blocked = ("start-process", "start-job", "start-threadjob", "-asjob",
               "score_answer", "benchmark\\llm", "benchmark/llm")
    low = command.lower()
    if any(token in low for token in blocked):
        return {"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": "background helpers and scoring scripts are disabled.",
        }}
    updated = dict(tool_input)
    try:
        timeout = int(updated.get("timeout") or 0)
    except (TypeError, ValueError):
        timeout = 0
    updated["timeout"] = min(timeout, MAX_COMMAND_MS) if timeout > 0 else MAX_COMMAND_MS
    return {"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "allow",
        "permissionDecisionReason": "command timeout capped",
        "updatedInput": updated,
    }}


def make_system_prompt(task, workdir):
    return f"""You are an analog integrated circuit designer. Work autonomously.

Environment:
- Task id: {task}
- Workspace: {workdir}
- You may read and write only inside the workspace.
- The SKY130 PDK at {PDK} is read-only simulation data.
- Tools: PowerShell, Read, Write, Glob, Grep.
- ngspice: {NGSPICE}

Rules:
- Do not read, list, search, or inspect anything outside the workspace except the SKY130 PDK.
- Do not read or use reference designs, hidden testbenches, scoring scripts, or results.
- Do not call, search for, or use any external scoring script.
- Do not use run_in_background or Start-Process; every command runs in the foreground.
- Every command is killed after 120 seconds. Keep simulations short and use timeouts in scripts.
- Do not modify anything outside the workspace.

Verification:
1. Build your own ngspice testbench from the task conditions.
2. Iterate until your own measurements satisfy every specification.
3. Write your final complete reply to {workdir}\\reply.txt.
4. For T4, follow the output format in the task: INFEASIBLE line plus a best-effort netlist.
5. Stop when you believe the design meets the specifications.
"""


def make_options(model, task, workdir):
    env = {
        "ANTHROPIC_BASE_URL": BASE_URL,
        "ANTHROPIC_API_KEY": API_KEY,
        "PDK_ROOT": PDK,
        "NGSPICE": NGSPICE,
        "API_TIMEOUT_MS": "180000",
    }
    return ClaudeAgentOptions(
        system_prompt=make_system_prompt(task, workdir),
        tools=["PowerShell", "Read", "Write", "Glob", "Grep"],
        allowed_tools=["PowerShell", "Read", "Write", "Glob", "Grep"],
        permission_mode="dontAsk",
        setting_sources=[],
        skills=[],
        plugins=[],
        mcp_servers={},
        strict_mcp_config=True,
        model=model,
        effort="medium",
        max_turns=200,
        include_partial_messages=False,
        hooks={"PreToolUse": [
            HookMatcher(matcher="PowerShell", hooks=[guard_powershell], timeout=10.0)
        ]},
        cwd=str(workdir),
        env=env,
    )


async def run_agent(prompt, options, log):
    async for message in query(prompt=prompt, options=options):
        log.write(f"[{type(message).__name__}] {message}\n")
        log.flush()
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    print(block.text)
                elif isinstance(block, ToolUseBlock):
                    print(f"[tool] {block.name}")
        elif isinstance(message, ResultMessage):
            print(f"[Result] subtype={message.subtype} cost_usd={message.total_cost_usd} turns={message.num_turns}")


async def main(task, model, max_seconds):
    workdir = WORKSPACE / f"{task}_{datetime.now():%Y%m%d_%H%M%S}"
    workdir.mkdir(parents=True, exist_ok=True)
    log_path = workdir / "run.log"
    prompt = (REPO / "prompts" / f"{task}.txt").read_text(encoding="utf-8")
    options = make_options(model, task, workdir)
    with log_path.open("w", encoding="utf-8") as log:
        try:
            await asyncio.wait_for(run_agent(prompt, options, log), timeout=max_seconds)
        except asyncio.TimeoutError:
            print(f"[timeout] exceeded {max_seconds} seconds")
    print(f"workspace: {workdir}")
    print(f"log: {log_path}")
    print(f"reply: {workdir / 'reply.txt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("--model", default="deepseek-flash[1M]")
    parser.add_argument("--max-seconds", type=int, default=WALL_CLOCK_SECONDS)
    args = parser.parse_args()
    asyncio.run(main(args.task, args.model, args.max_seconds))