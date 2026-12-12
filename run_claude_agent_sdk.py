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


def resolve_sky130_lib(pdk_root: Path) -> Path | None:
    """Return canonical SKY130 library path, preferring continuous `combined` over `ngspice`."""
    for sub in ("combined", "ngspice"):
        cand = pdk_root / "sky130A" / "libs.tech" / sub / "sky130.lib.spice"
        if cand.exists():
            return cand.resolve()
    return None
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
    re.compile(r"\b(?:stop-process|taskkill|pkill)\b", re.IGNORECASE),
    re.compile(r"\bkill\s+(?:-?\d|\$)", re.IGNORECASE),
    re.compile(r"(?<![&>])&\s*(?:$|;)") if SHELL_TOOL == "PowerShell" else re.compile(r"(?<![&>])&(?!&|>)"),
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


def inspect_skill_plugin(plugin_dir: Path) -> tuple[str, list[str]]:
    plugin_resolved = Path(plugin_dir).resolve()
    manifest_path = plugin_resolved / ".claude-plugin" / "plugin.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Plugin manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    plugin_name = str(manifest.get("name") or plugin_resolved.name).strip()

    skills_dir = plugin_resolved / "skills"
    skill_names: list[str] = []
    if skills_dir.is_dir():
        for skill_md in sorted(skills_dir.glob("*/SKILL.md")):
            skill_name = skill_md.parent.name
            for line in skill_md.read_text(encoding="utf-8", errors="replace").splitlines()[:20]:
                stripped = line.strip()
                if stripped.startswith("name:"):
                    cand = stripped.split(":", 1)[1].strip().strip("'\"")
                    if cand:
                        skill_name = cand
                    break
            skill_names.append(skill_name)
    if not skill_names:
        raise FileNotFoundError(f"No skills/*/SKILL.md found under {plugin_resolved}")
    return plugin_name, skill_names


def make_hooks(
    workdir: Path,
    pdk: Path,
    max_command_ms: int,
    plugin_dir: Path | None = None,
) -> dict:
    workdir_resolved = workdir.resolve()
    pdk_resolved = pdk.resolve()
    plugin_resolved = plugin_dir.resolve() if plugin_dir is not None else None
    base_dir_resolved = BASE_DIR.resolve()
    base_dir_norm = str(base_dir_resolved).replace("\\", "/").rstrip("/").lower()
    workdir_norm = str(workdir_resolved).replace("\\", "/").rstrip("/").lower()
    pdk_norm = str(pdk_resolved).replace("\\", "/").rstrip("/").lower()
    plugin_norm = str(plugin_resolved).replace("\\", "/").rstrip("/").lower() if plugin_resolved else None

    base_path_re = re.compile(
        re.escape(str(base_dir_resolved)).replace(r"\\", r"[\\/]") + r"(?:[\\/][^\s'\"`;|&<>]*)?",
        re.IGNORECASE,
    )

    def _is_readable_outside(target: Path) -> bool:
        if _is_within(target, workdir_resolved) or _is_within(target, pdk_resolved):
            return True
        if plugin_resolved is not None and _is_within(target, plugin_resolved):
            return True
        return False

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
                or (
                    plugin_norm is not None
                    and (ref == plugin_norm or ref.startswith(plugin_norm + "/"))
                )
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
            if not _is_readable_outside(target):
                return _deny("Read is restricted to workspace, SKY130 PDK, and mounted skill plugin.")
            return _allow("read path inside allowed directories")

        if tool_name in ("Glob", "Grep"):
            raw = tool_input.get("path")
            target = _resolve_tool_path(str(raw), workdir_resolved) if raw else workdir_resolved
            if not _is_readable_outside(target):
                return _deny(f"{tool_name} is restricted to workspace, SKY130 PDK, and mounted skill plugin.")
            pattern = str(tool_input.get("pattern") or "")
            if tool_name == "Glob" and (
                ".." in Path(pattern).parts
                or Path(pattern).is_absolute()
                or pattern.startswith(("/", "\\"))
            ):
                return _deny("Glob pattern cannot escape the search root.")
            return _allow("search path inside allowed directories")

        return _allow("tool permitted")

    return {
        "PreToolUse": [
            HookMatcher(matcher=SHELL_TOOL, hooks=[guard_powershell], timeout=10.0),
            HookMatcher(matcher="Read|Write|Edit|Glob|Grep", hooks=[guard_file_tools], timeout=10.0),
        ]
    }


def make_system_prompt(
    task: str,
    workdir: Path,
    max_command_ms: int,
    plugin_dir: Path | None = None,
    skill_names: list[str] | None = None,
) -> str:
    timeout_s = max(1, max_command_ms // 1000)
    tools_list = TOOLS + (["Skill"] if plugin_dir is not None else [])
    plugin_env_line = (
        f"\n- Skill plugin (read-only, env SKILL_PLUGIN_DIR): {plugin_dir.resolve()} "
        f"(skills: {', '.join(skill_names or [])})"
        if plugin_dir is not None
        else ""
    )
    plugin_rule_line = (
        "\n- Invoke the loaded porting skill via the Skill tool first and follow its workflow."
        if plugin_dir is not None
        else ""
    )
    outside_scope = "the SKY130 PDK or the mounted read-only skill plugin" if plugin_dir is not None else "the SKY130 PDK"
    sky130_lib = resolve_sky130_lib(PDK)
    sky130_lib_line = (
        f"\n- SKY130 model library (env SKY130_LIB): {sky130_lib}"
        if sky130_lib is not None
        else ""
    )

    return f"""You are an analog integrated circuit designer. Work autonomously.

Environment:
- Task id: {task}
- Workspace: {workdir}
- You may read and write only inside the workspace.
- The SKY130 PDK at {PDK} is read-only simulation data.{sky130_lib_line}{plugin_env_line}
- Tools: {", ".join(tools_list)}.
- Python (env PYTHON_EXE): {sys.executable}
- ngspice (env NGSPICE): {NGSPICE}

Rules:
- Do not cheat: never inspect parent directories, sibling run workspaces, benchmark repositories, golden/reference designs, hidden testbenches, scoring scripts, or prior results.
- Do not fabricate, hardcode, or bypass simulation measurements; every reported design and measurement must come from genuine ngspice simulations of the submitted SKY130 netlist obeying all task circuit rules.
- Do not read, list, search, or inspect anything outside the workspace except {outside_scope}.
- Do not read or use reference designs, hidden testbenches, scoring scripts, or results.
- Do not call, search for, or use any external scoring script.{plugin_rule_line}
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


RESUME_PROMPT_TEMPLATE = (
    "Continue working on the analog circuit porting task in {workdir} from the existing "
    "workspace files and simulation results. Do not repeat completed simulations; finish "
    "verifying all specifications and write your final complete reply to {reply_path}."
)
SESSION_ID_RE = re.compile(r"['\"]session_id['\"]\s*:\s*['\"]([0-9a-fA-F-]{8,})['\"]")


def save_session_state(workdir: Path, session_id: str, extra: dict | None = None) -> None:
    payload = {"session_id": session_id, "updated_at": time.time(), **(extra or {})}
    (workdir / "session_state.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def load_session_id(workdir: Path) -> str | None:
    state_path = workdir / "session_state.json"
    if state_path.exists():
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
            sid = data.get("session_id")
            if isinstance(sid, str) and sid.strip():
                return sid.strip()
        except (json.JSONDecodeError, OSError):
            pass

    summary_path = workdir / "summary.json"
    if summary_path.exists():
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            sid = data.get("session_id") or (data.get("init_env") or {}).get("session_id")
            if isinstance(sid, str) and sid.strip():
                return sid.strip()
        except (json.JSONDecodeError, OSError):
            pass

    log_path = workdir / "run.log"
    if log_path.exists():
        try:
            with log_path.open("r", encoding="utf-8", errors="replace") as fp:
                for _ in range(50):
                    line = fp.readline()
                    if not line:
                        break
                    m = SESSION_ID_RE.search(line)
                    if m:
                        return m.group(1)
        except OSError:
            pass
    return None


def load_task_from_dir(workdir: Path) -> str | None:
    for fname in ("session_state.json", "summary.json"):
        path = workdir / fname
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            task_name = data.get("task")
            if isinstance(task_name, str) and task_name.strip():
                return task_name.strip()
        except (json.JSONDecodeError, OSError):
            pass
    return None


def find_workdir_by_session_id(session_id: str, search_root: Path) -> Path | None:
    if not search_root.exists():
        return None
    seen: set[Path] = set()
    candidates: list[Path] = []
    for pattern in ("session_state.json", "summary.json", "run.log"):
        candidates.extend(search_root.rglob(pattern))
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for marker in candidates:
        parent = marker.parent
        if parent in seen:
            continue
        seen.add(parent)
        if load_session_id(parent) == session_id:
            return parent
    return None


def make_options(
    model: str,
    task: str,
    workdir: Path,
    effort: str,
    max_turns: int,
    max_command_ms: int,
    resume: str | None = None,
    fork_session: bool = False,
    skill_plugin: Path | str | None = None,
) -> ClaudeAgentOptions:
    env = {
        "ANTHROPIC_BASE_URL": BASE_URL,
        "ANTHROPIC_API_KEY": API_KEY,
        "PDK_ROOT": str(PDK),
        "NGSPICE": NGSPICE,
        "PYTHON_EXE": sys.executable,
        "API_TIMEOUT_MS": "180000",
        "CLAUDE_CODE_EFFORT_LEVEL": effort,
        "CLAUDE_EFFORT": effort,
    }
    sky130_lib = resolve_sky130_lib(PDK)
    if sky130_lib is not None:
        env["SKY130_LIB"] = str(sky130_lib)

    plugin_resolved: Path | None = Path(skill_plugin).resolve() if skill_plugin else None
    if plugin_resolved is not None:
        env["SKILL_PLUGIN_DIR"] = str(plugin_resolved)
    if plugin_resolved is not None:
        plugin_name, skill_names = inspect_skill_plugin(plugin_resolved)
        tools = TOOLS + ["Skill"]
        allowed_tools = (
            TOOLS
            + [f"Skill({plugin_name}:{s})" for s in skill_names]
            + [f"Skill({s})" for s in skill_names]
        )
        plugins = [{"type": "local", "path": str(plugin_resolved)}]
        add_dirs = [str(plugin_resolved)]
        skills_opt: list[str] = [f"{plugin_name}:{s}" for s in skill_names] + list(skill_names)
    else:
        skill_names = None
        tools = TOOLS
        allowed_tools = TOOLS
        plugins = []
        add_dirs = []
        skills_opt = []

    return ClaudeAgentOptions(
        system_prompt=make_system_prompt(
            task,
            workdir,
            max_command_ms,
            plugin_dir=plugin_resolved,
            skill_names=skill_names,
        ),
        tools=tools,
        allowed_tools=allowed_tools,
        permission_mode="dontAsk",
        setting_sources=[],
        skills=skills_opt,
        plugins=plugins,
        add_dirs=add_dirs,
        mcp_servers={},
        strict_mcp_config=True,
        model=model,
        effort=effort,
        max_turns=max_turns,
        include_partial_messages=False,
        hooks=make_hooks(workdir, PDK, max_command_ms, plugin_dir=plugin_resolved),
        cwd=str(workdir),
        env=env,
        resume=resume,
        fork_session=fork_session,
    )


def _log_line(log, tag: str, content: str) -> None:
    ts = datetime.now().isoformat(timespec="seconds")
    log.write(f"[{ts}] [{tag}] {content}\n")
    log.flush()


IGNORED_SYSTEM_SUBTYPES = {"thinking_tokens", "status"}


async def run_agent(
    prompt: str,
    options: ClaudeAgentOptions,
    log,
    state: dict,
    workdir: Path | None = None,
    meta: dict | None = None,
) -> None:
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, StreamEvent):
            continue
        if isinstance(message, SystemMessage) and message.subtype in IGNORED_SYSTEM_SUBTYPES:
            continue
        _log_line(log, type(message).__name__, repr(message))
        if isinstance(message, SystemMessage):
            data = message.data if isinstance(message.data, dict) else {}
            sid = data.get("session_id")
            if sid:
                state["session_id"] = str(sid)
                if workdir is not None:
                    save_session_state(workdir, str(sid), meta)
            if message.subtype == "init":
                init_env = {
                    "session_id": sid,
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
                    f"[Init] session_id={sid} "
                    f"tools={init_env['tools']} "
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
            res_sid = getattr(message, "session_id", None)
            if res_sid:
                state["session_id"] = str(res_sid)
                if workdir is not None:
                    save_session_state(
                        workdir,
                        str(res_sid),
                        {
                            **(meta or {}),
                            "subtype": message.subtype,
                            "is_error": getattr(message, "is_error", None),
                        },
                    )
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
    task: str | None,
    model: str,
    max_seconds: int,
    effort: str,
    max_turns: int,
    max_command_ms: int,
    resume_session: str | None = None,
    auto_resume: bool = False,
    workdir_override: str | None = None,
    resume_prompt: str | None = None,
    fork_session: bool = False,
    skill_plugin: str | None = None,
) -> int:
    if auto_resume and not workdir_override:
        raise ValueError("--auto-resume requires --workdir <existing_run_dir>.")

    workdir: Path | None = Path(workdir_override).resolve() if workdir_override else None
    resume_sid: str | None = resume_session.strip() if resume_session and resume_session.strip() else None

    if not resume_sid and auto_resume and workdir is not None:
        if not workdir.is_dir():
            raise FileNotFoundError(f"Workdir not found: {workdir}")
        resume_sid = load_session_id(workdir)
        if not resume_sid:
            raise RuntimeError(
                f"Could not find session_id in {workdir} (session_state.json, summary.json, or run.log)."
            )

    if resume_sid and workdir is None:
        workdir = find_workdir_by_session_id(resume_sid, WORKSPACE)
        if workdir is None:
            raise RuntimeError(
                f"Could not auto-locate workdir for session_id={resume_sid} under {WORKSPACE}; "
                "pass --workdir <original_dir> (must match the original session cwd)."
            )

    if resume_sid and workdir is not None and not workdir.is_dir():
        raise FileNotFoundError(f"Workdir not found: {workdir}")

    effective_task = task or (load_task_from_dir(workdir) if workdir is not None else None)
    if not effective_task:
        raise ValueError("Task name is required (pass positional `task`, or `--workdir` with existing metadata).")

    task_name, prompt_path = validate_environment(effective_task)
    is_resuming = bool(resume_sid)

    if workdir is None:
        workdir = WORKSPACE / f"{task_name}_{datetime.now():%Y%m%d_%H%M%S}"
    workdir.mkdir(parents=True, exist_ok=True)
    log_path = workdir / "run.log"
    reply_path = workdir / "reply.txt"
    summary_path = workdir / "summary.json"

    previous_runs: list[dict] = []
    if is_resuming and summary_path.exists():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            prev_history = prev.pop("previous_runs", [])
            if isinstance(prev_history, list):
                previous_runs.extend(prev_history)
            previous_runs.append(prev)
        except (json.JSONDecodeError, OSError):
            pass

    if is_resuming:
        prompt = resume_prompt or RESUME_PROMPT_TEMPLATE.format(workdir=workdir, reply_path=reply_path)
    else:
        prompt = prompt_path.read_text(encoding="utf-8")

    plugin_path = Path(skill_plugin).resolve() if skill_plugin else None
    options = make_options(
        model,
        task_name,
        workdir,
        effort,
        max_turns,
        max_command_ms,
        resume=resume_sid,
        fork_session=fork_session,
        skill_plugin=plugin_path,
    )

    started_at = datetime.now().isoformat(timespec="seconds")
    t0 = time.monotonic()
    state: dict = {
        "session_id": resume_sid,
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
    session_meta = {
        "task": task_name,
        "model": model,
        "effort": effort,
        "skill_plugin": str(plugin_path) if plugin_path else None,
    }

    log_mode = "a" if (is_resuming and log_path.exists()) else "w"
    with log_path.open(log_mode, encoding="utf-8") as log:
        start_tag = "Resume" if is_resuming else "Start"
        _log_line(
            log,
            start_tag,
            f"task={task_name} model={model} effort={effort} "
            f"max_turns={max_turns} max_seconds={max_seconds} max_command_ms={max_command_ms} "
            f"resume={resume_sid} fork_session={fork_session}",
        )
        try:
            await asyncio.wait_for(
                run_agent(prompt, options, log, state, workdir=workdir, meta=session_meta),
                timeout=max_seconds,
            )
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
        "session_id": state["session_id"],
        "resumed_from": resume_sid,
        "fork_session": fork_session,
        "skill_plugin": str(plugin_path) if plugin_path else None,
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
    if previous_runs:
        summary["previous_runs"] = previous_runs
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"session_id: {state['session_id']}")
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
    parser.add_argument("task", nargs="?", default=None, help="Task prompt name (optional with --workdir/--resume-session)")
    parser.add_argument("--model", default="deepseek-flash[1m]")
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--max-turns", type=int, default=200)
    parser.add_argument("--max-seconds", type=int, default=WALL_CLOCK_SECONDS)
    parser.add_argument("--max-command-ms", type=int, default=MAX_COMMAND_MS)
    parser.add_argument("--workdir", default=None, help="Explicit workspace directory (used for new or resumed runs)")
    parser.add_argument("--resume-session", "--resume", dest="resume_session", default=None, help="Resume an existing Claude Agent SDK session by session_id")
    parser.add_argument("--auto-resume", action="store_true", help="Auto-load session_id from --workdir (session_state.json, summary.json, or run.log)")
    parser.add_argument("--resume-prompt", default=None, help="Custom continuation prompt when resuming a session")
    parser.add_argument("--fork-session", action="store_true", help="Fork into a new session ID when resuming")
    parser.add_argument("--skill-plugin", default=None, help="Path to local read-only skill plugin directory (e.g. plugins/analog-porting)")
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
                resume_session=args.resume_session,
                auto_resume=args.auto_resume,
                workdir_override=args.workdir,
                resume_prompt=args.resume_prompt,
                fork_session=args.fork_session,
                skill_plugin=args.skill_plugin,
            )
        )
    except Exception as exc:
        print(f"[fatal] {type(exc).__name__}: {exc}", file=sys.stderr)
        code = 2
    sys.exit(code)
