import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_claude_agent_sdk as runner


def call(callback, data):
    return asyncio.run(callback(data, None, {}))


def hooks(tmp_path):
    work = tmp_path / "work"
    pdk = tmp_path / "pdk"
    work.mkdir()
    pdk.mkdir()
    matchers = runner.make_hooks(work, pdk, 120000)["PreToolUse"]
    return matchers[0].hooks[0], matchers[1].hooks[0]


def test_powershell_timeout_is_capped(tmp_path):
    powershell, _ = hooks(tmp_path)
    output = call(powershell, {
        "tool_name": "PowerShell",
        "tool_input": {"command": "echo hi", "timeout": 600000},
    })
    specific = output["hookSpecificOutput"]
    assert specific["permissionDecision"] == "allow"
    assert specific["updatedInput"]["timeout"] == 120000


def test_background_powershell_is_denied(tmp_path):
    powershell, _ = hooks(tmp_path)
    output = call(powershell, {
        "tool_name": "PowerShell",
        "tool_input": {"command": "python x.py", "run_in_background": True},
    })
    assert output["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_scoring_script_is_denied(tmp_path):
    powershell, _ = hooks(tmp_path)
    output = call(powershell, {
        "tool_name": "PowerShell",
        "tool_input": {"command": "python benchmark/llm/score_answer.py T1 x"},
    })
    assert output["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_repo_access_is_denied(tmp_path):
    powershell, _ = hooks(tmp_path)
    target = runner.BASE_DIR / "AnalogPortBench" / "prompts" / "system.txt"
    output = call(powershell, {
        "tool_name": "PowerShell",
        "tool_input": {"command": f'Get-Content "{target}"'},
    })
    assert output["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_read_outside_is_denied_and_pdk_is_allowed(tmp_path):
    _, file_tools = hooks(tmp_path)
    outside = runner.BASE_DIR / "run_batch.py"
    output = call(file_tools, {
        "tool_name": "Read",
        "tool_input": {"file_path": str(outside)},
    })
    assert output["hookSpecificOutput"]["permissionDecision"] == "deny"

    pdk_file = tmp_path / "pdk" / "sky130A" / "libs.tech" / "combined" / "sky130.lib.spice"
    pdk_file.parent.mkdir(parents=True)
    pdk_file.write_text("* mock")
    output = call(file_tools, {
        "tool_name": "Read",
        "tool_input": {"file_path": str(pdk_file)},
    })
    assert output["hookSpecificOutput"]["permissionDecision"] == "allow"


def test_write_outside_is_denied(tmp_path):
    _, file_tools = hooks(tmp_path)
    output = call(file_tools, {
        "tool_name": "Write",
        "tool_input": {"file_path": str(tmp_path / "outside.txt")},
    })
    assert output["hookSpecificOutput"]["permissionDecision"] == "deny"
