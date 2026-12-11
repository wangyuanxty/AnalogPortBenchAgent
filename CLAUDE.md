# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

An agentic evaluation harness for analog circuit porting based on the upstream
`AnalogPortBench` benchmark. An LLM agent receives one task prompt (0.18 µm netlist,
SKY130 rules, test conditions, specs, output format), builds its own ngspice testbench
inside an isolated workspace, iterates locally, and writes `reply.txt`. Final scoring is
performed separately and blindly by the upstream scorer.

The agent must never see the official testbenches, reference designs, results, or
`score_answer.py`; those are hidden to prevent testbench overfitting.

## Layout

- `run_claude_agent_sdk.py` — single-task agent runner (Claude Agent SDK).
- `run_batch.py` — parallel batch orchestrator; spawns the single-task runner.
- `run_paper_baseline.py` — paper-style zero-shot/feedback baseline over the Anthropic
  Messages API (SSE streaming by default, explicit `--effort`, 128K output cap).
- `test/` — pytest files plus local test/smoke run outputs (git-ignored).
- `test/test_guards.py` — pytest coverage for the agent's path/timeout/background hooks.
- `AnalogPortBench/` — upstream benchmark clone (nested git repository, git-ignored).
  Contains `prompts/`, `benchmark/`, circuits/specs, testbenches, golden designs, results.
  Treat as read-only upstream code.
- `pdk/sky130A/` — local SKY130 PDK used by ngspice (git-ignored).
- `experiments/` — formal experiment outputs, one directory per task run (git-ignored).
  Local test/smoke run outputs belong under `test/`, not `experiments/`.
- `references/` — the AnalogPortBench paper PDF and extracted text.

## Commands

Use the project interpreter: `D:\anaconda\envs\py312\python.exe`.

### Run one task

```powershell
$env:ANTHROPIC_API_KEY = "sk-..."
D:\anaconda\envs\py312\python.exe run_claude_agent_sdk.py T2__cm_cascode__spec
# optional:
#   --model deepseek-flash[1m] --effort medium
#   --max-turns 200 --max-seconds 3600 --max-command-ms 120000
```

Output goes to `experiments/<task>_<timestamp>/`:

- `run.log` — timestamped plain-text transcript of SDK messages.
- `reply.txt` — the agent's final answer.
- `last_assistant_reply.txt` — fallback when the agent never wrote `reply.txt`.
- `summary.json` — status, subtype, cost, turns, elapsed time, `reply_exists`.

Exit codes: `0` completed, `124` wall-clock timeout, `130` interrupted, `1` other failure.

### Run a batch

```powershell
D:\anaconda\envs\py312\python.exe run_batch.py --tiers T1 T2 --pattern "*ota*" -j 4
D:\anaconda\envs\py312\python.exe run_batch.py --tasks T1__cm_simple__spec T2__cm_cascode__spec
# --batch-dir <dir> --skip-completed --retries N --retry-on-timeout --dry-run
```

Batch outputs: per-task subdirectories plus `batch_summary.json` and `batch_summary.csv`
in the batch directory. `run_batch.py` **does not score**; it only records runner status
and whether `reply.txt` exists. A `completed` summary does not mean the design meets specs.

### Resume an interrupted run

The agent runner saves the Claude Agent SDK `session_id` in `session_state.json` and
`summary.json` and prints it at the end. Resume the same conversation instead of starting
over when a run was interrupted or hit a budget:

```powershell
# Resume by existing workspace directory (session_id is auto-loaded)
D:\anaconda\envs\py312\python.exe run_claude_agent_sdk.py `
  --workdir experiments\<task>_<timestamp> --auto-resume --max-seconds 7200

# Resume by explicit session id (workdir is located under experiments/)
D:\anaconda\envs\py312\python.exe run_claude_agent_sdk.py `
  --resume-session <session_id> --max-seconds 7200

# Batch retries: resume incomplete task dirs with their saved sessions
D:\anaconda\envs\py312\python.exe run_batch.py --tasks <task ids> `
  --batch-dir experiments\<batch> --auto-resume --resume-prompt "Continue the interrupted design attempt." `
  --retries 1 --max-seconds 7200 -j 2
```

Use `--fork-session` when the resumed branch should get a new session id. `--auto-resume`
requires an existing `--workdir`; `--resume-session` can locate the workdir automatically
under `experiments/`.

### Run the paper-style baseline

```powershell
D:\anaconda\envs\py312\python.exe run_paper_baseline.py `
  --mode feedback --max-attempts 3 --tasks T1__cm_simple__spec `
  --effort medium --stream --model deepseek-flash `
  --base-url http://103.221.143.59:52135 --api-key $env:ANTHROPIC_API_KEY `
  --out-dir test\test_paper_stream
```

`--effort` is passed to the API as `output_config.effort` (default `medium`).
`--max-tokens` defaults to `131072` (128K); it is a ceiling, not a target.
T4 tasks are evaluated on attempt 1 only, matching the paper.

The direct Anthropic Messages API accepts `deepseek-flash`; the `[1M]` suffix is a
Claude Code/Agent SDK alias and returns 503 when sent directly. Use `test/` for local
test/smoke outputs and `experiments/` for formal experiment runs.

### Tests

```powershell
D:\anaconda\envs\py312\python.exe -m pytest test -q
D:\anaconda\envs\py312\python.exe -m pytest test/test_guards.py::test_background_powershell_is_denied -q
```

### Blind scoring (separate, after the agent exits)

```powershell
cd D:\research\AnalogPortBenchAgent\AnalogPortBench
$env:PYTHONUTF8 = "1"
$env:PDK_ROOT = "D:\research\AnalogPortBenchAgent\pdk"
$env:NGSPICE  = "D:\anaconda\envs\py312\Library\bin\ngspice_con.exe"
D:\anaconda\envs\py312\python.exe benchmark\llm\score_answer.py `
  T2__cm_cascode__spec `
  ..\experiments\<run>\reply.txt
```

`PYTHONUTF8=1` is required on Windows because replies may contain `µ`, `Ω`, `°C` and the
upstream scorer opens files with the default locale encoding.

The scorer prints JSON with `outcome` P/F/D/I, measured metrics, failed limits, and
`infeasible_flag`; T4 success is judged by `infeasible_flag`, not `outcome`.

### Upstream reference evaluation (optional)

```powershell
cd D:\research\AnalogPortBenchAgent\AnalogPortBench
D:\anaconda\envs\py312\python.exe benchmark\evaluate.py ota_tele `
  benchmark\golden\ota_tele_1v8.sp --vdd 1.8 `
  --spec benchmark\circuits\ota_tele\spec.yaml
```

## Architecture

### Single-task control flow

1. `validate_environment()` requires `ANTHROPIC_API_KEY`, ngspice, the local PDK, and
   `AnalogPortBench/prompts/<task>.txt`.
2. A fresh workspace `experiments/<task>_<timestamp>/` is created and used as `cwd`.
3. The original task prompt is sent verbatim as the user message. The system prompt only
   adds environment/tool/boundary/verification instructions.
4. The Agent SDK runs one autonomous loop with tools `Read, Write, Edit, Glob, Grep` plus
   the OS shell tool (`PowerShell` on Windows, `Bash` on Linux), `permission_mode="dontAsk"`,
   settings/skills/plugins/MCP disabled.
5. `make_hooks()` installs `PreToolUse` guards:
   - Shell tool (PowerShell on Windows, Bash on Linux): deny `run_in_background`,
     `Start-Process/Start-Job`, `nohup/setsid`, a trailing `&`, scoring scripts, and
     benchmark directories; cap every command at `--max-command-ms` (default 120 s).
   - Read/Write/Edit/Glob/Grep: restrict paths to the run workspace plus the SKY130 PDK.
6. `run_agent()` logs every SDK message to `run.log`, captures the last assistant text,
   and stores `ResultMessage` status/cost/turns in `summary.json`.
7. The whole query is wrapped in `asyncio.wait_for(..., timeout=--max-seconds)`.

The agent is deliberately blind: it has no access to official testbenches, golden designs,
scoring scripts, or prior results. It must reconstruct measurement conditions from the task
prompt and use its own ngspice testbench.

### Batch control flow

`run_batch.py` discovers task ids from `AnalogPortBench/prompts/*.txt` (excluding
`system.txt`), filters by tasks/tasks-file/tier/glob, then runs
`run_claude_agent_sdk.py` as child processes under an asyncio semaphore. It sets
`ANALOGPORTBENCH_WORKSPACE` to the batch directory, collects each child's `summary.json`,
optionally retries failures/timeouts, and writes aggregate reports. Scoring is still a
separate manual step.

### Upstream benchmark semantics

- Task ids: `<tier>__<circuit>__<spec>` (e.g. `T2__cm_cascode__spec`).
- Tiers: T1 1.8 V direct port; T2 1.2 V scaled specs; T3 harder specs with reference
  designs; T4 deliberately infeasible (correct answer: `INFEASIBLE:` plus best effort).
- Grades: G1 basic, G2 medium, G3 headroom-sensitive.
- `score_answer.py` extracts the netlist code block, applies benchmark rules, simulates
  with ngspice + SKY130 at TT/27 °C, and checks every spec.
- `benchmark/testbenches/`, `benchmark/golden/`, and `benchmark/results/` are hidden from
  the agent by policy and hooks.

## Configuration and invariants

- Default agent model: `deepseek-flash[1m]`; default effort: `medium`.
- Paper baseline defaults to `deepseek-flash[1M]`; with the proxy use
  `--model deepseek-flash`. Its default effort is `medium` and is passed explicitly.
- API base URL defaults to `http://103.221.143.59:52135`; the key comes from
  `ANTHROPIC_API_KEY` and is never stored in the repository.
- Environment overrides: `ANALOGPORTBENCH_REPO`, `ANALOGPORTBENCH_WORKSPACE` (despite the
  name, its default is now `experiments/`), `PDK_ROOT`, `NGSPICE`,
  `ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY`.
- Do not modify `AnalogPortBench/`; it is an upstream nested clone and git-ignored.
- Do not add `experiments/`, `test/`, `pdk/`, `AnalogPortBench/`, `results/`, or
  `workspace/` to git.
- Do not give the agent scoring access: no `score_answer.py` in prompts/tools, no benchmark
  paths outside the workspace, no background commands. `test/test_guards.py` protects these
  invariants.
- The Agent SDK shell tool is OS-dependent: `PowerShell` on Windows, `Bash` on Linux.

### Remote Linux runs

The project is also deployed on a remote Linux host (credentials are kept outside the
repo; do not commit host, password, or API key):

- Project: `/root/AnalogPortBenchAgent`
- Conda env: `/opt/analog` (Python 3.11, ngspice 41, `anthropic`, `openai`,
  `claude-agent-sdk`)
- PDK: `/root/AnalogPortBenchAgent/pdk/sky130A`
- Upstream benchmark: `/root/AnalogPortBenchAgent/AnalogPortBench`

Run with `/opt/analog/bin/python`, set `PDK_ROOT`, `NGSPICE=/opt/analog/bin/ngspice`,
`PYTHONUTF8=1`, and the API env vars. Batch/agent outputs are under
`/root/AnalogPortBenchAgent/experiments/`; after a run, archive the batch directory and
copy it back to the local `experiments/` directory.
