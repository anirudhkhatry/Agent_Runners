# agent_expts

Headless runners for batched, automated coding experiments with **Claude Code**
and **OpenAI Codex** CLIs. Each runner fans a single high-level prompt out
across many experiment directories, watches token usage / cost live, enforces
per-experiment wall-clock and dollar budgets, and harvests the resulting
generated project into an output tree.

The repo ships two scripts:

| Script                | Agent              | CLI used    | Output stream                                      |
| --------------------- | ------------------ | ----------- | -------------------------------------------------- |
| `run_claude_code.py`  | Claude Code        | `claude`    | `--output-format stream-json` (newline JSON)       |
| `run_codex.py`        | OpenAI Codex CLI   | `codex exec`| `--json` (newline JSON) + `~/.codex/sessions/*`    |

Both scripts were designed around a **C → Rust translation** workload (driven
by an `AGENTS.md` file in each experiment directory), but the prompt and
filter are one-line changes — see [Customizing the experiment](#customizing-the-experiment).

---

## Contents

- [What the scripts do](#what-the-scripts-do)
- [Expected input layout](#expected-input-layout)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
  - [1. Python package](#1-python-package-pip-install-)
  - [2. Node.js + agent CLIs](#2-nodejs--agent-clis)
  - [3. Rust toolchain (optional)](#3-rust-toolchain-optional)
- [Authentication](#authentication)
- [Usage](#usage)
- [Output layout](#output-layout)
- [Customizing the experiment](#customizing-the-experiment)
- [Known caveats](#known-caveats)

---

## What the scripts do

For every immediate subdirectory of `--input_path` that contains a `c/` folder:

1. Spawn the agent CLI in that subdirectory in fully-headless / no-prompt mode.
2. Stream the agent's JSON output to `<agent>_stdout.log` and stderr to
   `<agent>_stderr.log` inside the experiment directory.
3. Parse the JSON stream **live** to track input / cached / output (and, for
   Codex, reasoning) tokens, session id, and estimated USD cost.
4. Print a per-second `[USAGE] …` heartbeat line so progress is visible in CI
   or `tail -f`.
5. Kill the agent (signaling the whole process group on POSIX) if a
   `--timeout_s` or `--budget_usd` ceiling is hit.
6. Write a final `<agent>_run_summary.json` containing token counts, cost, and
   exit reason (clean / timed-out / budget-killed).
7. After all experiments finish, copy each experiment's `rust/` output tree
   into a sibling `<input>_<agent>_output/` directory.

Workers run in a `ThreadPoolExecutor` (default 4 in parallel). Experiments
that already have a `<agent>_stdout.log` are **skipped**, so the runners are
safely resumable.

---

## Expected input layout

Both runners scan `--input_path` and only pick subdirectories that have a `c`
entry inside them (see `"c" in os.listdir(p)` in both scripts). A typical
layout for the bundled C→Rust prompt is:

```
experiments_root/                      ← pass this as --input_path
├── project_001/
│   ├── AGENTS.md                      ← instructions the agent will read
│   ├── c/                             ← original C sources
│   │   ├── src/...
│   │   └── Makefile
│   └── rust/                          ← (created by the agent)
├── project_002/
│   ├── AGENTS.md
│   ├── c/...
│   └── rust/                          ← (created by the agent)
└── ...
```

After a run, each directory will additionally contain:

```
project_001/
├── claude_stdout.log          (or codex_stdout.log)
├── claude_stderr.log          (or codex_stderr.log)
└── claude_run_summary.json    (or codex_run_summary.json)
```

`AGENTS.md` is the agent-readable spec for the task. The default Claude
prompt (`run_claude_code.py`) literally instructs the model to *"convert the
project in the C folder into Rust by following instructions from the
AGENTS.md file in this directory"*. The default Codex prompt is a placeholder
— you must edit it. See [Customizing the experiment](#customizing-the-experiment).

---

## Prerequisites

| Requirement       | Minimum version | Why                                                    |
| ----------------- | --------------- | ------------------------------------------------------ |
| Python            | 3.10+           | Uses PEP 604 union syntax (`X \| None`) and `pathlib`. |
| Node.js           | 18 LTS or 20+   | Required by both the `claude` and `codex` CLIs.        |
| npm               | bundled w/ Node | Used to install the agent CLIs globally.               |
| `claude` CLI      | 2.x             | Headless agent runner for `run_claude_code.py`.        |
| `codex` CLI       | 0.13+           | Headless agent runner for `run_codex.py`.              |
| Rust toolchain    | stable          | Only if your experiment compiles/tests Rust output.    |

The Python scripts themselves have **no PyPI dependencies** — everything they
use is in the standard library. The hard external dependencies are the two
agent CLIs, which are distributed via npm.

---

## Installation

### 1. Python package (`pip install .`)

From the repo root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install .
```

This registers `run_claude_code` and `run_codex` as importable top-level
modules. Because there are no Python runtime dependencies, the install is
mostly a no-op — its job is to make the modules discoverable and to record a
fixed Python version floor (`>=3.10`).

For a development install with linters:

```bash
pip install -e ".[dev]"
```

You can invoke the runners either as scripts or as modules:

```bash
python run_claude_code.py --input_path /path/to/experiments_root
python -m run_codex       --input_path /path/to/experiments_root
```

### 2. Node.js + agent CLIs

`pip` cannot install npm packages, so this step is manual.

**Install Node.js** (pick one):

```bash
# Linux / macOS via nvm (recommended)
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.39.7/install.sh | bash
. ~/.nvm/nvm.sh
nvm install --lts

# Debian/Ubuntu via apt
sudo apt-get update && sudo apt-get install -y nodejs npm

# macOS via Homebrew
brew install node
```

**Install the agent CLIs globally:**

```bash
npm install -g @anthropic-ai/claude-code   # provides the `claude` binary
npm install -g @openai/codex               # provides the `codex` binary
```

Verify both are on `PATH`:

```bash
claude --version
codex  --version
```

### 3. Rust toolchain (optional)

Only needed if your `AGENTS.md` asks the agent to compile or test the
generated Rust code. Install with [rustup](https://rustup.rs/):

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
. "$HOME/.cargo/env"
rustup default stable
```

---

## Authentication

Neither runner injects credentials — both inherit the environment of the
shell that started them. Configure each CLI **once** before running:

**Claude Code** — log in interactively (recommended; uses the Claude OAuth
flow and stores a token under `~/.claude/`):

```bash
claude            # opens the in-terminal login on first run
```

Alternatively, set `ANTHROPIC_API_KEY` in the environment.

**Codex** — log in or export an OpenAI API key:

```bash
codex login                              # interactive
# or
export OPENAI_API_KEY="sk-..."
```

Codex additionally writes per-session rollouts under `~/.codex/sessions/`,
which `run_codex.py` reads as a fallback for token-usage telemetry — make
sure `~/.codex` is writable.

---

## Usage

Both scripts share the same flag surface:

| Flag             | Default     | Meaning                                                                  |
| ---------------- | ----------- | ------------------------------------------------------------------------ |
| `--input_path`   | *required*  | Parent directory whose subdirectories are the experiments.               |
| `--num_workers`  | `4`         | Parallel experiments (each is one CLI invocation).                       |
| `--timeout_s`    | `6_000_000` | Hard wall-clock cap **per experiment**. Process group is SIGTERMed.      |
| `--budget_usd`   | unset       | Hard USD cap per experiment, killed when live estimate ≥ this number.    |

`run_codex.py` adds one extra flag:

| Flag             | Default     | Meaning                                            |
| ---------------- | ----------- | -------------------------------------------------- |
| `--model`        | `gpt-5.4`   | Model name forwarded to `codex exec --model …`.    |

### Examples

```bash
# Run Claude Code across every experiment under ./bench, 8 in parallel,
# 30-minute cap, $2 USD budget per experiment.
python run_claude_code.py \
    --input_path ./bench \
    --num_workers 8 \
    --timeout_s 1800 \
    --budget_usd 2.00

# Run Codex on the same tree with the codex-tuned model.
python run_codex.py \
    --input_path ./bench \
    --num_workers 4 \
    --model gpt-5.3-codex \
    --budget_usd 2.00
```

The runners are **resumable**: any experiment whose `<agent>_stdout.log`
already exists is skipped. Delete that log to force a re-run for a single
experiment.

---

## Output layout

After a run with `--input_path ./bench`:

```
bench/
├── project_001/
│   ├── c/...
│   ├── rust/...                       ← created by the agent
│   ├── claude_stdout.log              (or codex_stdout.log)
│   ├── claude_stderr.log              (or codex_stderr.log)
│   └── claude_run_summary.json        (or codex_run_summary.json)
└── ...
bench_claude_output/                   ← (or bench_codex_output/)
├── project_001/                       ← copy of project_001/rust/
└── ...
```

`claude_run_summary.json` example:

```json
{
  "dir_path": "/abs/path/bench/project_001",
  "model": "claude-opus-4-6",
  "session_id": "…",
  "returncode": 0,
  "timed_out": false,
  "budget_hit": false,
  "input_tokens": 12345,
  "cache_creation_input_tokens": 6789,
  "cache_read_input_tokens": 23456,
  "output_tokens": 4567,
  "total_tokens": 47157,
  "estimated_cost_usd": 0.1234,
  "final_cost_usd": 0.1241,
  "cost_usd": 0.1241
}
```

For Claude runs, `final_cost_usd` comes from the CLI's authoritative `result`
event when present and is preferred over the local `estimated_cost_usd`
computation. Codex does not emit a billed-cost field, so the Codex summary
only contains the estimate.

---

## Customizing the experiment

The two knobs you'll most often want to change live near the top of each
script.

In **`run_claude_code.py`**:

```python
PROMPT = (
    "Please convert the project in the C folder into Rust by following "
    "instructions from the AGENTS.md file in this directory."
)
MODEL = "claude-opus-4-6"       # or claude-sonnet-4-6, claude-haiku-4-5-20251001
```

In **`run_codex.py`**:

```python
PROMPT = "INSERT HIGH LEVEL CODING INSTRUCTION FOR THE EXPERIMENT HERE"
MODEL  = "gpt-5.4"              # or gpt-5.3-codex
```

If you change the workload to one that doesn't have a `c/` folder per
experiment, also update the directory filter:

```python
dirs = [str(p) for p in input_path.iterdir() if p.is_dir() and "c" in os.listdir(p)]
```

And the post-run harvest (currently hard-coded to copy each experiment's
`rust/` subtree):

```python
rust_path = Path(dire) / "rust"
```

Pricing tables in `MODEL_PRICING_PER_1M` should be updated to match current
[Anthropic](https://platform.claude.com/docs/en/about-claude/pricing) and
OpenAI pricing if you change models or want accurate cost estimates.

---

## Known caveats

- The runners pass `--dangerously-skip-permissions` (Claude) and
  `--full-auto -c sandbox_workspace_write.network_access=true` (Codex). Run
  them in a sandbox / VM you don't mind the agent freely writing to and
  hitting the network from.
- Token-usage parsing depends on the agent CLIs' current JSON schemas. If you
  upgrade `claude` or `codex` and the heartbeat starts showing zeros,
  inspect a fresh `<agent>_stdout.log` and update `_update_usage` accordingly.
- Heartbeat output is verbose (`[WAITING]` + `[USAGE]` once per second per
  worker). Redirect stdout to a file if you're running many workers.
