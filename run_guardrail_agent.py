#!/usr/bin/env python3
"""
run_guardrail_agent.py

Agentic C→Rust translation loop using the Anthropic API (tool_use).

The agent is given a function pair from RustRepoTrans and a menu of five tools:
  translate_function      — submit a Rust translation; checks syntax with rustc --parse-only
  check_interface         — verify the translation's signature matches a spec
  generate_unit_tests     — write and run #[test] functions in the full project
  generate_property_tests — write and run proptest tests in the full project
  submit                  — finalize the translation

Compilation checks (translate_function) use rustc --parse-only: fast, no
dependencies required. Test tools splice into the real project source tree so
tests run against the genuine type environment; the first test run may be slow
while cargo warms its build cache.

Prerequisites:
    pip install anthropic
    rustc and cargo on PATH

Auth: set ANTHROPIC_API_KEY, or rely on ~/.claude/settings.json.

Usage:
    python run_guardrail_agent.py \\
        --repo_path ./RustRepoTrans \\
        --function_id projects__deltachat-core__rust__chat__.rs__function__100 \\
        [--model claude-opus-4-6] [--max_steps 10] [--output_dir ./guardrail_results]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

try:
    import anthropic
except ImportError:
    print("anthropic package not installed. Run: pip install anthropic")
    sys.exit(1)

sys.path.insert(0, str(Path(__file__).parent))
from run_function_translation import (
    parse_function_id,
    load_function_pair,
    load_dependencies,
    extract_rust_signature,
    extract_function_name,
    find_source_file,
    replace_function_in_source,
    run_cargo_test,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL = "claude-opus-4-6"
MAX_STEPS = 10
TEST_MODULE_MARKER = "// __AGENT_GUARDRAIL_TESTS__"

SYSTEM_PROMPT = """\
You are a code migration agent specializing in C-to-Rust translation.

You will be given a C function along with the expected Rust function signature \
and relevant Rust dependencies. Your goal is to produce a correct Rust \
translation, verified by guardrails you choose.

Available tools:
- translate_function: Submit a Rust translation. Checks that the code is \
syntactically valid Rust (rustfmt). Does NOT do full type-checking. \
Call this first, and again whenever you revise the translation.
- generate_interface: Generate and store a Rust function signature inferred \
from the C source. The stored interface can be referenced when writing the \
full translation or tests.
- type_check: Splice the current translation into the real project and run \
cargo check. Catches type errors, borrow checker violations, and lifetime \
issues that syntax checking cannot detect.
- generate_unit_tests: Write #[test] or #[tokio::test] functions. Tests run \
inside the real project, so all project types and utilities are available. \
The first test run may take a minute while the build cache warms.
- generate_property_tests: Write proptest property tests. Same environment \
as generate_unit_tests.
- submit: Finalize the translation when you are satisfied.

Guidelines:
1. Choose guardrails based on the function's complexity and your confidence.
2. If a guardrail fails, revise the translation and call translate_function again.
3. Call submit once you are confident the translation is correct.\
"""

# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "translate_function",
        "description": (
            "Submit a Rust implementation of the target function. "
            "Checks that the code is syntactically valid Rust using "
            "rustfmt (fast, no dependency resolution). "
            "Returns OK or syntax errors."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "rust_code": {
                    "type": "string",
                    "description": "Complete Rust function including the fn signature.",
                }
            },
            "required": ["rust_code"],
        },
    },
    {
        "name": "generate_interface",
        "description": (
            "Generate and store a Rust function signature inferred from the C source. "
            "The stored interface can then be referenced when writing the full translation or tests. "
            "Returns the stored interface."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "signature": {
                    "type": "string",
                    "description": (
                        "The Rust function signature you have inferred "
                        "(everything up to but not including the opening '{')."
                    ),
                }
            },
            "required": ["signature"],
        },
    },
    {
        "name": "type_check",
        "description": (
            "Splice the current translation into the real project and run cargo check. "
            "Catches type errors, borrow checker violations, and lifetime issues that "
            "syntax checking cannot detect. Requires translate_function to have been called first."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "generate_unit_tests",
        "description": (
            "Write Rust unit tests and run them inside the real project. "
            "All project types, imports, and test utilities are available. "
            "Provide one or more #[test] or #[tokio::test] functions. "
            "Do not include the surrounding mod block — it is added automatically. "
            "The first run may be slow while the build cache warms."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "test_code": {
                    "type": "string",
                    "description": "Test function(s), without the enclosing mod or use super::*.",
                }
            },
            "required": ["test_code"],
        },
    },
    {
        "name": "generate_property_tests",
        "description": (
            "Write proptest property-based tests and run them inside the real project. "
            "proptest is available as a dev-dependency. "
            "Do not include the surrounding mod block — it is added automatically."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "test_code": {
                    "type": "string",
                    "description": "Proptest code, without the enclosing mod or use super::*.",
                }
            },
            "required": ["test_code"],
        },
    },
    {
        "name": "submit",
        "description": "Finalize the translation when you are satisfied with it and its guardrails.",
        "input_schema": {
            "type": "object",
            "properties": {
                "rust_code": {
                    "type": "string",
                    "description": "Final Rust function implementation.",
                },
                "rationale": {
                    "type": "string",
                    "description": "Translation approach and choice of guardrails.",
                },
            },
            "required": ["rust_code", "rationale"],
        },
    },
]

# ---------------------------------------------------------------------------
# Subprocess helper
# ---------------------------------------------------------------------------


def _run_subprocess(cmd: list[str], cwd: Path, timeout_s: int) -> tuple[int, str]:
    try:
        r = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout_s
        )
        return r.returncode, (r.stdout + r.stderr)
    except subprocess.TimeoutExpired:
        return 1, f"Timed out after {timeout_s}s"
    except FileNotFoundError:
        return 1, f"Command not found: {cmd[0]}"


# ---------------------------------------------------------------------------
# Guardrail runners
# ---------------------------------------------------------------------------


def _run_syntax_check(function_code: str, timeout_s: int = 15) -> tuple[bool, str]:
    """Check that function_code is syntactically valid Rust (no type resolution).

    Uses rustfmt --check, which parses the file and reports syntax errors without
    requiring dependency resolution. rustfmt is included in the standard rustup toolchain.
    """
    with tempfile.NamedTemporaryFile(suffix=".rs", mode="w", delete=False) as f:
        f.write(function_code)
        tmp = Path(f.name)
    try:
        rc, out = _run_subprocess(
            ["rustfmt", "--edition", "2021", "--check", str(tmp)],
            tmp.parent,
            timeout_s,
        )
        # rustfmt exit codes: 0 = already formatted, 1 = would reformat (still valid syntax),
        # 2 = parse error. Treat 0 and 1 as syntax OK.
        if rc in (0, 1):
            return True, "Syntax OK"
        return False, out
    finally:
        tmp.unlink(missing_ok=True)


def _run_project_type_check(
    source_file: Path,
    original_content: str,
    function_name: str,
    translation: str,
    cargo_dir: Path,
    timeout_s: int = 120,
) -> tuple[bool, str]:
    """Splice translation into the project and run cargo check, restore."""
    replace_function_in_source(source_file, function_name, translation)
    try:
        rc, out = _run_subprocess(["cargo", "check"], cargo_dir, timeout_s)
        return rc == 0, out
    finally:
        source_file.write_text(original_content, encoding="utf-8")


def _wrap_test_module(test_code: str) -> str:
    return (
        f"\n{TEST_MODULE_MARKER}\n"
        "#[cfg(test)]\n"
        "mod agent_guardrail_tests {\n"
        "    use super::*;\n"
        f"{test_code}\n"
        "}\n"
    )


def _run_project_tests(
    source_file: Path,
    original_content: str,
    function_name: str,
    translation: str,
    test_code: str,
    cargo_dir: Path,
    timeout_s: int = 600,
) -> tuple[bool, str]:
    """Splice translation + test module into the project, run cargo test, restore."""
    replace_function_in_source(source_file, function_name, translation)
    with_translation = source_file.read_text(encoding="utf-8")
    source_file.write_text(with_translation + _wrap_test_module(test_code), encoding="utf-8")
    try:
        rc, out = _run_subprocess(
            ["cargo", "test", "agent_guardrail_tests"],
            cargo_dir,
            timeout_s,
        )
        return rc == 0, out
    finally:
        source_file.write_text(original_content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Agent session
# ---------------------------------------------------------------------------


class AgentSession:
    def __init__(self, repo_path: Path, function_id: str):
        self.repo_path = repo_path
        self.function_id = function_id

        self.c_func, self.rust_func_full = load_function_pair(repo_path, function_id)
        self.deps_body, self.imports = load_dependencies(repo_path, function_id)
        self.rust_signature = extract_rust_signature(self.rust_func_full)
        self.function_name = extract_function_name(self.rust_signature)

        self.source_file = find_source_file(repo_path, function_id)
        self.original_content = self.source_file.read_text(encoding="utf-8")
        self.cargo_dir = self.source_file.parent.parent  # src/ -> project root

        self.generated_interface: str | None = None
        self.current_translation: str | None = None
        self.done = False
        self.final_translation: str | None = None
        self.final_rationale: str | None = None

        self.tool_calls_log: list[dict] = []
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0

    def restore_source(self) -> None:
        self.source_file.write_text(self.original_content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------


def _execute_translate_function(session: AgentSession, inputs: dict) -> str:
    rust_code = inputs["rust_code"].strip()
    session.current_translation = rust_code
    ok, out = _run_syntax_check(rust_code)
    if ok:
        return "SYNTAX CHECK: OK"
    return f"SYNTAX CHECK: FAILED\n\n{out.strip()}"


def _execute_generate_interface(session: AgentSession, inputs: dict) -> str:
    proposed = re.sub(r"\s+", " ", inputs["signature"].strip())
    session.generated_interface = proposed
    return f"INTERFACE STORED: {proposed}"


def _trim_cargo_output(out: str) -> str:
    """Return only compiler errors and agent_guardrail_tests lines."""
    lines = out.splitlines()
    kept = []
    for line in lines:
        # Keep compiler errors and source locations
        if re.match(r"^error", line) or re.match(r"^\s+-->\s", line) or re.match(r"^\s+\|\s", line):
            kept.append(line)
        # Keep agent guardrail test result lines
        elif "agent_guardrail_tests" in line:
            kept.append(line)
        # Keep panic/assertion failure messages
        elif "panicked at" in line or re.match(r"^thread '", line) or "assertion" in line.lower():
            kept.append(line)
        # Keep the summary line
        elif re.match(r"^test result:", line):
            kept.append(line)
    return "\n".join(kept).strip()


def _execute_type_check(session: AgentSession) -> str:
    if session.current_translation is None:
        return "ERROR: No translation yet. Call translate_function first."
    print("        (splicing into project and running cargo check)", flush=True)
    passed, out = _run_project_type_check(
        session.source_file,
        session.original_content,
        session.function_name,
        session.current_translation,
        session.cargo_dir,
    )
    if passed:
        return "TYPE CHECK: OK"
    # Filter to just error lines
    errors = "\n".join(
        l for l in out.splitlines()
        if re.match(r"^error", l) or re.match(r"^\s+-->\s", l) or re.match(r"^\s+\|\s", l)
    ).strip()
    return f"TYPE CHECK: FAILED\n\n{errors}"


def _execute_run_tests(session: AgentSession, inputs: dict) -> str:
    if session.current_translation is None:
        return "ERROR: No translation yet. Call translate_function first."
    print("        (splicing into project and running cargo test — may be slow on first run)",
          flush=True)
    passed, out = _run_project_tests(
        session.source_file,
        session.original_content,
        session.function_name,
        session.current_translation,
        inputs["test_code"].strip(),
        session.cargo_dir,
    )
    return f"TESTS: {'PASSED' if passed else 'FAILED'}\n\n{_trim_cargo_output(out)}"


def execute_tool(name: str, inputs: dict, session: AgentSession) -> str:
    ts = time.time()
    if name == "translate_function":
        result = _execute_translate_function(session, inputs)
    elif name == "generate_interface":
        result = _execute_generate_interface(session, inputs)
    elif name == "type_check":
        result = _execute_type_check(session)
    elif name in ("generate_unit_tests", "generate_property_tests"):
        result = _execute_run_tests(session, inputs)
    elif name == "submit":
        session.final_translation = inputs["rust_code"].strip()
        session.final_rationale = inputs.get("rationale", "")
        session.done = True
        result = "Translation submitted."
    else:
        result = f"ERROR: Unknown tool '{name}'"

    session.tool_calls_log[-1]["result"] = result
    session.tool_calls_log[-1]["duration_s"] = round(time.time() - ts, 2)
    return result


# ---------------------------------------------------------------------------
# Task message + agentic loop
# ---------------------------------------------------------------------------


def build_task_message(session: AgentSession) -> str:
    return (
        "Here is your translation task.\n\n"
        f"<C function>\n{session.c_func}\n</C function>\n\n"
        "<Rust function dependencies and data type declarations>\n"
        f"{session.deps_body}\n"
        "</Rust function dependencies and data type declarations>\n\n"
        f"<Rust function dependency libraries>\n{session.imports}\n"
        "</Rust function dependency libraries>\n\n"
        "Translate the C function to Rust. Use the tools available to verify "
        "the translation. Call submit when you are satisfied."
    )


def run_agent(
    session: AgentSession,
    client: anthropic.Anthropic,
    model: str,
    max_steps: int,
) -> None:
    messages: list[dict] = [{"role": "user", "content": build_task_message(session)}]

    for step in range(1, max_steps + 1):
        print(f"[STEP {step}] Calling API...", flush=True)

        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        session.total_input_tokens += response.usage.input_tokens
        session.total_output_tokens += response.usage.output_tokens

        if response.stop_reason == "end_turn":
            print("[DONE] Agent finished without calling submit.", flush=True)
            break

        reasoning = " ".join(
            b.text for b in response.content if b.type == "text"
        ).strip()

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue

            print(f"[TOOL]  {block.name}", flush=True)

            session.tool_calls_log.append(
                {
                    "step": step,
                    "tool": block.name,
                    "inputs": block.input,
                    "agent_reasoning": reasoning,
                    "timestamp": time.time(),
                    "result": None,
                    "duration_s": None,
                }
            )

            result_text = execute_tool(block.name, block.input, session)
            print(
                f"        → {result_text[:120].replace(chr(10), ' ')}",
                flush=True,
            )

            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result_text,
                }
            )

            if session.done:
                break

        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": tool_results})

        if session.done:
            print("[DONE] Agent submitted a translation.", flush=True)
            break
    else:
        print(f"[STOPPED] Reached max_steps={max_steps}.", flush=True)


# ---------------------------------------------------------------------------
# Cost estimation
# ---------------------------------------------------------------------------

_PRICING_PER_1M = {
    "claude-opus-4-6":           {"input": 5.00,  "output": 25.00},
    "claude-sonnet-4-6":         {"input": 3.00,  "output": 15.00},
    "claude-haiku-4-5-20251001": {"input": 1.00,  "output":  5.00},
}


def _estimate_cost(model: str, in_tok: int, out_tok: int) -> float:
    p = _PRICING_PER_1M.get(model)
    if not p:
        return 0.0
    return (in_tok * p["input"] + out_tok * p["output"]) / 1_000_000


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_one(fid: str, repo_path: Path, output_dir: Path, client: anthropic.Anthropic, model: str, max_steps: int) -> dict:
    """Run the agent on a single function. Returns a result summary dict."""
    print(f"\n{'='*70}", flush=True)
    print(f"[LOAD] {fid}", flush=True)
    session = AgentSession(repo_path, fid)
    print(f"[LOAD] Function : {session.function_name}", flush=True)
    print(f"[LOAD] Source   : {session.source_file}", flush=True)

    (output_dir / f"{fid}_ground_truth.rs").write_text(
        session.rust_func_full, encoding="utf-8"
    )

    # --- Run ----------------------------------------------------------------
    start = time.time()
    try:
        run_agent(session, client, model, max_steps)
    finally:
        session.restore_source()

    elapsed = time.time() - start
    session.total_cost_usd = _estimate_cost(
        model, session.total_input_tokens, session.total_output_tokens
    )

    # --- Ground-truth validation --------------------------------------------
    final_test_passed: bool | None = None
    final_test_output: str | None = None
    if session.final_translation:
        print("[VALIDATE] Splicing final translation and running cargo test ...", flush=True)
        try:
            replace_function_in_source(
                session.source_file, session.function_name, session.final_translation
            )
            passed, stdout, stderr = run_cargo_test(session.cargo_dir, timeout_s=600)
            final_test_passed = passed
            final_test_output = (stdout + stderr).strip()
            print(f"[VALIDATE] {'PASSED' if passed else 'FAILED'}", flush=True)
        finally:
            session.restore_source()

    # --- Save ---------------------------------------------------------------
    if session.final_translation:
        (output_dir / f"{fid}_translated.rs").write_text(
            session.final_translation, encoding="utf-8"
        )

    summary = {
        "function_id": fid,
        "function_name": session.function_name,
        "model": model,
        "elapsed_s": round(elapsed, 1),
        "num_steps": len(session.tool_calls_log),
        "submitted": session.done,
        "generated_interface": session.generated_interface,
        "final_test_passed": final_test_passed,
        "final_test_output": final_test_output,
        "final_translation": session.final_translation,
        "final_rationale": session.final_rationale,
        "total_input_tokens": session.total_input_tokens,
        "total_output_tokens": session.total_output_tokens,
        "total_cost_usd": round(session.total_cost_usd, 4),
        "tool_calls": session.tool_calls_log,
    }
    summary_path = output_dir / f"{fid}_session.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[DONE]  Steps      : {len(session.tool_calls_log)}", flush=True)
    print(f"        Submitted  : {session.done}", flush=True)
    print(f"        Tests pass : {final_test_passed}", flush=True)
    print(f"        Cost       : ${session.total_cost_usd:.4f}", flush=True)
    print(f"        Tools used : {[t['tool'] for t in session.tool_calls_log]}", flush=True)

    return summary


def _list_all_function_ids(repo_path: Path) -> list[str]:
    pairs_dir = repo_path / "Evaluate" / "function_pair_with_identical_functionality"
    return [p.stem for p in pairs_dir.rglob("*.txt") if p.parent.name == "rust__c"]


if __name__ == "__main__":
    import random

    parser = argparse.ArgumentParser(
        description="Agentic C→Rust translation with guardrail tools (Anthropic API)."
    )
    parser.add_argument("--repo_path", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--function_ids", nargs="+",
        help="One or more explicit function IDs.",
    )
    group.add_argument(
        "--n", type=int,
        help="Run N randomly sampled functions from the benchmark.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for --n sampling.")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max_steps", type=int, default=MAX_STEPS)
    parser.add_argument("--output_dir", default="./guardrail_results")
    args = parser.parse_args()

    # --- Auth ---------------------------------------------------------------
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("No API key. Set ANTHROPIC_API_KEY.", file=sys.stderr)
        sys.exit(1)

    base_url = os.environ.get("ANTHROPIC_BASE_URL")
    client = anthropic.Anthropic(
        api_key=os.environ["ANTHROPIC_API_KEY"],
        **({"base_url": base_url} if base_url else {}),
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    repo_path = Path(args.repo_path)

    if args.function_ids:
        function_ids = args.function_ids
    else:
        all_ids = _list_all_function_ids(repo_path)
        rng = random.Random(args.seed)
        function_ids = rng.sample(all_ids, min(args.n, len(all_ids)))
        print(f"[SAMPLE] Sampled {len(function_ids)} functions (seed={args.seed})", flush=True)
        for fid in function_ids:
            print(f"         {fid}", flush=True)

    # --- Run all functions sequentially -------------------------------------
    results = []
    for fid in function_ids:
        try:
            result = run_one(fid, repo_path, output_dir, client, args.model, args.max_steps)
            results.append(result)
        except Exception as e:
            print(f"[ERROR] {fid}: {e}", flush=True)
            results.append({"function_id": fid, "error": str(e)})

    # --- Final summary ------------------------------------------------------
    print(f"\n{'='*70}")
    print(f"SUMMARY  ({len(results)} functions, model={args.model})")
    print(f"{'='*70}")
    total_cost = 0.0
    for r in results:
        if "error" in r:
            print(f"  ERROR      {r['function_id']}: {r['error']}")
            continue
        passed_str = "PASS" if r["final_test_passed"] else ("FAIL" if r["final_test_passed"] is False else "N/A ")
        tools = [t["tool"] for t in r.get("tool_calls", [])]
        total_cost += r.get("total_cost_usd", 0)
        print(
            f"  {passed_str}  steps={r['num_steps']:<3} cost=${r['total_cost_usd']:.3f}"
            f"  tools={tools}"
            f"  {r['function_name']} ({r['function_id'].split('__')[-1]})"
        )
    print(f"{'='*70}")
    print(f"  Total cost: ${total_cost:.4f}")
