#!/usr/bin/env python3
"""
run_function_translation.py

Translates a single C→Rust function from the RustRepoTrans benchmark using
Claude Code, then validates the result by splicing it into the project's
source tree and running cargo test.

Prerequisites:
    - RustRepoTrans repo cloned locally
    - `claude` CLI installed and authenticated  (npm install -g @anthropic-ai/claude-code)
    - Rust toolchain with cargo

Usage:
    python run_function_translation.py \\
        --repo_path /path/to/RustRepoTrans \\
        --function_id projects__deltachat-core__rust__chat__.rs__function__100 \\
        [--model claude-opus-4-6] \\
        [--budget_usd 0.50] \\
        [--timeout_s 120] \\
        [--output_dir ./translation_results]

The function_id matches the filename (without .txt) in:
    Evaluate/function_pair_with_identical_functionality/<project>/rust__c/
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TIMEOUT_S = 120  # per-translation wall-clock cap (seconds)
MODEL = "claude-opus-4-6"
MODEL_PRICING_PER_1M = {
    "claude-opus-4-6": {
        "input_tokens": 5.00,
        "cache_creation_input_tokens": 6.25,
        "cache_read_input_tokens": 0.50,
        "output_tokens": 25.00,
    },
    "claude-sonnet-4-6": {
        "input_tokens": 3.00,
        "cache_creation_input_tokens": 3.75,
        "cache_read_input_tokens": 0.30,
        "output_tokens": 15.00,
    },
    "claude-haiku-4-5-20251001": {
        "input_tokens": 1.00,
        "cache_creation_input_tokens": 1.25,
        "cache_read_input_tokens": 0.10,
        "output_tokens": 5.00,
    },
}


# ---------------------------------------------------------------------------
# Parsing the function ID
# ---------------------------------------------------------------------------

def parse_function_id(function_id: str) -> dict:
    """Break a RustRepoTrans function ID into its components.

    e.g. 'projects__deltachat-core__rust__chat__.rs__function__100'
    splits (on '__') to:
        ['projects', 'deltachat-core', 'rust', 'chat', '.rs', 'function', '100']
    """
    parts = function_id.split("__")
    if len(parts) < 7:
        raise ValueError(f"Unexpected function_id format: {function_id!r}")
    return {
        "project": parts[1],   # e.g. 'deltachat-core'
        "lang": parts[2],      # e.g. 'rust'
        "module": parts[3],    # e.g. 'chat'
        "number": parts[6],    # e.g. '100'
    }


# ---------------------------------------------------------------------------
# Loading benchmark data
# ---------------------------------------------------------------------------

def load_function_pair(repo_path: Path, function_id: str, source_lang: str = "c") -> tuple[str, str]:
    """Return (source_function, rust_function_full) for the given function ID.

    Files are under:
        Evaluate/function_pair_with_identical_functionality/<project>/rust__<source_lang>/

    File format:
        <function>...Rust function...</function>
        ------
        <function>...source function...</function>
    """
    info = parse_function_id(function_id)
    pair_file = (
        repo_path
        / "Evaluate"
        / "function_pair_with_identical_functionality"
        / info["project"]
        / f"{info['lang']}__{source_lang}"
        / f"{function_id}.txt"
    )
    if not pair_file.exists():
        raise FileNotFoundError(f"Function pair file not found: {pair_file}")

    content = pair_file.read_text(encoding="utf-8")
    parts = content.split("------")
    if len(parts) < 2:
        raise ValueError(f"Expected '------' delimiter in {pair_file}")

    tag_pattern = re.compile(r"<function>(.*?)</function>", re.DOTALL)

    rust_matches = tag_pattern.findall(parts[0])
    c_matches = tag_pattern.findall(parts[1])

    if not rust_matches or not c_matches:
        raise ValueError(
            f"Could not find <function>...</function> tags in {pair_file}"
        )

    rust_func = rust_matches[0].strip()
    c_func = c_matches[0].strip()
    return c_func, rust_func


def load_dependencies(repo_path: Path, function_id: str, source_lang: str = "c") -> tuple[str, str]:
    """Return (deps_body, imports) for the given function ID.

    Files are under:
        Evaluate/related_functions_and_datatypes_and_import/<project>/rust__<source_lang>/rust/

    File format:
        ...related functions and type declarations...
        ------
        ...use/import statements...
    """
    info = parse_function_id(function_id)
    dep_file = (
        repo_path
        / "Evaluate"
        / "related_functions_and_datatypes_and_import"
        / info["project"]
        / f"{info['lang']}__{source_lang}"
        / info["lang"]
        / f"{function_id}.txt"
    )
    if not dep_file.exists():
        raise FileNotFoundError(f"Dependencies file not found: {dep_file}")

    content = dep_file.read_text(encoding="utf-8")
    if "------" in content:
        halves = content.split("------", 1)
        return halves[0].strip(), halves[1].strip()
    return content.strip(), ""


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def extract_rust_signature(rust_func_full: str) -> str:
    """Return the Rust function signature (everything before the opening '{')."""
    for i, ch in enumerate(rust_func_full):
        if ch == "{":
            return rust_func_full[:i].rstrip()
    return rust_func_full.strip()


def extract_function_name(rust_signature: str) -> str:
    m = re.search(r"\bfn\s+(\w+)", rust_signature)
    if not m:
        raise ValueError(f"Cannot find function name in: {rust_signature!r}")
    return m.group(1)


def build_prompt(c_func: str, rust_signature: str, deps_body: str, imports: str) -> str:
    """Construct the RustRepoTrans-style translation prompt."""
    return (
        "Translate the given C function to Rust according to the Rust function "
        "signature, Rust function dependencies (including function and variable "
        "dependencies), data type declarations, and Rust function dependency "
        "libraries I provide (delimited with XML tags). "
        "Make sure to call the relevant Rust dependencies in the translated function.\n\n"
        f"<C function>\n{c_func}\n</C function>\n\n"
        f"<Rust function signature>\n{rust_signature}\n</Rust function signature>\n\n"
        "<Rust function dependencies, and data type declarations>\n"
        f"{deps_body}\n"
        "</Rust function dependencies, and data type declarations>\n\n"
        f"<Rust function dependency libraries>\n{imports}\n"
        "</Rust function dependency libraries>\n\n"
        "Respond with only the translated function. "
        "Wrap it in <translated_function> and </translated_function> tags."
    )


# ---------------------------------------------------------------------------
# Running Claude Code
# ---------------------------------------------------------------------------

def _estimate_cost(model: str, input_t: int, cc_t: int, cr_t: int, out_t: int) -> float:
    pricing = MODEL_PRICING_PER_1M.get(model)
    if pricing is None:
        return 0.0
    return (
        input_t * pricing["input_tokens"]
        + cc_t * pricing["cache_creation_input_tokens"]
        + cr_t * pricing["cache_read_input_tokens"]
        + out_t * pricing["output_tokens"]
    ) / 1_000_000


class TranslationMonitor:
    """Reads and parses Claude Code stream-json output from a background thread."""

    def __init__(self, model: str):
        self.model = model
        self.lock = threading.Lock()
        self.input_tokens = 0
        self.cache_creation_input_tokens = 0
        self.cache_read_input_tokens = 0
        self.output_tokens = 0
        self.final_cost_usd: float | None = None
        self.final_usage: dict | None = None
        self.result_text: str | None = None
        self.session_id: str | None = None
        self._thread: threading.Thread | None = None

    def start(self, pipe) -> None:
        self._thread = threading.Thread(
            target=self._read, args=(pipe,), daemon=True
        )
        self._thread.start()

    def _read(self, pipe) -> None:
        try:
            for line in pipe:
                self._parse(line)
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def _parse(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return

        t = obj.get("type")
        if t == "system" and obj.get("subtype") == "init":
            with self.lock:
                self.session_id = obj.get("session_id")

        elif t == "assistant":
            msg = obj.get("message") or {}
            usage = msg.get("usage") if isinstance(msg, dict) else None
            if isinstance(usage, dict):
                with self.lock:
                    self.input_tokens += int(usage.get("input_tokens", 0) or 0)
                    self.cache_creation_input_tokens += int(
                        usage.get("cache_creation_input_tokens", 0) or 0
                    )
                    self.cache_read_input_tokens += int(
                        usage.get("cache_read_input_tokens", 0) or 0
                    )
                    self.output_tokens += int(usage.get("output_tokens", 0) or 0)

        elif t == "result":
            with self.lock:
                cost = obj.get("total_cost_usd")
                if cost is not None:
                    try:
                        self.final_cost_usd = float(cost)
                    except (TypeError, ValueError):
                        pass
                usage = obj.get("usage")
                if isinstance(usage, dict):
                    self.final_usage = usage
                result = obj.get("result")
                if result is not None:
                    self.result_text = str(result)

    def snapshot(self) -> dict:
        with self.lock:
            if isinstance(self.final_usage, dict):
                it = int(self.final_usage.get("input_tokens", 0) or 0)
                cc = int(self.final_usage.get("cache_creation_input_tokens", 0) or 0)
                cr = int(self.final_usage.get("cache_read_input_tokens", 0) or 0)
                ot = int(self.final_usage.get("output_tokens", 0) or 0)
            else:
                it, cc, cr, ot = (
                    self.input_tokens,
                    self.cache_creation_input_tokens,
                    self.cache_read_input_tokens,
                    self.output_tokens,
                )
            est = _estimate_cost(self.model, it, cc, cr, ot)
            cost = self.final_cost_usd if self.final_cost_usd is not None else est
            return {
                "model": self.model,
                "session_id": self.session_id,
                "input_tokens": it,
                "cache_creation_input_tokens": cc,
                "cache_read_input_tokens": cr,
                "output_tokens": ot,
                "total_tokens": it + cc + cr + ot,
                "estimated_cost_usd": est,
                "final_cost_usd": self.final_cost_usd,
                "cost_usd": cost,
            }

    def join(self) -> None:
        if self._thread is not None:
            self._thread.join(timeout=5)


def _kill_tree(proc: subprocess.Popen) -> None:
    import signal as _signal
    if os.name == "nt":
        try:
            proc.send_signal(_signal.CTRL_BREAK_EVENT)
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    else:
        try:
            os.killpg(proc.pid, _signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, _signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


def run_translation(
    prompt: str,
    model: str,
    timeout_s: int,
    budget_usd: float | None,
) -> tuple[str | None, dict, bool, bool]:
    """Invoke Claude Code with the translation prompt.

    Returns (result_text, usage_snapshot, timed_out, budget_hit).
    """
    monitor = TranslationMonitor(model)
    cmd = [
        "claude", "-p", prompt,
        "--model", model,
        "--output-format", "stream-json",
        "--verbose",
        "--dangerously-skip-permissions",
    ]
    kwargs: dict = dict(
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        text=True,
        bufsize=1,
        shell=False,
        close_fds=True,
    )
    if os.name != "nt":
        kwargs["start_new_session"] = True
    else:
        kwargs["creationflags"] = 0x00000200

    proc = subprocess.Popen(cmd, **kwargs)
    monitor.start(proc.stdout)

    started = time.monotonic()
    timed_out = budget_hit = False

    while True:
        rc = proc.poll()
        if rc is not None:
            break

        snap = monitor.snapshot()
        print(
            f"[WAITING] output_tokens={snap['output_tokens']} "
            f"cost_usd={float(snap['cost_usd']):.4f}",
            flush=True,
        )

        if budget_usd is not None and float(snap["cost_usd"]) >= budget_usd:
            print(f"[BUDGET] reached ${snap['cost_usd']:.4f}; terminating...")
            _kill_tree(proc)
            budget_hit = True
            break

        if time.monotonic() - started >= timeout_s:
            print(f"[TIMEOUT] exceeded {timeout_s}s; terminating...")
            _kill_tree(proc)
            timed_out = True
            break

        time.sleep(1.0)

    monitor.join()
    return monitor.result_text, monitor.snapshot(), timed_out, budget_hit


# ---------------------------------------------------------------------------
# Extracting the translated function from agent output
# ---------------------------------------------------------------------------

def extract_translated_function(result_text: str) -> str | None:
    """Pull the Rust function body out of the agent's response.

    Tries, in order:
      1. <translated_function>...</translated_function> tags (as requested in prompt)
      2. ```rust ... ``` fenced code block
      3. Any ``` ... ``` fenced code block
      4. The raw response if it contains a Rust fn definition
    """
    if not result_text:
        return None

    m = re.search(
        r"<translated_function>(.*?)</translated_function>", result_text, re.DOTALL
    )
    if m:
        return m.group(1).strip()

    m = re.search(r"```rust\s*(.*?)```", result_text, re.DOTALL)
    if m:
        return m.group(1).strip()

    m = re.search(r"```\s*(.*?)```", result_text, re.DOTALL)
    if m:
        return m.group(1).strip()

    stripped = result_text.strip()
    if re.search(r"\bfn\s+\w+", stripped):
        return stripped

    return None


# ---------------------------------------------------------------------------
# Splicing the translated function into the source tree
# ---------------------------------------------------------------------------

def find_source_file(repo_path: Path, function_id: str) -> Path:
    """Return the path to the Rust source file that contains the target function.

    The function ID encodes the path relative to the project's rust/ root.
    e.g. 'projects__iceberg__rust__crates__iceberg__src__scan__.rs__function__7'
    → rust/crates/iceberg/src/scan.rs

    For some projects (e.g. deltachat-core) the src/ prefix is omitted from the
    ID, so we fall back to prepending src/ if the direct path doesn't exist.
    """
    info = parse_function_id(function_id)
    parts = function_id.split("__")
    # Find the '.rs' sentinel — everything between lang (index 2) and '.rs' is the path
    rs_index = next(i for i, p in enumerate(parts) if p == ".rs")
    path_components = parts[3:rs_index]  # e.g. ['crates', 'iceberg', 'src', 'scan']
    filename = path_components[-1] + ".rs"
    subdirs = path_components[:-1]

    project_root = repo_path / "Evaluate" / "projects" / info["project"] / info["lang"]

    # Try the path as encoded in the ID
    candidate = project_root.joinpath(*subdirs) / filename
    if candidate.exists():
        return candidate

    # Fallback: prepend src/ (for IDs that omit it, e.g. deltachat-core)
    candidate_src = project_root / "src" / candidate.relative_to(project_root)
    if candidate_src.exists():
        return candidate_src

    raise FileNotFoundError(
        f"Source file not found: tried\n  {candidate}\n  {candidate_src}"
    )


def replace_function_in_source(
    source_file: Path, function_name: str, new_function: str
) -> str:
    """Replace a named function in a Rust source file.

    Finds the function by 'fn <name>', walks back to include any leading
    #[...] attributes, then uses brace-depth tracking to locate the closing '}'.
    Returns the original file content so it can be restored later.

    Note: brace counting is naive (ignores strings/comments) but works for
    well-formed Rust source.
    """
    original = source_file.read_text(encoding="utf-8")
    lines = original.splitlines(keepends=True)

    fn_pattern = re.compile(r"\bfn\s+" + re.escape(function_name) + r"\s*[(<]")
    fn_line = None
    for i, line in enumerate(lines):
        if fn_pattern.search(line):
            fn_line = i
            break

    if fn_line is None:
        raise ValueError(
            f"Function '{function_name}' not found in {source_file}"
        )

    # Walk back to include any directly preceding #[...] attribute lines.
    start = fn_line
    for i in range(fn_line - 1, -1, -1):
        if lines[i].strip().startswith("#["):
            start = i
        else:
            break

    # Walk forward to find the closing '}' via brace-depth tracking.
    depth = 0
    opened = False
    end = fn_line
    for i in range(fn_line, len(lines)):
        for ch in lines[i]:
            if ch == "{":
                depth += 1
                opened = True
            elif ch == "}":
                depth -= 1
        if opened and depth == 0:
            end = i
            break

    before = "".join(lines[:start])
    after = "".join(lines[end + 1:])
    source_file.write_text(before + new_function + "\n" + after, encoding="utf-8")
    return original


# ---------------------------------------------------------------------------
# Running cargo test
# ---------------------------------------------------------------------------

def run_cargo_test(
    cargo_dir: Path, timeout_s: int = 600
) -> tuple[bool, str, str]:
    """Run 'cargo test' and return (passed, stdout, stderr).

    deltachat-core reports test results in stderr ("Summary [...]");
    most other projects use stdout ("test result: ok").
    """
    try:
        result = subprocess.run(
            ["cargo", "test"],
            cwd=cargo_dir,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        stdout, stderr = result.stdout, result.stderr
        passed = (
            "test result: ok" in stdout
            or "test result: ok" in stderr
            or (
                "Summary" in stderr
                and "FAILED" not in stderr
                and result.returncode == 0
            )
        )
        return passed, stdout, stderr
    except subprocess.TimeoutExpired:
        return False, "", f"cargo test timed out after {timeout_s}s"
    except FileNotFoundError:
        return False, "", "cargo not found on PATH"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Translate a single C→Rust function from the RustRepoTrans benchmark "
            "using Claude Code, then validate with cargo test."
        )
    )
    parser.add_argument(
        "--repo_path",
        required=True,
        help="Path to the cloned RustRepoTrans repository.",
    )
    parser.add_argument(
        "--function_id",
        required=True,
        help=(
            "Function ID matching the .txt filename, e.g. "
            "projects__deltachat-core__rust__chat__.rs__function__100"
        ),
    )
    parser.add_argument(
        "--model",
        default=MODEL,
        help=f"Claude model to use (default: {MODEL}).",
    )
    parser.add_argument(
        "--timeout_s",
        type=int,
        default=TIMEOUT_S,
        help=f"Hard wall-clock cap for the translation call (default: {TIMEOUT_S}s).",
    )
    parser.add_argument(
        "--budget_usd",
        type=float,
        default=None,
        help="Hard USD cap for the translation call.",
    )
    parser.add_argument(
        "--cargo_test_timeout_s",
        type=int,
        default=600,
        help="Timeout for cargo test (default: 600s).",
    )
    parser.add_argument(
        "--output_dir",
        default="./translation_results",
        help="Directory to write the translated function and result summary.",
    )
    args = parser.parse_args()

    repo_path = Path(args.repo_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fid = args.function_id

    # --- Load benchmark data ------------------------------------------------
    print(f"[LOAD] Function pair:   {fid}")
    c_func, rust_func_full = load_function_pair(repo_path, fid)
    rust_signature = extract_rust_signature(rust_func_full)
    function_name = extract_function_name(rust_signature)
    print(f"[LOAD] Function name:   {function_name}")

    print(f"[LOAD] Dependencies:    loading...")
    deps_body, imports = load_dependencies(repo_path, fid)

    # --- Build prompt -------------------------------------------------------
    prompt = build_prompt(c_func, rust_signature, deps_body, imports)
    print(f"[PROMPT] {len(prompt)} chars")

    # Save ground-truth and prompt for reference
    (output_dir / f"{fid}_ground_truth.rs").write_text(rust_func_full, encoding="utf-8")
    (output_dir / f"{fid}_prompt.txt").write_text(prompt, encoding="utf-8")

    # --- Run Claude Code ----------------------------------------------------
    print(f"[RUN] Calling Claude Code ({args.model})...")
    result_text, usage, timed_out, budget_hit = run_translation(
        prompt, args.model, args.timeout_s, args.budget_usd
    )

    if timed_out or budget_hit:
        reason = "timed_out" if timed_out else "budget_hit"
        print(f"[STOPPED] Translation stopped: {reason}")

    # --- Extract translated function ----------------------------------------
    translated_func = extract_translated_function(result_text) if result_text else None
    if not translated_func:
        print("[ERROR] Could not extract a Rust function from the agent's response.")
        print("[ERROR] Raw response saved to output_dir for inspection.")
        if result_text:
            (output_dir / f"{fid}_raw_response.txt").write_text(
                result_text, encoding="utf-8"
            )
        summary = {
            "function_id": fid,
            "function_name": function_name,
            "extraction_failed": True,
            "timed_out": timed_out,
            "budget_hit": budget_hit,
            "test_passed": False,
            "usage": usage,
        }
        (output_dir / f"{fid}_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        raise SystemExit(1)

    print(f"[OK] Translated function extracted ({len(translated_func)} chars)")
    translated_path = output_dir / f"{fid}_translated.rs"
    translated_path.write_text(translated_func, encoding="utf-8")
    print(f"[SAVE] Written to {translated_path}")

    # --- Splice into source tree and run tests ------------------------------
    source_file = find_source_file(repo_path, fid)
    cargo_dir = source_file.parent.parent  # src/ -> rust/
    print(f"[SPLICE] {source_file}")

    original_content = replace_function_in_source(
        source_file, function_name, translated_func
    )

    print(f"[TEST] Running cargo test in {cargo_dir} ...")
    test_passed, test_stdout, test_stderr = run_cargo_test(
        cargo_dir, timeout_s=args.cargo_test_timeout_s
    )

    # --- Restore original source --------------------------------------------
    source_file.write_text(original_content, encoding="utf-8")
    print(f"[RESTORE] {source_file} restored.")

    # --- Write summary ------------------------------------------------------
    summary = {
        "function_id": fid,
        "function_name": function_name,
        "timed_out": timed_out,
        "budget_hit": budget_hit,
        "extraction_failed": False,
        "test_passed": test_passed,
        "translated_function_path": str(translated_path),
        "ground_truth_path": str(output_dir / f"{fid}_ground_truth.rs"),
        "usage": usage,
        # Truncate test output to keep the file readable
        "test_stdout_tail": test_stdout[-3000:],
        "test_stderr_tail": test_stderr[-3000:],
    }
    summary_path = output_dir / f"{fid}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print()
    print(f"[DONE]   Test passed : {test_passed}")
    print(f"         Cost        : ${usage['cost_usd']:.4f}")
    print(f"         Summary     : {summary_path}")
