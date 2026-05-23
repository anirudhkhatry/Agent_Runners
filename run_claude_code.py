from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path



TIMEOUT_S = 6000000
PROMPT = (
    "Please convert the project in the C folder into Rust by following "
    "instructions from the AGENTS.md file in this directory."
)
MODEL = "claude-opus-4-6"
# Per-1M-token USD rates from
# https://platform.claude.com/docs/en/about-claude/pricing.
# Cache creation uses the 5-minute write rate even though Claude Code's
# stream-json sometimes labels its cache-creation tokens as
# ephemeral_1h_input_tokens — verified empirically against total_cost_usd
# from a Claude Code result event, which billed those tokens at the 5m rate.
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


class ClaudeRunMonitor:
    def __init__(self, dir_path: str, model: str):
        self.dir_path = dir_path
        self.model = model
        self.started_at_wall = time.time()
        self.stdout_log = open(
            os.path.join(dir_path, "claude_stdout.log"),
            "w",
            encoding="utf-8",
            buffering=1,
        )
        self.stderr_log = open(
            os.path.join(dir_path, "claude_stderr.log"),
            "w",
            encoding="utf-8",
            buffering=1,
        )
        self.lock = threading.Lock()
        # Cumulative token counters (summed across assistant turns).
        self.input_tokens = 0
        self.cache_creation_input_tokens = 0
        self.cache_read_input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        # Authoritative cost from the final `result` line, when present.
        self.final_cost_usd: float | None = None
        self.final_usage: dict | None = None
        self.session_id = None
        self._thread = None

    def start_stdout_reader(self, pipe) -> None:
        self._thread = threading.Thread(
            target=self._read_stdout,
            args=(pipe,),
            daemon=True,
        )
        self._thread.start()

    def _read_stdout(self, pipe) -> None:
        try:
            for line in pipe:
                self.stdout_log.write(line)
                self._update_usage(line)
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def _update_usage(self, line: str) -> None:
        line = line.strip()
        if not line:
            return

        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return

        msg_type = obj.get("type")

        if msg_type == "system" and obj.get("subtype") == "init":
            with self.lock:
                self.session_id = obj.get("session_id")
            return

        if msg_type == "assistant":
            message = obj.get("message") or {}
            usage = message.get("usage") if isinstance(message, dict) else None
            if not isinstance(usage, dict):
                return
            with self.lock:
                self.input_tokens += int(usage.get("input_tokens", 0) or 0)
                self.cache_creation_input_tokens += int(
                    usage.get("cache_creation_input_tokens", 0) or 0
                )
                self.cache_read_input_tokens += int(
                    usage.get("cache_read_input_tokens", 0) or 0
                )
                self.output_tokens += int(usage.get("output_tokens", 0) or 0)
                self.total_tokens = (
                    self.input_tokens
                    + self.cache_creation_input_tokens
                    + self.cache_read_input_tokens
                    + self.output_tokens
                )
            return

        if msg_type == "result":
            cost = obj.get("total_cost_usd")
            usage = obj.get("usage")
            with self.lock:
                if cost is not None:
                    try:
                        self.final_cost_usd = float(cost)
                    except (TypeError, ValueError):
                        pass
                if isinstance(usage, dict):
                    self.final_usage = usage
            return

    def snapshot(self) -> dict:
        with self.lock:
            # Prefer the authoritative usage block from the final `result`
            # event when present — per-turn assistant usage blocks omit some
            # output tokens (e.g. final wrap-up) that the result block
            # accounts for. Falls back to per-turn sums during the live run.
            if isinstance(self.final_usage, dict):
                input_t = int(self.final_usage.get("input_tokens", 0) or 0)
                cc_t = int(self.final_usage.get("cache_creation_input_tokens", 0) or 0)
                cr_t = int(self.final_usage.get("cache_read_input_tokens", 0) or 0)
                out_t = int(self.final_usage.get("output_tokens", 0) or 0)
            else:
                input_t = self.input_tokens
                cc_t = self.cache_creation_input_tokens
                cr_t = self.cache_read_input_tokens
                out_t = self.output_tokens
            estimated = estimate_cost_usd(
                self.model, input_t, cc_t, cr_t, out_t
            )
            cost = self.final_cost_usd if self.final_cost_usd is not None else estimated
            return {
                "model": self.model,
                "session_id": self.session_id,
                "input_tokens": input_t,
                "cache_creation_input_tokens": cc_t,
                "cache_read_input_tokens": cr_t,
                "output_tokens": out_t,
                "total_tokens": input_t + cc_t + cr_t + out_t,
                "estimated_cost_usd": estimated,
                "final_cost_usd": self.final_cost_usd,
                "cost_usd": cost,
            }

    def close(self) -> None:
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.stdout_log.close()
        self.stderr_log.close()


def run_claude_async(
    dir_path: str,
) -> tuple[subprocess.Popen[str] | None, ClaudeRunMonitor | None]:
    print(f"Starting Claude Code in background on {dir_path}", flush=True)
    monitor = ClaudeRunMonitor(dir_path, MODEL)

    cmd = [
        "claude",
        "-p",
        PROMPT,
        "--model",
        MODEL,
        "--output-format",
        "stream-json",
        "--verbose",
        "--dangerously-skip-permissions",
    ]

    popen_kwargs = dict(
        cwd=dir_path,
        stdout=subprocess.PIPE,
        stderr=monitor.stderr_log,
        stdin=subprocess.DEVNULL,
        text=True,
        bufsize=1,
        shell=False,
        close_fds=True,
    )

    if os.name == "nt":
        popen_kwargs["creationflags"] = 0x00000200
    else:
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
        if proc.stdout is None:
            raise RuntimeError("claude did not expose stdout for monitoring")
        monitor.start_stdout_reader(proc.stdout)
        return proc, monitor
    except Exception as e:
        print(f"Failed to start Claude Code on {dir_path}: {e}")
        monitor.close()
        return None, None


def kill_tree(proc: subprocess.Popen[str]) -> None:
    if os.name == "nt":
        try:
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    cache_creation_input_tokens: int,
    cache_read_input_tokens: int,
    output_tokens: int,
) -> float:
    pricing = MODEL_PRICING_PER_1M.get(model)
    if pricing is None:
        return 0.0
    return (
        input_tokens * pricing["input_tokens"]
        + cache_creation_input_tokens * pricing["cache_creation_input_tokens"]
        + cache_read_input_tokens * pricing["cache_read_input_tokens"]
        + output_tokens * pricing["output_tokens"]
    ) / 1_000_000


def wait_claude(
    proc: subprocess.Popen[str],
    monitor: ClaudeRunMonitor,
    timeout_s: int,
    budget_usd: float | None,
    poll_interval_s: float = 1.0,
) -> tuple[int | None, bool, bool]:
    started_at = time.monotonic()

    while True:
        print("[WAITING] Claude Code is still running...", flush=True)
        returncode = proc.poll()
        if returncode is not None:
            return returncode, False, False

        snapshot = monitor.snapshot()
        print(
            "[USAGE] "
            f"session_id={snapshot['session_id']} "
            f"input_tokens={snapshot['input_tokens']} "
            f"cache_creation_input_tokens={snapshot['cache_creation_input_tokens']} "
            f"cache_read_input_tokens={snapshot['cache_read_input_tokens']} "
            f"output_tokens={snapshot['output_tokens']} "
            f"total_tokens={snapshot['total_tokens']} "
            f"cost_usd={float(snapshot['cost_usd']):.6f}",
            flush=True,
        )
        if budget_usd is not None:
            if float(snapshot["cost_usd"]) >= budget_usd:
                print(
                    f"[BUDGET] {monitor.dir_path} reached about "
                    f"${float(snapshot['cost_usd']):.4f}; terminating...",
                    flush=True,
                )
                kill_tree(proc)
                return None, False, True

        if time.monotonic() - started_at >= timeout_s:
            print(
                f"[TIMEOUT] {monitor.dir_path} exceeded {timeout_s}s; terminating...",
                flush=True,
            )
            kill_tree(proc)
            return None, True, False

        time.sleep(poll_interval_s)


def write_run_summary(
    dir_path: str,
    monitor: ClaudeRunMonitor,
    returncode: int | None,
    timed_out: bool,
    budget_hit: bool,
) -> None:
    snapshot = monitor.snapshot()
    summary = {
        "dir_path": dir_path,
        "model": snapshot["model"],
        "session_id": snapshot["session_id"],
        "returncode": returncode,
        "timed_out": timed_out,
        "budget_hit": budget_hit,
        "input_tokens": snapshot["input_tokens"],
        "cache_creation_input_tokens": snapshot["cache_creation_input_tokens"],
        "cache_read_input_tokens": snapshot["cache_read_input_tokens"],
        "output_tokens": snapshot["output_tokens"],
        "total_tokens": snapshot["total_tokens"],
        "estimated_cost_usd": snapshot["estimated_cost_usd"],
        "final_cost_usd": snapshot["final_cost_usd"],
        "cost_usd": snapshot["cost_usd"],
    }
    with open(
        Path(dir_path) / "claude_run_summary.json", "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Claude Code on multiple directories."
    )
    parser.add_argument(
        "--input_path", type=str, required=True, help="Path to parent dir"
    )
    parser.add_argument(
        "--num_workers", type=int, default=4, help="Number of parallel workers"
    )
    parser.add_argument(
        "--timeout_s",
        type=int,
        default=TIMEOUT_S,
        help="Hard wall-clock timeout per experiment.",
    )
    parser.add_argument(
        "--budget_usd",
        type=float,
        default=None,
        help="Hard estimated USD budget per experiment. The run is killed once live usage reaches or exceeds this amount.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_path)
    timeout_s = args.timeout_s
    budget_usd = args.budget_usd

    dirs = [
        str(p) for p in input_path.iterdir() if p.is_dir() and "c" in os.listdir(p)
    ]
    filtered_dirs = []
    for dire in dirs:
        log_path = Path(dire) / "claude_stdout.log"
        if not log_path.exists():
            filtered_dirs.append(dire)

    def run_one(dire: str) -> None:
        proc, monitor = run_claude_async(dire)
        if not proc or not monitor:
            print(f"Failed to start Claude Code for {dire}")
            return

        try:
            returncode, timed_out, budget_hit = wait_claude(
                proc,
                monitor,
                timeout_s=timeout_s,
                budget_usd=budget_usd,
            )
            if budget_hit:
                print(f"[STOPPED] {dire} was stopped for exceeding the USD budget.")
            elif timed_out:
                print(f"[STOPPED] {dire} was stopped for exceeding the timeout.")
            else:
                print(f"[OK] {dire} finished with code {returncode}")
            write_run_summary(dire, monitor, returncode, timed_out, budget_hit)
        finally:
            monitor.close()

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        pool.map(run_one, filtered_dirs)

    
    output_path = input_path.parent / f"{input_path.name}_claude_output"
    if not output_path.exists():
        output_path.mkdir(parents=True)

    def ignore_pipes_and_symlinks(dir_path, contents):
        ignored = set(shutil.ignore_patterns("symlink")(dir_path, contents))
        for name in contents:
            try:
                if stat.S_ISFIFO(os.stat(os.path.join(dir_path, name)).st_mode):
                    ignored.add(name)
            except OSError:
                pass
        return ignored

    def copy_one(dire: str) -> None:
        rust_path = Path(dire) / "rust"
        output_dir = output_path / Path(dire).name
        if not output_dir.exists():
            shutil.copytree(rust_path, output_dir, ignore=ignore_pipes_and_symlinks)

    with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        pool.map(copy_one, dirs)
