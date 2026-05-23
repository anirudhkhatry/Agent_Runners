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

# This experiment assumes that you would create a AGENTS.md file with detailed instructions for the coding task, and that the prompt would be something like "Read AGENTS.md and implement the required code". You can modify the PROMPT variable to change this instruction. The experiment will run Codex on each subdirectory of the input path. 

TIMEOUT_S = 6000000
PROMPT = "INSERT HIGH LEVEL CODING INSTRUCTION FOR THE EXPERIMENT HERE"
MODEL = "gpt-5.4"
MODEL_PRICING_PER_1M = {
    "gpt-5.4": {
        "input_tokens": 2.50,
        "cached_input_tokens": 0.25,
        "output_tokens": 15.00,
    },
    "gpt-5.3-codex": {
        "input_tokens": 1.75,
        "cached_input_tokens": 0.175,
        "output_tokens": 14.00,
    },
}


class CodexRunMonitor:
    def __init__(self, dir_path: str, model: str):
        self.dir_path = dir_path
        self.model = model
        self.started_at_wall = time.time()
        self.rollout_root = Path.home() / ".codex" / "sessions"
        self.rollout_path: Path | None = None
        self.rollout_offset = 0
        self.stdout_log = open(
            os.path.join(dir_path, "codex_stdout.log"),
            "w",
            encoding="utf-8",
            buffering=1,
        )
        self.stderr_log = open(
            os.path.join(dir_path, "codex_stderr.log"),
            "w",
            encoding="utf-8",
            buffering=1,
        )
        self.lock = threading.Lock()
        self.total_tokens = 0
        self.input_tokens = 0
        self.cached_input_tokens = 0
        self.output_tokens = 0
        self.reasoning_output_tokens = 0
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

        if obj.get("type") == "session_meta":
            payload = obj.get("payload") or {}
            if not isinstance(payload, dict):
                return
            with self.lock:
                self.session_id = payload.get("id")
            return

        if obj.get("type") != "event_msg":
            return

        payload = obj.get("payload") or {}
        if not isinstance(payload, dict):
            return
        if payload.get("type") != "token_count":
            return

        info = payload.get("info") or {}
        if not isinstance(info, dict):
            return
        totals = info.get("total_token_usage") or {}
        if not isinstance(totals, dict):
            return
        with self.lock:
            self.input_tokens = int(totals.get("input_tokens", 0))
            self.cached_input_tokens = int(totals.get("cached_input_tokens", 0))
            self.output_tokens = int(totals.get("output_tokens", 0))
            self.reasoning_output_tokens = int(totals.get("reasoning_output_tokens", 0))
            self.total_tokens = int(totals.get("total_tokens", 0))

    def refresh_usage(self) -> None:
        if self.rollout_path is None:
            self.rollout_path = self._find_rollout_path()
            if self.rollout_path is not None:
                self.rollout_offset = 0

        if self.rollout_path is None:
            return

        try:
            with self.rollout_path.open("r", encoding="utf-8") as f:
                f.seek(self.rollout_offset)
                for line in f:
                    self._update_usage(line)
                self.rollout_offset = f.tell()
        except OSError:
            return

    def _find_rollout_path(self) -> Path | None:
        if not self.rollout_root.exists():
            return None

        candidates: list[tuple[float, Path]] = []
        for path in self.rollout_root.rglob("rollout-*.jsonl"):
            try:
                stat = path.stat()
            except OSError:
                continue
            if stat.st_mtime + 5 < self.started_at_wall:
                continue
            candidates.append((stat.st_mtime, path))

        for _, path in sorted(candidates, reverse=True):
            try:
                with path.open("r", encoding="utf-8") as f:
                    first_line = f.readline()
            except OSError:
                continue

            if not first_line:
                continue

            try:
                obj = json.loads(first_line)
            except json.JSONDecodeError:
                continue

            if obj.get("type") != "session_meta":
                continue

            payload = obj.get("payload") or {}
            if not isinstance(payload, dict):
                continue
            if payload.get("cwd") != self.dir_path:
                continue

            return path

        return None

    def snapshot(self) -> dict[str, int | str | None]:
        self.refresh_usage()
        with self.lock:
            return {
                "model": self.model,
                "session_id": self.session_id,
                "input_tokens": self.input_tokens,
                "cached_input_tokens": self.cached_input_tokens,
                "output_tokens": self.output_tokens,
                "reasoning_output_tokens": self.reasoning_output_tokens,
                "total_tokens": self.total_tokens,
                "estimated_cost_usd": estimate_cost_usd(
                    self.model,
                    self.input_tokens,
                    self.cached_input_tokens,
                    self.output_tokens,
                    self.reasoning_output_tokens,
                ),
            }

    def close(self) -> None:
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.stdout_log.close()
        self.stderr_log.close()


def run_codex_async(
    dir_path: str,
) -> tuple[subprocess.Popen[str] | None, CodexRunMonitor | None]:
    print(f"Starting Codex in background on {dir_path}", flush=True)
    monitor = CodexRunMonitor(dir_path, MODEL)

    cmd = [
        "codex",
        "exec",
        PROMPT,
        "--full-auto",
        "-c", "sandbox_workspace_write.network_access=true",
        "--model",
        MODEL,
        "--json",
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
            raise RuntimeError("codex exec did not expose stdout for monitoring")
        monitor.start_stdout_reader(proc.stdout)
        return proc, monitor
    except Exception as e:
        print(f"Failed to start Codex on {dir_path}: {e}")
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
    cached_input_tokens: int,
    output_tokens: int,
    reasoning_output_tokens: int,
) -> float:
    pricing = MODEL_PRICING_PER_1M.get(model)
    if pricing is None:
        return 0.0
    billable_output_tokens = output_tokens + reasoning_output_tokens
    return (
        input_tokens * pricing["input_tokens"]
        + cached_input_tokens * pricing["cached_input_tokens"]
        + billable_output_tokens * pricing["output_tokens"]
    ) / 1_000_000


def wait_codex(
    proc: subprocess.Popen[str],
    monitor: CodexRunMonitor,
    timeout_s: int,
    budget_usd: float | None,
    poll_interval_s: float = 1.0,
) -> tuple[int | None, bool, bool]:
    started_at = time.monotonic()

    while True:
        print("[WAITING] Codex is still running...", flush=True)
        returncode = proc.poll()
        if returncode is not None:
            return returncode, False, False

        snapshot = monitor.snapshot()
        print(
            "[USAGE] "
            f"session_id={snapshot['session_id']} "
            f"input_tokens={snapshot['input_tokens']} "
            f"cached_input_tokens={snapshot['cached_input_tokens']} "
            f"output_tokens={snapshot['output_tokens']} "
            f"reasoning_output_tokens={snapshot['reasoning_output_tokens']} "
            f"total_tokens={snapshot['total_tokens']} "
            f"estimated_cost_usd={snapshot['estimated_cost_usd']:.6f}",
            flush=True,
        )
        if budget_usd is not None:
            if float(snapshot["estimated_cost_usd"]) >= budget_usd:
                print(
                    f"[BUDGET] {monitor.dir_path} reached about "
                    f"${snapshot['estimated_cost_usd']:.4f}; terminating...",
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
    monitor: CodexRunMonitor,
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
        "cached_input_tokens": snapshot["cached_input_tokens"],
        "output_tokens": snapshot["output_tokens"],
        "reasoning_output_tokens": snapshot["reasoning_output_tokens"],
        "total_tokens": snapshot["total_tokens"],
        "estimated_cost_usd": snapshot["estimated_cost_usd"],
    }
    with open(Path(dir_path) / "codex_run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Codex on multiple directories.")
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
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL,
        help="Codex model name passed to codex exec.",
    )
    args = parser.parse_args()

    MODEL = args.model
    input_path = Path(args.input_path)
    timeout_s = args.timeout_s
    budget_usd = args.budget_usd

    dirs = [str(p) for p in input_path.iterdir() if p.is_dir() and "c" in os.listdir(p)]
    filtered_dirs = []
    for dire in dirs:
        log_path = Path(dire) / "codex_stdout.log"
        if not log_path.exists():
            filtered_dirs.append(dire)

    def run_one(dire: str) -> None:
        proc, monitor = run_codex_async(dire)
        if not proc or not monitor:
            print(f"Failed to start Codex for {dire}")
            return

        try:
            returncode, timed_out, budget_hit = wait_codex(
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

    # import pdb;pdb.set_trace()
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        pool.map(run_one, filtered_dirs)


    output_path = input_path.parent / f"{input_path.name}_codex_output"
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