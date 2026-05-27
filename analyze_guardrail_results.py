#!/usr/bin/env python3
"""
analyze_guardrail_results.py

Analyzes session JSONs produced by run_guardrail_agent.py.
Results are broken down by source language and shown in aggregate.

Usage:
    python analyze_guardrail_results.py --results_dir ./guardrail_results
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ALL_TOOLS = [
    "generate_interface", "translate_function", "type_check",
    "generate_unit_tests", "generate_property_tests", "submit",
]


def load_sessions(results_dir: Path) -> list[dict]:
    sessions = []
    for path in sorted(results_dir.rglob("*_session.json")):
        with open(path) as f:
            sessions.append(json.load(f))
    return sessions


def print_section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def analyze_group(sessions: list[dict], label: str) -> None:
    n = len(sessions)
    if n == 0:
        return

    print(f"\n--- {label} ({n} tasks) ---")

    # Overall stats
    submitted = sum(1 for s in sessions if s.get("submitted"))
    passed = sum(1 for s in sessions if s.get("final_test_passed") is True)
    failed = sum(1 for s in sessions if s.get("final_test_passed") is False)
    total_cost = sum(s.get("total_cost_usd", 0) for s in sessions)
    avg_steps = sum(s.get("num_steps", 0) for s in sessions) / n

    print(f"  Submitted       : {submitted}/{n}  ({100*submitted//n}%)")
    print(f"  Tests passed    : {passed}/{n}  ({100*passed//n}%)")
    print(f"  Tests failed    : {failed}/{n}")
    print(f"  Avg tool calls  : {avg_steps:.1f}")
    print(f"  Total cost      : ${total_cost:.4f}  (avg ${total_cost/n:.4f})")

    # Tool call counts
    tool_totals: Counter = Counter()
    for s in sessions:
        for tc in s.get("tool_calls", []):
            tool_totals[tc["tool"]] += 1
    total_calls = sum(tool_totals.values())

    print(f"\n  {'Tool':<30} {'Total':>6}  {'Avg/task':>8}  {'% of calls':>10}")
    print(f"  {'-'*30} {'-'*6}  {'-'*8}  {'-'*10}")
    for tool in ALL_TOOLS:
        count = tool_totals.get(tool, 0)
        pct = 100 * count / total_calls if total_calls else 0
        print(f"  {tool:<30} {count:>6}  {count/n:>8.2f}  {pct:>9.1f}%")

    # Tool usage by step
    step_tools: defaultdict[int, list[str]] = defaultdict(list)
    for s in sessions:
        for tc in s.get("tool_calls", []):
            step_tools[tc["step"]].append(tc["tool"])

    max_step = max(step_tools.keys(), default=0)
    if max_step:
        print(f"\n  Tool usage by step (% of calls at that step):")
        header = f"  {'Step':>4}  {'n':>3}  " + "  ".join(f"{t[:10]:>10}" for t in ALL_TOOLS)
        print(header)
        print("  " + "-" * (len(header) - 2))
        for step in range(1, max_step + 1):
            tools_at_step = step_tools[step]
            counts = Counter(tools_at_step)
            total_at_step = len(tools_at_step)
            row = f"  {step:>4}  {total_at_step:>3}  "
            row += "  ".join(
                f"{100 * counts.get(t, 0) / total_at_step:>9.0f}%"
                for t in ALL_TOOLS
            )
            print(row)

    # Most common sequences
    seq_counter: Counter = Counter()
    for s in sessions:
        seq = tuple(tc["tool"] for tc in s.get("tool_calls", []))
        seq_counter[seq] += 1

    print(f"\n  Most common tool sequences:")
    for seq, count in seq_counter.most_common(5):
        short = " → ".join(t.replace("generate_", "gen_") for t in seq)
        print(f"    {count}x  {short}")

    # Retry rates
    print(f"\n  Retry rates (% of tasks calling tool >1 time):")
    print(f"  {'Tool':<30} {'Retried':>8}  {'Avg calls when retried':>22}")
    print(f"  {'-'*30} {'-'*8}  {'-'*22}")
    for tool in ALL_TOOLS:
        retry_counts = [
            sum(1 for tc in s.get("tool_calls", []) if tc["tool"] == tool)
            for s in sessions
            if sum(1 for tc in s.get("tool_calls", []) if tc["tool"] == tool) > 1
        ]
        pct = 100 * len(retry_counts) / n
        avg_r = sum(retry_counts) / len(retry_counts) if retry_counts else 0
        print(f"  {tool:<30} {pct:>7.0f}%  {avg_r:>22.1f}")

    # Per-task summary
    # print(f"\n  Per-task summary:")
    # print(f"  {'Function':<40} {'Steps':>5}  {'Pass':>4}  {'Cost':>7}  Tools")
    # print(f"  {'-'*40} {'-'*5}  {'-'*4}  {'-'*7}  -----")
    # for s in sessions:
    #     if "error" in s:
    #         print(f"  ERROR: {s['function_id']}")
    #         continue
    #     fname = f"{s['function_name']} ({s['function_id'].split('__')[-1]})"
    #     passed_str = "PASS" if s.get("final_test_passed") else ("FAIL" if s.get("final_test_passed") is False else "N/A ")
    #     tools = [tc["tool"].replace("generate_", "gen_") for tc in s.get("tool_calls", [])]
    #     print(
    #         f"  {fname:<40} {s['num_steps']:>5}  {passed_str:>4}  "
    #         f"${s.get('total_cost_usd', 0):>6.3f}  {' → '.join(tools)}"
    #     )


def analyze(sessions: list[dict]) -> None:
    if not sessions:
        print("No session files found.")
        return

    apis = sorted(set(s.get("api", "anthropic") for s in sessions))
    langs = sorted(set(s.get("source_lang", "c") for s in sessions))
    modes = sorted(set(s.get("tools_mode", "all") for s in sessions))

    # Per-API × per-language × per-tools-mode breakdown
    for api in apis:
        api_sessions = [s for s in sessions if s.get("api", "anthropic") == api]
        for lang in langs:
            lang_sessions = [s for s in api_sessions if s.get("source_lang", "c") == lang]
            if not lang_sessions:
                continue
            for mode in modes:
                group = [s for s in lang_sessions if s.get("tools_mode", "all") == mode]
                if group:
                    print_section(f"API: {api.upper()}  |  LANG: {lang.upper()}  |  TOOLS: {mode}")
                    analyze_group(group, f"{api}/{lang}/{mode}")

    # Per-API × per-tools-mode (all languages combined)
    for api in apis:
        for mode in modes:
            group = [s for s in sessions
                     if s.get("api", "anthropic") == api
                     and s.get("tools_mode", "all") == mode]
            if group:
                print_section(f"API: {api.upper()}  |  TOOLS: {mode}  (all languages)")
                analyze_group(group, f"{api}/{mode}")

    # Per-tools-mode overall (across all APIs and languages)
    if len(modes) > 1:
        for mode in modes:
            group = [s for s in sessions if s.get("tools_mode", "all") == mode]
            if group:
                print_section(f"TOOLS MODE: {mode}  (all APIs, all languages)")
                analyze_group(group, f"tools={mode}")

    # Grand total
    # print_section("OVERALL (ALL APIS, ALL LANGUAGES, ALL MODES)")
    # analyze_group(sessions, "ALL")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze guardrail agent session results.")
    parser.add_argument("--results_dir", default="./guardrail_results")
    args = parser.parse_args()

    sessions = load_sessions(Path(args.results_dir))
    analyze(sessions)
