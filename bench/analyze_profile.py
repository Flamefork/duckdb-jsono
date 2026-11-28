#!/usr/bin/env python3
"""Analyze samply profiles programmatically.

By default self-time is aggregated across all execution threads, which is the honest
view under DuckDB's intra-query parallelism. Pass --thread <name> for a single-thread
(per-row) view of one worker.

A profile of `profile_driver.py --samply-marker` carries the timed SQL loop as a marker
interval, and only samples inside it are analyzed; --whole-process analyzes the whole process.
A profile without the marker is analyzed whole; a profile with several of them is refused
unless --whole-process is given.
The thread selection applies to the analyzed samples either way.

Usage:
    python bench/analyze_profile.py bench/results/samply/<case>.json.gz [--thread <name>]

Requires --unstable-presymbolicate when recording:
    samply record --save-only --unstable-presymbolicate --output <file>.json.gz -- <command>
"""

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

# Name of the samply interval marker that profile_driver.py --samply-marker writes around the timed SQL loop.
LOOP_MARKER = "timed SQL loop"


def load_profile(profile_path: Path):
    with gzip.open(profile_path, "rt") as f:
        return json.load(f)


def load_symbols(syms_path: Path):
    with open(syms_path, "r") as f:
        return json.load(f)


def build_symbol_lookup(syms: dict) -> dict:
    """Build address -> symbol lookup per library."""
    string_table = syms.get("string_table", [])
    lib_symbols = {}
    for entry in syms.get("data", []):
        debug_name = entry.get("debug_name")
        symbols = []
        for s in entry.get("symbol_table", []):
            rva = s["rva"]
            size = s.get("size", 0)
            sym_idx = s["symbol"]
            sym_name = string_table[sym_idx] if sym_idx < len(string_table) else f"<{sym_idx}>"
            symbols.append((rva, rva + size, sym_name))
        symbols.sort(key=lambda x: x[0])
        lib_symbols[debug_name] = symbols
    return lib_symbols


def lookup_symbol(symbols: list, addr: int) -> str | None:
    for rva_start, rva_end, name in symbols:
        if rva_start <= addr < rva_end:
            return name
    return None


def loop_interval(profile: dict) -> tuple[float, float] | None:
    """The timed SQL loop interval of the profile, None without the marker; several markers raise ValueError."""
    intervals = []
    for thread in profile["threads"]:
        markers = thread["markers"]
        for data, start, end in zip(markers["data"], markers["startTime"], markers["endTime"]):
            if data and data["type"] == "SimpleMarker" and thread["stringArray"][data["name"]] == LOOP_MARKER:
                intervals.append((start, end))
    if len(intervals) > 1:
        raise ValueError(f"the profile has {len(intervals)} timed SQL loop markers, expected one")
    return intervals[0] if intervals else None


def thread_stacks(thread: dict, interval: tuple[float, float] | None) -> list[int | None]:
    samples = thread["samples"]
    if interval is None:
        return samples["stack"]
    start, end = interval
    return [stack for stack, time in zip(samples["stack"], samples["time"]) if start <= time <= end]


def analyze_thread(
    thread: dict, stacks: list[int | None], lib_symbols: dict, lib_debug_names: dict
) -> tuple[dict, dict]:
    """Analyze the given samples of a thread and return (self_samples, inclusive_samples) dicts."""
    stack_table = thread.get("stackTable", {})
    frame_table = thread.get("frameTable", {})
    func_table = thread.get("funcTable", {})
    resource_table = thread.get("resourceTable", {})

    stack_frame = stack_table.get("frame", [])
    stack_prefix = stack_table.get("prefix", [])
    frame_func = frame_table.get("func", [])
    frame_address = frame_table.get("address", [])
    func_resource = func_table.get("resource", [])
    res_lib = resource_table.get("lib", [])

    # Build frame_idx -> symbol_name lookup
    frame_symbols = {}
    for frame_idx in range(len(frame_func)):
        func_idx = frame_func[frame_idx]
        addr = frame_address[frame_idx] if frame_idx < len(frame_address) else None
        if func_idx < len(func_resource):
            res_idx = func_resource[func_idx]
            if res_idx is not None and res_idx < len(res_lib):
                lib_idx = res_lib[res_idx]
                debug_name = lib_debug_names.get(lib_idx)
                if debug_name and debug_name in lib_symbols and addr is not None:
                    sym = lookup_symbol(lib_symbols[debug_name], addr)
                    if sym:
                        frame_symbols[frame_idx] = sym
                        continue
        frame_symbols[frame_idx] = f"<frame:{frame_idx}>"

    # Count samples
    self_samples = defaultdict(int)
    inclusive_samples = defaultdict(int)

    for stack_idx in stacks:
        if stack_idx is None:
            continue
        seen = set()
        current = stack_idx
        is_leaf = True
        while current is not None:
            frame_idx = stack_frame[current]
            name = frame_symbols.get(frame_idx, f"<unknown:{frame_idx}>")
            if is_leaf:
                self_samples[name] += 1
                is_leaf = False
            if name not in seen:
                inclusive_samples[name] += 1
                seen.add(name)
            current = stack_prefix[current]

    return dict(self_samples), dict(inclusive_samples)


def shorten(name: str, maxlen: int = 70) -> str:
    """Drop every parameter list; `(anonymous namespace)`, lambdas and `operator()` stay distinct scopes."""
    short = name.replace("(anonymous namespace)", "{anon}").replace("operator()", "operator\0")
    while (stripped := re.sub(r"\([^()]*\)", "", short)) != short:
        short = stripped
    short = short.replace("operator\0", "operator()").removesuffix(" const")
    return short[: maxlen - 3] + "..." if len(short) > maxlen else short


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze samply profiles")
    parser.add_argument("profile", type=Path, help="Path to profile.json.gz")
    parser.add_argument(
        "--thread",
        default=None,
        help="Analyze a single named thread instead of the all-thread aggregate "
        "(use for a per-row view of one worker)",
    )
    parser.add_argument(
        "--min-thread-samples",
        type=int,
        default=50,
        help="Threads with fewer samples are treated as idle/infra and excluded from " "the aggregate (default: 50)",
    )
    parser.add_argument(
        "--whole-process",
        action="store_true",
        help="Analyze samples of the whole process instead of the timed SQL loop that profile_driver.py "
        "--samply-marker marks; the thread selection applies as usual",
    )
    parser.add_argument("--top", type=int, default=30, help="Number of top functions to show")
    parser.add_argument("--filter", default=None, help="Filter functions containing this string")
    args = parser.parse_args()

    syms_path = args.profile.with_suffix("").with_suffix(".json.syms.json")
    if not syms_path.exists():
        print(f"Error: syms file not found: {syms_path}")
        print("Re-record with --unstable-presymbolicate")
        raise SystemExit(2)

    profile = load_profile(args.profile)
    syms = load_symbols(syms_path)
    lib_symbols = build_symbol_lookup(syms)

    libs = profile.get("libs", [])
    lib_debug_names = {i: lib.get("debugName", lib.get("name", f"lib{i}")) for i, lib in enumerate(libs)}

    if args.whole_process:
        interval, window = None, "whole process (--whole-process)"
    else:
        try:
            interval = loop_interval(profile)
        except ValueError as error:
            print(f"Error: {error}; --whole-process analyzes such a profile whole")
            raise SystemExit(2)
        if interval is None:
            window = "whole process: the profile has no timed SQL loop marker"
        else:
            start, end = interval
            window = f"timed SQL loop, {(end - start) / 1000:.1f} s; --whole-process for the whole process"
    print(f"Samples: {window}")

    windowed = [(t, thread_stacks(t, interval)) for t in profile["threads"]]
    by_count = sorted(windowed, key=lambda entry: -len(entry[1]))

    # Default to aggregating self-time across every execution thread. Reading a single
    # thread misleads under DuckDB's intra-query parallelism: the main thread mixes in
    # GIL/coordination overhead, while a lone worker over-weights its own slice. samply,
    # uv and idle threads carry only a handful of samples, so the floor excludes them.
    if args.thread:
        entry = next((entry for entry in windowed if entry[0].get("name") == args.thread), None)
        if entry is None:
            print(f"Error: thread '{args.thread}' not found")
            raise SystemExit(2)
        analyzed = [entry]
        scope = f"thread {args.thread}"
    else:
        analyzed = [entry for entry in by_count if len(entry[1]) >= args.min_thread_samples]
        if not analyzed and by_count:
            analyzed = [by_count[0]]
        scope = f"aggregate of {len(analyzed)} thread(s) " f"with >= {args.min_thread_samples} samples"

    analyzed_ids = {id(t) for t, _ in analyzed}
    print("Threads with samples (samples; * = in aggregate):")
    for t, stacks in by_count:
        if not stacks:
            continue
        mark = "*" if id(t) in analyzed_ids else " "
        print(f"  {mark} {t.get('name', '<unnamed>')}: {len(stacks)}")

    self_samples: dict = defaultdict(int)
    inclusive_samples: dict = defaultdict(int)
    for t, stacks in analyzed:
        thread_self, thread_inclusive = analyze_thread(t, stacks, lib_symbols, lib_debug_names)
        for name, count in thread_self.items():
            self_samples[name] += count
        for name, count in thread_inclusive.items():
            inclusive_samples[name] += count

    total = sum(self_samples.values())
    print(f"\nAnalyzing {scope}")
    print(f"Total self samples: {total}\n")

    def matches_filter(name: str) -> bool:
        if not args.filter:
            return True
        return args.filter.lower() in name.lower()

    print(f"=== Self time (top {args.top}) ===")
    for name, count in sorted(self_samples.items(), key=lambda x: -x[1])[: args.top]:
        if not matches_filter(name):
            continue
        pct = 100 * count / total if total else 0
        print(f"{pct:5.1f}%  {count:5d}  {shorten(name)}")

    print(f"\n=== Inclusive time (top {args.top}) ===")
    for name, count in sorted(inclusive_samples.items(), key=lambda x: -x[1])[: args.top]:
        if not matches_filter(name):
            continue
        pct = 100 * count / total if total else 0
        print(f"{pct:5.1f}%  {count:5d}  {shorten(name)}")


if __name__ == "__main__":
    main()
