import argparse
import contextlib
import mmap
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

from analyze_profile import LOOP_MARKER
from run_benchmarks import (
    Target,
    build_cases,
    build_query,
    case_uses_data_path,
    create_connection,
    get_case_id,
    get_data_path,
    prepare_case,
)


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected integer, got {value!r}") from None
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"expected positive integer, got {parsed}")
    return parsed


def resolve_profile_case(target: Target, filter_text: str, include_field_sample: bool) -> tuple[Target, str, dict]:
    if filter_text.startswith("json/"):
        raise ValueError(
            "external profile driver supports only current JSONO target; "
            "use bench/run_benchmarks.py --profile for core json profiles"
        )

    cases = build_cases([target], filter_text, include_field_sample)
    if len(cases) == 1:
        return cases[0]
    if not cases:
        raise ValueError(f"no jsono benchmark case matches filter: {filter_text}")

    matches = "\n".join(
        f"  {get_case_id(case_target, scenario_config['operation'], size, scenario_config['scenario'])}"
        for case_target, size, scenario_config in cases
    )
    raise ValueError("profile filter must match exactly one jsono case; matched:\n" + matches)


def perf_command(control: TextIO, acks: TextIO, command: str) -> None:
    control.write(f"{command}\n")
    control.flush()
    # perf answers "ack\n" followed by a NUL, so the previous answer's NUL starts the next line.
    reply = acks.readline().strip("\x00\n")
    if reply != "ack":
        raise RuntimeError(f"perf answered {command!r} with {reply!r} instead of 'ack'")


@contextlib.contextmanager
def perf_counting(control_fifo: Path, ack_fifo: Path) -> Iterator[None]:
    """Count or record perf events only inside the block, through the fifos of perf stat/record --control."""
    with open(control_fifo, "w") as control, open(ack_fifo) as acks:
        perf_command(control, acks, "enable")
        yield
        perf_command(control, acks, "disable")


def samply_marker_file(value: str) -> Path:
    path = Path(value)
    if not (path.name.startswith("marker-") and path.suffix == ".txt"):
        raise argparse.ArgumentTypeError(f"samply reads markers only from files named marker-*.txt, not {path.name}")
    return path


@contextlib.contextmanager
def samply_marking(marker_file: Path) -> Iterator[None]:
    # samply on Linux stamps samples with CLOCK_MONOTONIC nanoseconds and finds marker files by the mmap events of
    # the profiled process (samply/src/linux_shared/converter.rs, samply-v0.13.1); it reads the file after the
    # process exits.
    start = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    yield
    end = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    marker_file.write_text(f"{start} {end} {LOOP_MARKER}\n")
    with marker_file.open("rb") as marker, mmap.mmap(marker.fileno(), 0, access=mmap.ACCESS_READ):
        pass


def run_profile_loop(
    extension_path: Path,
    filter_text: str,
    iterations: int,
    threads: int | None,
    include_field_sample: bool,
    comparison_target: bool = False,
    around_loop: contextlib.AbstractContextManager = contextlib.nullcontext(),
) -> str:
    """Run the case's timed SQL once to warm up, then `iterations` times inside `around_loop`; return the case id."""
    target = Target("current", "jsono", extension_path.expanduser())
    case_target, size, scenario_config = resolve_profile_case(target, filter_text, include_field_sample)
    if comparison_target and scenario_config.get("current_only"):
        raise ValueError(
            f"{get_case_id(case_target, scenario_config['operation'], size, scenario_config['scenario'])} is "
            "current_only: run_benchmarks.py does not run it on comparison targets"
        )
    data_path = get_data_path(size, scenario_config)
    if case_uses_data_path(scenario_config) and not data_path.exists():
        raise FileNotFoundError(f"benchmark data file not found: {data_path}")

    query = build_query(case_target, scenario_config, data_path)
    conn = create_connection(case_target)
    try:
        if threads is not None:
            conn.execute(f"SET threads={threads}")
        prepare_case(conn, query)
        conn.execute(query.timed_sql).fetchall()
        with around_loop:
            for _ in range(iterations):
                conn.execute(query.timed_sql).fetchall()
    finally:
        conn.close()
    return get_case_id(case_target, scenario_config["operation"], size, scenario_config["scenario"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one benchmark case in a tight loop for external profilers")
    parser.add_argument("extension_path", type=Path)
    parser.add_argument("filter", help="Benchmark filter that must match one jsono case")
    parser.add_argument("iterations", nargs="?", type=positive_int, default=150)
    parser.add_argument("threads", nargs="?", type=positive_int)
    parser.add_argument(
        "--include-field-sample",
        action="store_true",
        help="Include local field_sample benchmark cases",
    )
    parser.add_argument(
        "--comparison-target",
        action="store_true",
        help="The extension is a build to compare with current: refuse current_only scenarios, "
        "as run_benchmarks.py does for its comparison targets",
    )
    loop_bounds = parser.add_mutually_exclusive_group()
    loop_bounds.add_argument(
        "--perf-control",
        nargs=2,
        type=Path,
        metavar=("CTL", "ACK"),
        help="Fifos of `perf stat` or `perf record` with `--delay=-1 --control fifo:CTL,ACK`: count or record events "
        "only on the timed loop, without startup, case preparation and warm-up",
    )
    loop_bounds.add_argument(
        "--samply-marker",
        type=samply_marker_file,
        metavar="FILE",
        help=f"Marker file named marker-*.txt for `samply record` on Linux: the timed loop becomes a {LOOP_MARKER!r} "
        "interval, which analyze_profile.py analyzes by default. The file must outlive the driver until samply exits",
    )
    args = parser.parse_args()

    if args.perf_control is not None:
        around_loop = perf_counting(*args.perf_control)
    elif args.samply_marker is not None:
        around_loop = samply_marking(args.samply_marker)
    else:
        around_loop = contextlib.nullcontext()
    try:
        case_id = run_profile_loop(
            args.extension_path,
            args.filter,
            args.iterations,
            args.threads,
            args.include_field_sample,
            args.comparison_target,
            around_loop,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")
    # The last stdout line: the case id, printed only after the whole loop has run.
    print(case_id)


if __name__ == "__main__":
    main()
