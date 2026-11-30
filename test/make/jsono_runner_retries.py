# The SQLLogic test targets hand their files to DuckDB's run_tests.py when the submodule has it, and the
# runner retries a failed batch when CI is set and passes if the retry does. The sanitizer targets
# (test_debug in CI, test_relassert in verify) must turn that off so an intermittent sanitizer failure
# fails the run; test_release keeps the runner's default. This runs each target through the real make
# recipe with recording_command.py as the runner, so a ci-tools change to RUN_TEST or T that drops the flag
# fails here. Usage: jsono_runner_retries.py [make command], `verify` passes $(MAKE).

from json import loads
from os import environ
from pathlib import Path
from subprocess import run
from sys import argv

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).resolve().parent / "recording_command.py"
PREFIX = "command:"
NO_RETRIES = ["--max-retries", "0"]
VECTOR_CONFIG = ["--test-config", "duckdb/test/configs/internal_vector_verification.json"]

# (make arguments, runner arguments after the unittest binary)
CASES = [
    (["test_debug"], [*NO_RETRIES, "test/*"]),
    (["test_debug", f"T={' '.join(VECTOR_CONFIG)} \"test/*\""], [*NO_RETRIES, *VECTOR_CONFIG, "test/*"]),
    (["test_relassert"], [*NO_RETRIES, *VECTOR_CONFIG, "test/*"]),
    (["test_release"], ["test/*"]),
]


def main():
    make = argv[1] if len(argv) > 1 else "make"
    # Only PATH and CI: the caller's make overrides (MAKEFLAGS, SKIP_TESTS, T) must not reach the probe.
    env = {"PATH": environ["PATH"], "CI": "true"}
    for make_args, expected in CASES:
        result = run(
            [make, "--no-print-directory", *make_args, f"TEST_RUNNER_SCRIPT={RUNNER}"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise SystemExit(f"{make_args}: make exited {result.returncode}:\n{result.stderr.strip()}")
        recorded = [line[len(PREFIX) :] for line in result.stdout.splitlines() if line.startswith(PREFIX)]
        if len(recorded) != 1:
            raise SystemExit(f"{make_args}: expected one runner call, got {len(recorded)}:\n{result.stdout}")
        binary, *arguments = loads(recorded[0])["args"]
        if not binary.endswith("/test/unittest") or arguments != expected:
            raise SystemExit(f"{make_args}: runner got {[binary, *arguments]}, expected unittest then {expected}")
    print(f"runner retry flags: {len(CASES)} targets checked")


if __name__ == "__main__":
    main()
