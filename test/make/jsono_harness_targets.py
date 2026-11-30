# The harness targets property_<build>, pruning_<build> and constructor_matrix_<build> promise, in the
# Makefile and test/README.md: each hands its harness the CLI and extension of its own build even when the
# caller exported other paths; a missing build file stops make, naming it, before the harness starts; the
# constructor matrix runs with vector verification on whatever JSONO_VERIFY_VECTORS the caller set, the
# other targets pass the caller's value through. This runs every target through the real make recipe from
# an empty tree that holds only the build files a case needs, empty, with recording_command.py as uv, so
# no build is needed. Usage: jsono_harness_targets.py [make command], `verify` passes $(MAKE).

from json import loads
from os import environ
from pathlib import Path
from subprocess import run
from sys import argv
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parents[2]
RECORDING_COMMAND = Path(__file__).resolve().parent / "recording_command.py"
PREFIX = "command:"
BUILDS = ["release", "debug", "relassert"]
BUILD_FILES = {
    build: [f"build/{build}/duckdb", f"build/{build}/extension/jsono/jsono.duckdb_extension"] for build in BUILDS
}
EXPORTED_PATHS = {"JSONO_DUCKDB_BIN": "/caller/duckdb", "JSONO_EXTENSION": "/caller/jsono.duckdb_extension"}

# (harness, uv arguments, whether the target sets JSONO_VERIFY_VECTORS=1 over the caller's value)
HARNESSES = [
    ("property", ["run", "--frozen", "test/property/jsono_property.py"], False),
    ("pruning", ["run", "--frozen", "test/pruning/jsono_pruning.py"], False),
    ("constructor_matrix", ["run", "--frozen", "test/property/jsono_property.py", "--constructor-matrix"], True),
]


def make_in_tree(make: str, env: dict[str, str], files: list[str], targets: list[str]):
    with TemporaryDirectory(prefix="jsono_harness_tree_") as tree:
        for name in files:
            path = Path(tree) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        result = run(
            [make, "--no-print-directory", "-f", REPO_ROOT / "Makefile", "-I", REPO_ROOT, *targets],
            cwd=tree,
            env=env,
            capture_output=True,
            text=True,
        )
    calls = [loads(line[len(PREFIX) :]) for line in result.stdout.splitlines() if line.startswith(PREFIX)]
    return result, calls


def main():
    make = argv[1] if len(argv) > 1 else "make"
    all_files = [name for files in BUILD_FILES.values() for name in files]
    checked = 0
    with TemporaryDirectory(prefix="jsono_harness_bin_") as bin_dir:
        (Path(bin_dir) / "uv").symlink_to(RECORDING_COMMAND)
        # Only PATH and the caller's harness variables: the caller's make overrides (MAKEFLAGS) must not
        # reach the probe. Unset and "0" tell a passed-through JSONO_VERIFY_VECTORS from a forced one.
        for caller_verify_vectors in [None, "0"]:
            env = {"PATH": f"{bin_dir}:{environ['PATH']}", **EXPORTED_PATHS}
            if caller_verify_vectors is not None:
                env["JSONO_VERIFY_VECTORS"] = caller_verify_vectors
            targets = [f"{harness}_{build}" for harness, _, _ in HARNESSES for build in BUILDS]
            result, calls = make_in_tree(make, env, all_files, targets)
            if result.returncode != 0:
                raise SystemExit(f"{targets}: make exited {result.returncode}:\n{result.stderr.strip()}")
            expected = [
                {
                    "args": uv_args,
                    "env": {
                        "JSONO_DUCKDB_BIN": BUILD_FILES[build][0],
                        "JSONO_EXTENSION": BUILD_FILES[build][1],
                        "JSONO_VERIFY_VECTORS": "1" if forces_verify_vectors else caller_verify_vectors,
                    },
                }
                for _, uv_args, forces_verify_vectors in HARNESSES
                for build in BUILDS
            ]
            if calls != expected:
                raise SystemExit(
                    f"{targets} with JSONO_VERIFY_VECTORS={caller_verify_vectors}: uv got {calls}, expected {expected}"
                )
            checked += len(targets)

        # One make run per target and missing file: make reports a missing file once per run.
        env = {"PATH": f"{bin_dir}:{environ['PATH']}", **EXPORTED_PATHS}
        for build, files in BUILD_FILES.items():
            for harness, _, _ in HARNESSES:
                target = f"{harness}_{build}"
                for missing in files:
                    result, calls = make_in_tree(make, env, [name for name in all_files if name != missing], [target])
                    # GNU make quotes the names `so' up to 3.81 and 'so' after it.
                    named = any(missing in line and target in line for line in result.stderr.splitlines())
                    if result.returncode == 0 or calls or not named:
                        raise SystemExit(
                            f"{target} without {missing}: expected make to stop naming it before uv; "
                            + f"got exit {result.returncode}, uv calls {calls}:\n{result.stderr.strip()}"
                        )
                    checked += 1
    print(f"harness targets: {checked} cases checked")


if __name__ == "__main__":
    main()
