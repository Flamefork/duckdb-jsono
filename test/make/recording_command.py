#!/usr/bin/env python3
# Stand-in for a command a make recipe runs — DuckDB's run_tests.py in jsono_runner_retries.py, uv in
# jsono_harness_targets.py: prints the arguments and the harness variables make passed it.

from json import dumps
from os import environ
from sys import argv

VARIABLES = ["JSONO_DUCKDB_BIN", "JSONO_EXTENSION", "JSONO_VERIFY_VECTORS"]

print("command:" + dumps({"args": argv[1:], "env": {name: environ.get(name) for name in VARIABLES}}))
