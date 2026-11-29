# Stand-in for DuckDB's run_tests.py used by jsono_runner_retries.py: prints the arguments make passed it.

from json import dumps
from sys import argv

print("runner-args:" + dumps(argv[1:]))
