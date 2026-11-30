PROJ_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

# Configuration of extension
EXT_NAME=jsono
EXT_CONFIG=${PROJ_DIR}extension_config.cmake

# Default to the Ninja generator locally (faster configure + incremental rebuilds). CI already
# sets GEN=ninja in its environment, so ?= leaves CI untouched and only changes the local default.
GEN ?= ninja

# DuckDB 2.0 versions a build by commit hash unless told its version, and neither the PyPI duckdb
# package (benchmarks) nor INSTALL from the extension repository (verify-ducklake) accepts a
# hash-versioned build. CI tells it through DUCKDB_VERSION, which wins over this; a local build of a
# tagged submodule takes the tag. On an untagged DuckDB commit this stays empty.
OVERRIDE_GIT_DESCRIBE ?= $(shell git -C duckdb tag --points-at HEAD 2>/dev/null | head -n 1)

# Include the Makefile from extension-ci-tools
include extension-ci-tools/makefiles/duckdb_extension.Makefile

# The ci-tools wasm recipes configure with $(GENERATOR) but always build with `emmake make`, so a
# Ninja generator leaves them with build files no `make` can run ("No targets specified and no
# makefile found"). That is why the distribution workflow sets GEN=ninja for the linux/macos/windows
# jobs and leaves it unset for wasm — and why the GEN ?= ninja default above leaks Ninja into the one
# job that must not have it. GENERATOR is computed from GEN when this file is parsed, so overriding
# GEN per target would come too late; override GENERATOR itself, for the wasm targets and the wasm
# configuration step they depend on.
wasm_mvp wasm_eh wasm_threads extension_configuration_wasm: GENERATOR=

# The bundled ci-tools `format`/`format-check` (format.py over `src test`) cover C++/SQL and the
# Python under those trees, but not bench/ and scripts/ — a gap that let a file drift under a
# different black config unnoticed. The `-all` targets add those Python trees at the SAME standard
# format.py enforces on src/test (`black --skip-string-normalization --line-length 120`, pinned in
# pyproject's [tool.black] so a standalone `black` agrees). bench/optimization-log is an append-only
# research archive — some probes are not even valid py313 — and is excluded via [tool.black]. We add
# new targets instead of overriding the ci-tools ones so no "overriding recipe" warning prints on
# every make invocation; `verify` uses the comprehensive `format-check-all`.
JSONO_PYTHON_DIRS = bench scripts

.PHONY: format-all format-check-all format-python format-check-python
format-check-all: format-check format-check-python

format-all: format format-python

format-check-python:
	uv run --frozen black --check $(JSONO_PYTHON_DIRS)

format-python:
	uv run --frozen black $(JSONO_PYTHON_DIRS)

# extension-ci-tools ships the `relassert` build (RelWithDebInfo + FORCE_ASSERT=1, and with DuckDB's
# default ENABLE_SANITIZER/ENABLE_UBSAN also ASan and UBSan) but no test target for its unittest binary;
# test_relassert runs it through the ci-tools RUN_TEST recipe, which honours SKIP_TESTS.
.PHONY: test_relassert

# RUN_TEST hands the files to the ci-tools TEST_RUNNER (DuckDB's run_tests.py, or the bare binary when
# that script is missing), which spreads them over worker processes, as for test_release: the sanitizers
# make every file several times slower than on release. With CI set the runner retries a failed batch and
# passes if the retry does, so an intermittent sanitizer failure would pass the gate: --max-retries 0
# turns retries off, and only the runner takes the flag. The sanitizer CI jobs run test_debug, so it
# keeps the caller's arguments and gets the same flag; test_release keeps the runner's retries.
RUNNER_NO_RETRIES = $(if $(TEST_RUNNER),--max-retries 0)
test_relassert: override T = $(RUNNER_NO_RETRIES) --test-config duckdb/test/configs/internal_vector_verification.json "$(TESTS_BASE_DIRECTORY)*"
test_debug: override T := $(RUNNER_NO_RETRIES) $(T)
test_relassert:
	$(call RUN_TEST,relassert)

# The property and pruning harnesses and the constructor matrix by build name: `make pruning_debug` runs
# the pruning guard against build/debug. Each recipe hands its harness the paths of its own build, so a
# path exported for a by-hand run never redirects a target. The build files are prerequisites: a missing
# build stops make, naming the file, before the harness starts. The constructor matrix, the deterministic
# type/shape slice of the property harness, always runs with vector verification on, whatever
# JSONO_VERIFY_VECTORS the caller set; the rest of the caller's environment (property budget,
# JSONO_VERIFY_VECTORS outside the matrix, sanitizer options) passes through.
# test/make/jsono_harness_targets.py holds the targets to all of this.
HARNESS_BUILDS = release debug relassert
HARNESS_CLI = build/%/duckdb build/%/extension/$(EXT_NAME)/$(EXT_NAME).duckdb_extension
HARNESS_CLI_ENV = JSONO_DUCKDB_BIN=$(word 1,$^) JSONO_EXTENSION=$(word 2,$^)
PROPERTY_TARGETS = $(addprefix property_,$(HARNESS_BUILDS))
PRUNING_TARGETS = $(addprefix pruning_,$(HARNESS_BUILDS))
CONSTRUCTOR_MATRIX_TARGETS = $(addprefix constructor_matrix_,$(HARNESS_BUILDS))
.PHONY: $(PROPERTY_TARGETS) $(PRUNING_TARGETS) $(CONSTRUCTOR_MATRIX_TARGETS)
$(PROPERTY_TARGETS): property_%: $(HARNESS_CLI)
	$(HARNESS_CLI_ENV) uv run --frozen test/property/jsono_property.py
$(PRUNING_TARGETS): pruning_%: $(HARNESS_CLI)
	$(HARNESS_CLI_ENV) uv run --frozen test/pruning/jsono_pruning.py
$(CONSTRUCTOR_MATRIX_TARGETS): constructor_matrix_%: $(HARNESS_CLI)
	$(HARNESS_CLI_ENV) JSONO_VERIFY_VECTORS=1 uv run --frozen test/property/jsono_property.py --constructor-matrix

# Aggregate local pre-PR gate: build and run the SQLLogic suite twice — once against `release`, once
# against the assert-enabled `relassert` build — then run the deterministic constructor type/shape
# matrix against relassert and check formatting; first, quick checks that the sanitizer test targets
# pass the runner its no-retries flag and that the harness targets hand each harness its build. The legs are recipe steps rather than prerequisites
# because make runs prerequisites in an unspecified order (and in parallel under -j), while each test
# leg must run the binary the build leg before it just produced. The relassert legs are not redundant
# coverage: D_ASSERT is compiled out of `release`, so DuckDB's internal contracts are checked only
# there, and of the two builds only relassert runs ASan and UBSan. Vector and chunk verification (sizes,
# validity, vector types) is a runtime setting since DuckDB 2.0, not a property of the build; the
# relassert legs switch it on.
# The full property and row-group pruning harnesses run here too, against the release build just made,
# not only in CI: CI runs them after a push, and pushes can lag the commits by weeks. The property budget
# is 100 examples, as on a CI push, so the leg stays seconds long; it goes on the sub-make's command line,
# which a budget given on the caller's make command line cannot override.
# (tidy-check is run separately; it needs the CI clang-tidy/compile-db setup.)
.PHONY: verify
verify:
	uv run --frozen python test/make/jsono_runner_retries.py $(MAKE)
	uv run --frozen python test/make/jsono_harness_targets.py $(MAKE)
	$(MAKE) release
	$(MAKE) test
	$(MAKE) property_release JSONO_PROPERTY_MAX_EXAMPLES=100
	$(MAKE) pruning_release
	$(MAKE) relassert
	$(MAKE) test_relassert
	$(MAKE) constructor_matrix_relassert
	$(MAKE) format-check-all

.PHONY: memcheck
memcheck:
	$(MAKE) reldebug
	valgrind --tool=memcheck --track-origins=yes --leak-check=no --error-exitcode=99 \
		./build/reldebug/test/unittest \
		'test/sql/jsono_optimizer.test,test/sql/jsono_group_merge*,test/sql/jsono_collect*,test/sql/jsono_advisor*'

# DuckLake verification, deliberately OUTSIDE `verify` and CI: DuckLake cannot be vendored here
# (INSTALL needs the network), so a hermetic gate cannot own it. Run it by hand after touching layout
# recognition (MatchJsonoLayoutType and friends) or shred totality — DuckLake's inlined-data flush
# round-trips values through generic SQL and narrows their types, which is the exact case the
# recognition grammar must keep tolerating; a suite that is green says nothing about it.
.PHONY: verify-ducklake
verify-ducklake:
	uv run --frozen python scripts/verify_ducklake_033.py
