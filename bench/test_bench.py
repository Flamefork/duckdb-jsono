import argparse
import contextlib
import gzip
import importlib.util
import io
import json
import mmap
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, mock_open, patch

BENCH_DIR = Path(__file__).parent
sys.path.insert(0, str(BENCH_DIR))

spec = importlib.util.spec_from_file_location("bench_script", BENCH_DIR / "bench.py")
bench = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(bench)

run_spec = importlib.util.spec_from_file_location("run_benchmarks_script", BENCH_DIR / "run_benchmarks.py")
run_benchmarks = importlib.util.module_from_spec(run_spec)
assert run_spec.loader is not None
run_spec.loader.exec_module(run_benchmarks)

compare_spec = importlib.util.spec_from_file_location("compare_results_script", BENCH_DIR / "compare_results.py")
compare_results = importlib.util.module_from_spec(compare_spec)
assert compare_spec.loader is not None
compare_spec.loader.exec_module(compare_results)

profile_spec = importlib.util.spec_from_file_location("profile_driver_script", BENCH_DIR / "profile_driver.py")
profile_driver = importlib.util.module_from_spec(profile_spec)
assert profile_spec.loader is not None
profile_spec.loader.exec_module(profile_driver)

import analyze_profile
import config
import environment
import generate_data


class FieldSampleJSONOMetadataTest(unittest.TestCase):
    def test_metadata_rejects_storage_parameter_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            source_path = temp_path / "events_nested.parquet"
            extension_path = temp_path / "jsono.duckdb_extension"
            output_path = temp_path / "events_nested_jsono.parquet"
            source_path.write_text("source")
            extension_path.write_text("extension")
            output_path.write_text("output")

            with (
                patch.object(bench, "JSONO_EXTENSION_PATH", extension_path),
                patch.object(bench, "FIELD_SAMPLE_JSONO_EVENTS_PATH", output_path),
                patch.object(bench, "FIELD_SAMPLE_JSONO_COMPRESSION", "zstd"),
                patch.object(bench, "FIELD_SAMPLE_JSONO_COMPRESSION_LEVEL", 8),
                patch.object(bench, "FIELD_SAMPLE_JSONO_ROW_GROUP_SIZE", 32_768),
                patch.object(bench, "FIELD_SAMPLE_ROW_COUNT", 245_760),
            ):
                bench.write_field_sample_jsono_metadata(source_path)
                self.assertTrue(bench.field_sample_jsono_metadata_matches(source_path))

                with patch.object(bench, "FIELD_SAMPLE_JSONO_COMPRESSION_LEVEL", 1):
                    self.assertFalse(bench.field_sample_jsono_metadata_matches(source_path))

                with patch.object(bench, "FIELD_SAMPLE_JSONO_ROW_GROUP_SIZE", 8_192):
                    self.assertFalse(bench.field_sample_jsono_metadata_matches(source_path))


class ProfileDriverCaseResolutionTest(unittest.TestCase):
    def test_jsono_array_length_query_materializes_shredding_outside_timing(self) -> None:
        query = run_benchmarks.build_jsono_query(
            {
                "operation": "array_length",
                "scenario": "ecom_object_array_shredded",
                "json_column": "json_ecom",
                "shredding": {"$.products": "STRUCT(id BIGINT)[]"},
                "expression": "jsono_array_length(t, '$.products')",
                "targets": ["jsono"],
            },
            Path("ecom_100k.parquet"),
        )

        self.assertIn("shredding", query.prepare_sql[0])
        self.assertIn("SELECT jsono_array_length(t, '$.products') AS r", query.timed_sql)
        self.assertNotIn("shredding", query.timed_sql)

    def test_jsono_array_length_scan_materializes_parquet_outside_timing(self) -> None:
        query = run_benchmarks.build_jsono_query(
            {
                "operation": "array_length_scan",
                "scenario": "wide_root_shredded",
                "json_column": "json_wide_flat",
                "shredding": {"event_name": "VARCHAR"},
                "expression": "jsono_array_length(j)",
                "copy_path": Path("array_length.parquet"),
                "copy_compression": "zstd",
                "copy_compression_level": 8,
                "copy_row_group_size": 32_768,
                "targets": ["jsono"],
            },
            Path("wide_flat_100k.parquet"),
        )

        self.assertIn("COPY", query.prepare_sql[0])
        self.assertIn("shredding", query.prepare_sql[0])
        self.assertIn("COMPRESSION zstd", query.prepare_sql[0])
        self.assertIn("ROW_GROUP_SIZE 32768", query.prepare_sql[0])
        self.assertIn("SELECT jsono_array_length(j) AS r", query.timed_sql)
        self.assertNotIn("COPY", query.timed_sql)

    def test_jsono_array_length_checksum_contains_scalar_fields(self) -> None:
        conn = Mock()
        conn.execute.return_value.fetchone.return_value = (4, 3, "9", "12")

        self.assertEqual(
            run_benchmarks.collect_array_length_checksum(conn),
            {"rows": 4, "non_null_rows": 3, "result_sum": "9", "hash_sum": "12"},
        )

    def test_jsono_keys_query_materializes_shredding_outside_timing(self) -> None:
        query = run_benchmarks.build_jsono_query(
            {
                "operation": "keys",
                "scenario": "wide_root_shredded",
                "json_column": "json_wide_flat",
                "shredding": {"event_name": "VARCHAR"},
                "targets": ["jsono"],
            },
            Path("wide_flat_100k.parquet"),
        )

        self.assertIn("shredding", query.prepare_sql[0])
        self.assertIn("SELECT jsono_keys(t) AS r", query.timed_sql)
        self.assertNotIn("shredding", query.timed_sql)

    def test_jsono_keys_checksum_contains_list_cardinality_fields(self) -> None:
        conn = Mock()
        conn.execute.return_value.fetchone.return_value = (4, 3, "12", 9)

        self.assertEqual(
            run_benchmarks.collect_keys_checksum(conn),
            {"rows": 4, "non_null_rows": 3, "hash_sum": "12", "list_length": 9},
        )

    def test_resolves_exact_core_case(self) -> None:
        target = profile_driver.Target("current", "jsono", Path("jsono.duckdb_extension"))

        _, size, scenario_config = profile_driver.resolve_profile_case(
            target, "merge_patch/10k/nested_small_patch", False
        )

        self.assertEqual(size, "10k")
        self.assertEqual(scenario_config["operation"], "merge_patch")
        self.assertEqual(scenario_config["scenario"], "nested_small_patch")

    def test_resolves_extract_jsono_case(self) -> None:
        target = profile_driver.Target("current", "jsono", Path("jsono.duckdb_extension"))

        _, size, scenario_config = profile_driver.resolve_profile_case(
            target, "extract_jsono/10k/nested_top_key", False
        )

        self.assertEqual(size, "10k")
        self.assertEqual(scenario_config["operation"], "extract_jsono")
        self.assertEqual(scenario_config["scenario"], "nested_top_key")

    def test_rejects_core_json_target_filter(self) -> None:
        target = profile_driver.Target("current", "jsono", Path("jsono.duckdb_extension"))

        with self.assertRaisesRegex(ValueError, "only current JSONO target"):
            profile_driver.resolve_profile_case(target, "json/extract_jsono/10k/nested_top_key", False)

    def test_rejects_ambiguous_filter(self) -> None:
        target = profile_driver.Target("current", "jsono", Path("jsono.duckdb_extension"))

        with self.assertRaisesRegex(ValueError, "must match exactly one"):
            profile_driver.resolve_profile_case(target, "group_merge", False)

    def test_field_sample_requires_flag(self) -> None:
        target = profile_driver.Target("current", "jsono", Path("jsono.duckdb_extension"))

        with self.assertRaisesRegex(ValueError, "no jsono benchmark case matches"):
            profile_driver.resolve_profile_case(target, "merge_patch/245760/retail_sample_nested", False)

        _, size, scenario_config = profile_driver.resolve_profile_case(
            target, "merge_patch/245760/retail_sample_nested", True
        )

        self.assertEqual(size, "245760")
        self.assertEqual(scenario_config["scenario"], "retail_sample_nested")

    def test_profile_loop_shape_plan_recovery_does_not_require_events_parquet(
        self,
    ) -> None:
        target = profile_driver.Target("current", "jsono", Path("jsono.duckdb_extension"))
        scenario_config = {
            "operation": "shape_plan_recovery_transform",
            "scenario": "stable_only",
            "size": "100k",
            "row_count": 100_000,
            "shape_stream": "stable_only",
            "targets": ["jsono"],
        }
        conn = Mock()

        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch.object(run_benchmarks, "DATA_DIR", Path(temp_dir)),
            patch.object(
                profile_driver,
                "resolve_profile_case",
                return_value=(target, "100k", scenario_config),
            ),
            patch.object(profile_driver, "create_connection", return_value=conn),
            patch.object(profile_driver, "prepare_case") as prepare_case,
        ):
            profile_driver.run_profile_loop(
                Path("jsono.duckdb_extension"),
                "shape_plan_recovery_transform",
                1,
                1,
                False,
            )

        prepare_case.assert_called_once()


class ProfileDriverPerfCountingTest(unittest.TestCase):
    def run_loop(self, filter_text: str, comparison_target: bool, around_loop) -> tuple[str, list[str]]:
        events = []
        conn = Mock()
        conn.execute.side_effect = lambda sql: events.append("execute") or Mock()

        with (
            patch.object(profile_driver, "case_uses_data_path", return_value=False),
            patch.object(profile_driver, "create_connection", return_value=conn),
            patch.object(profile_driver, "prepare_case", side_effect=lambda conn, query: events.append("prepare")),
        ):
            case_id = profile_driver.run_profile_loop(
                Path("jsono.duckdb_extension"), filter_text, 3, None, False, comparison_target, around_loop(events)
            )
        return case_id, events

    @staticmethod
    @contextlib.contextmanager
    def recording_block(events: list[str]):
        events.append("enter")
        yield
        events.append("exit")

    def test_around_loop_holds_exactly_the_timed_iterations(self) -> None:
        case_id, events = self.run_loop("merge_patch/10k/nested_small_patch", True, self.recording_block)

        self.assertEqual(case_id, "current/merge_patch/10k/nested_small_patch")
        # Preparation and one warm-up run of the timed SQL precede the block.
        self.assertEqual(events, ["prepare", "execute", "enter", "execute", "execute", "execute", "exit"])

    def test_comparison_target_refuses_current_only_case(self) -> None:
        case_id, _ = self.run_loop("transform/1k/nested_core", False, self.recording_block)
        self.assertEqual(case_id, "current/transform/1k/nested_core")

        with self.assertRaisesRegex(ValueError, "is current_only"):
            self.run_loop("transform/1k/nested_core", True, self.recording_block)

    def test_perf_command_skips_nul_left_from_previous_ack(self) -> None:
        control = io.StringIO()

        profile_driver.perf_command(control, io.StringIO("\x00ack\n\x00"), "disable")

        self.assertEqual(control.getvalue(), "disable\n")

    def test_perf_command_rejects_non_ack_reply(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "instead of 'ack'"):
            profile_driver.perf_command(io.StringIO(), io.StringIO("nak\n"), "enable")


class ProfileDriverSamplyMarkingTest(unittest.TestCase):
    def test_marker_spans_the_block_in_monotonic_nanoseconds_and_is_mapped(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            marker_file = Path(temp_dir) / "marker-loop.txt"
            mapped_inodes = []
            real_mmap = mmap.mmap

            def mapping(fileno: int, *args, **kwargs):
                mapped_inodes.append(os.fstat(fileno).st_ino)
                return real_mmap(fileno, *args, **kwargs)

            before = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            with patch.object(profile_driver.mmap, "mmap", side_effect=mapping):
                with profile_driver.samply_marking(marker_file):
                    inside = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            after = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            start, end, name = marker_file.read_text().split(" ", 2)
            marker_inode = marker_file.stat().st_ino

        self.assertTrue(before <= int(start) <= inside <= int(end) <= after)
        self.assertEqual(name, f"{analyze_profile.LOOP_MARKER}\n")
        # samply finds the marker file only through an mmap event of the profiled process.
        self.assertEqual(mapped_inodes, [marker_inode])

    def test_marker_file_name_must_match_samply_pattern(self) -> None:
        self.assertEqual(profile_driver.samply_marker_file("/tmp/marker-loop.txt"), Path("/tmp/marker-loop.txt"))

        with self.assertRaisesRegex(argparse.ArgumentTypeError, "marker-\\*\\.txt"):
            profile_driver.samply_marker_file("/tmp/loop.txt")


class AnalyzeProfileNameTest(unittest.TestCase):
    def test_shorten_keeps_anonymous_namespace_functions_named(self) -> None:
        self.assertEqual(
            analyze_profile.shorten("duckdb::(anonymous namespace)::FoldRowLWW(duckdb::Vector&, unsigned long)"),
            "duckdb::{anon}::FoldRowLWW",
        )

    def test_shorten_keeps_lambda_apart_from_its_function(self) -> None:
        self.assertEqual(
            analyze_profile.shorten(
                "duckdb::(anonymous namespace)::MergeIncomingLWWNode(duckdb::MergeMode, unsigned long)"
                "::{lambda(std::basic_string_view<char>, duckdb::jsono::JsonoCursor&)#1}"
                "::operator()(std::basic_string_view<char>, duckdb::jsono::JsonoCursor&) const",
                maxlen=200,
            ),
            "duckdb::{anon}::MergeIncomingLWWNode::{lambda#1}::operator()",
        )

    def test_shorten_drops_parameter_list(self) -> None:
        self.assertEqual(analyze_profile.shorten("duckdb::JsonoParse(duckdb::DataChunk&)"), "duckdb::JsonoParse")


class AnalyzeProfileLoopTest(unittest.TestCase):
    # Frame 0 is the setup function, frame 1 the loop function; the loop marker spans times 10..20. Thread
    # "python" runs setup and the loop; thread "setup" only setup, so it has samples in the whole process alone.
    SETUP_TIMES = [1, 2, 25]
    LOOP_TIMES = [10, 15, 20]

    def write_profile(self, directory: Path, markers: list[str]) -> Path:
        def thread(name: str, stacks: list[int], times: list[int], markers: list[str]) -> dict:
            return {
                "name": name,
                "samples": {"stack": stacks, "time": times},
                "stackTable": {"frame": [0, 1], "prefix": [None, None]},
                "frameTable": {"func": [0, 1], "address": [0, 0]},
                "funcTable": {"resource": [None, None]},
                "resourceTable": {"lib": []},
                "stringArray": ["mmap", "/tmp/marker-loop.txt", *markers],
                "markers": {
                    "data": [
                        {"type": "mmap", "name": 1},
                        *({"type": "SimpleMarker", "name": 2 + index} for index in range(len(markers))),
                    ],
                    "startTime": [0, *[10] * len(markers)],
                    "endTime": [0, *[20] * len(markers)],
                },
            }

        threads = [
            thread(
                "python",
                [0] * len(self.SETUP_TIMES) + [1] * len(self.LOOP_TIMES),
                self.SETUP_TIMES + self.LOOP_TIMES,
                markers,
            ),
            thread("setup", [0] * len(self.SETUP_TIMES), self.SETUP_TIMES, []),
        ]
        profile_path = directory / "case.json.gz"
        with gzip.open(profile_path, "wt") as profile:
            json.dump({"libs": [], "threads": threads}, profile)
        (directory / "case.json.syms.json").write_text(json.dumps({"string_table": [], "data": []}))
        return profile_path

    def analyze(self, markers: list[str], *options: str) -> str:
        output = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch.object(
                sys, "argv", ["analyze_profile.py", str(self.write_profile(Path(temp_dir), markers)), *options]
            ),
            contextlib.redirect_stdout(output),
        ):
            analyze_profile.main()
        return output.getvalue()

    def test_default_counts_only_samples_inside_loop_marker(self) -> None:
        self.assertTrue(any(time < 10 or time > 20 for time in self.SETUP_TIMES))

        report = self.analyze([analyze_profile.LOOP_MARKER])

        self.assertIn("Samples: timed SQL loop", report)
        self.assertIn(f"Total self samples: {len(self.LOOP_TIMES)}\n", report)
        self.assertIn("<frame:1>", report)
        self.assertNotIn("<frame:0>", report)

    def test_whole_process_option_counts_every_sample(self) -> None:
        report = self.analyze([analyze_profile.LOOP_MARKER], "--whole-process")

        self.assertIn("Samples: whole process (--whole-process)", report)
        self.assertIn(f"Total self samples: {len(self.SETUP_TIMES) + len(self.LOOP_TIMES)}\n", report)

    def test_profile_without_loop_marker_is_analyzed_whole(self) -> None:
        report = self.analyze(["another marker"])

        self.assertIn("no timed SQL loop marker", report)
        self.assertIn(f"Total self samples: {len(self.SETUP_TIMES) + len(self.LOOP_TIMES)}\n", report)

    def test_thread_selection_applies_to_the_analyzed_samples(self) -> None:
        threshold = str(len(self.SETUP_TIMES))

        loop = self.analyze([analyze_profile.LOOP_MARKER], "--min-thread-samples", threshold)
        whole = self.analyze([analyze_profile.LOOP_MARKER], "--min-thread-samples", threshold, "--whole-process")
        setup_in_loop = self.analyze([analyze_profile.LOOP_MARKER], "--thread", "setup")

        self.assertIn("aggregate of 1 thread(s)", loop)
        self.assertNotIn("setup:", loop)
        self.assertIn("aggregate of 2 thread(s)", whole)
        self.assertIn(f"* setup: {len(self.SETUP_TIMES)}\n", whole)
        self.assertIn("Total self samples: 0\n", setup_in_loop)

    def test_two_loop_markers_are_refused(self) -> None:
        with self.assertRaises(SystemExit) as refusal:
            self.analyze([analyze_profile.LOOP_MARKER, analyze_profile.LOOP_MARKER])

        self.assertEqual(refusal.exception.code, 2)


class ExtractBenchmarkQueryTest(unittest.TestCase):
    def test_struct_double_extract_uses_generated_fractional_values(self) -> None:
        (scenario,) = [item for item in run_benchmarks.SCENARIOS if item["operation"] == "extract_string_struct_double"]
        with tempfile.TemporaryDirectory() as temp_dir:
            data_path = Path(temp_dir) / "numbers.parquet"
            conn = run_benchmarks.duckdb.connect()
            conn.execute("CREATE TABLE numbers (json_numbers VARCHAR)")
            conn.executemany(
                "INSERT INTO numbers VALUES (?)",
                [(generate_data.generate_numbers_row(i, 42)["json_numbers"],) for i in range(10)],
            )
            conn.execute(f"COPY numbers TO {run_benchmarks.sql_string(str(data_path))} (FORMAT PARQUET)")
            # These tests do not load the extension: jsono passes its value through.
            conn.execute("CREATE TEMP MACRO jsono(input) AS input")
            run_benchmarks.prepare_case(conn, run_benchmarks.build_jsono_query(scenario, data_path))
            field = scenario["path"].removeprefix("$.")
            type_and_fractions = conn.execute(
                f"SELECT typeof(t.{field}), count(*) FILTER (WHERE t.{field} != trunc(t.{field})) FROM _bench_in GROUP BY 1"
            ).fetchall()
            (input_rows,) = conn.execute("SELECT count(*) FROM _bench_in").fetchone()

        ((field_type, fractions),) = type_and_fractions
        self.assertEqual(field_type, "DOUBLE")
        self.assertGreater(fractions, 0)
        self.assertEqual(input_rows, 10 * scenario["repeat"])
        self.assertEqual(scenario["row_count"], config.NUMBERS_SIZES["100k"] * scenario["repeat"])
        # A DuckDB row group holds 122,880 rows, and each thread of the timed scan reads whole row groups.
        self.assertGreaterEqual(scenario["row_count"], 8 * 122_880)

    def test_jsono_parse_struct_plain_query_bypasses_auto_shredding(self) -> None:
        query = run_benchmarks.build_jsono_query(
            {
                "operation": "parse_struct_plain",
                "scenario": "typed_scalar_array",
                "typed_shape": "typed_scalar_array",
                "row_count": 10,
                "targets": ["jsono"],
            },
            Path("unused.parquet"),
        )

        self.assertIn(
            'SELECT CAST(payload AS STRUCT(jsono STRUCT("body$2" STRUCT(',
            query.timed_sql,
        )
        self.assertNotIn("jsono(payload)", query.timed_sql)
        self.assertIn("CREATE OR REPLACE TEMP TABLE _bench_struct_in", query.prepare_sql[0])

    def test_existing_nested_typed_payload_keeps_its_shape(self) -> None:
        payload_sql = run_benchmarks.typed_struct_payload_sql("nested_typed")

        self.assertIn("arr := [i, NULL, i + 1]", payload_sql)
        self.assertNotIn("products :=", payload_sql)

    def test_jsono_merge_patch_query_uses_constant_typed_patch(self) -> None:
        query = run_benchmarks.build_jsono_query(
            {
                "operation": "merge_patch",
                "scenario": "nested_small_patch",
                "json_column": "json_nested",
                "patch_object": {"event_name": "page_view"},
                "targets": ["jsono", "json"],
            },
            Path("events.parquet"),
        )

        self.assertNotIn("AS patch", query.prepare_sql[0])
        self.assertIn(
            "SELECT jsono_merge_patch(base, jsono({'event_name': 'page_view'})) AS r",
            query.timed_sql,
        )

    def test_jsono_extract_jsono_query_uses_single_path_api(self) -> None:
        query = run_benchmarks.build_jsono_query(
            {
                "operation": "extract_jsono",
                "scenario": "nested_top_key",
                "json_column": "json_nested",
                "path": "event_name",
                "targets": ["jsono", "json"],
            },
            Path("events.parquet"),
        )

        self.assertIn("SELECT jsono_extract(t, 'event_name') AS r", query.timed_sql)

    def test_jsono_extract_string_query_uses_index_path_api(self) -> None:
        query = run_benchmarks.build_jsono_query(
            {
                "operation": "extract_string",
                "scenario": "nested_array_index",
                "json_column": "json_nested",
                "base_path": "$.ec_items",
                "path": 0,
                "targets": ["jsono", "json"],
            },
            Path("events.parquet"),
        )

        self.assertIn(
            "SELECT jsono_extract_string(jsono_extract(t, '$.ec_items'), 0) AS r",
            query.timed_sql,
        )

    def test_jsono_parse_shred_query_shreds_in_timed_section(self) -> None:
        query = run_benchmarks.build_jsono_query(
            {
                "operation": "parse_shred",
                "scenario": "field_sample_nested",
                "json_column": "event_properties",
                "shredding": {"clientID": "VARCHAR"},
                "targets": ["jsono"],
            },
            Path("events.parquet"),
        )

        self.assertEqual(query.prepare_sql, ())
        self.assertIn(
            'jsono(event_properties::VARCHAR, shredding := \'{"clientID":"VARCHAR"}\')',
            query.timed_sql,
        )

    def test_jsono_extract_string_query_materializes_shredded_input(self) -> None:
        query = run_benchmarks.build_jsono_query(
            {
                "operation": "extract_string",
                "scenario": "field_sample_shred_hit",
                "json_column": "event_properties",
                "shredding": {"clientID": "VARCHAR"},
                "path": "$.clientID",
                "targets": ["jsono"],
            },
            Path("events.parquet"),
        )

        self.assertIn(
            'jsono(event_properties::VARCHAR, shredding := \'{"clientID":"VARCHAR"}\')',
            query.prepare_sql[0],
        )
        self.assertIn("SELECT jsono_extract_string(t, '$.clientID') AS r", query.timed_sql)
        self.assertNotIn("shredding", query.timed_sql)

    def test_jsono_group_merge_keyed_query_materializes_input_and_keys(self) -> None:
        query = run_benchmarks.build_jsono_query(
            {
                "operation": "group_merge_keyed_max_jsono",
                "scenario": "wide_shredded_keyed_many_groups",
                "json_column": "json_wide_flat",
                "shredding": {"event_name": "VARCHAR"},
                "group_col": "g1e4",
                "targets": ["jsono"],
            },
            Path("wide_flat_100k.parquet"),
        )

        self.assertIn(
            'jsono(json_wide_flat::VARCHAR, shredding := \'{"event_name":"VARCHAR"}\') AS t',
            query.prepare_sql[0],
        )
        self.assertIn("g1e4 AS g", query.prepare_sql[0])
        self.assertIn("row_num AS k_ts", query.prepare_sql[0])
        self.assertIn("(row_num % 1000000)::UBIGINT AS k_secondary", query.prepare_sql[0])
        self.assertIn(
            "SELECT jsono_group_merge_max(t, row(k_ts, k_secondary)) AS r",
            query.timed_sql,
        )
        self.assertIn("GROUP BY g", query.timed_sql)
        self.assertNotIn("jsono(", query.timed_sql)

    def test_jsono_group_merge_keyed_pair_query_materializes_inputs_and_keys(
        self,
    ) -> None:
        query = run_benchmarks.build_jsono_query(
            {
                "operation": "group_merge_keyed_pair_jsono",
                "scenario": "wide_keyed_pair_medium_group_rows",
                "wide_json_column": "json_wide_payload",
                "wide_shredding": {"event_name": "VARCHAR", "secondaryID": "VARCHAR"},
                "detail_json_column": "json_detail_payload",
                "group_col": "g_medium_group_rows",
                "targets": ["jsono"],
            },
            Path("keyed_pair_1M.parquet"),
        )

        self.assertIn(
            'jsono(json_wide_payload::VARCHAR, shredding := \'{"event_name":"VARCHAR","secondaryID":"VARCHAR"}\') AS wide_payload',
            query.prepare_sql[0],
        )
        self.assertIn(
            "jsono(json_detail_payload::VARCHAR) AS detail_payload",
            query.prepare_sql[0],
        )
        self.assertIn("g_medium_group_rows AS g", query.prepare_sql[0])
        self.assertIn("row_num AS k_ts", query.prepare_sql[0])
        self.assertIn("(row_num % 1000000)::UBIGINT AS k_secondary", query.prepare_sql[0])
        self.assertIn(
            "jsono_group_merge_min(wide_payload, row(k_ts, k_secondary)) AS wide_payload",
            query.timed_sql,
        )
        self.assertIn(
            "jsono_group_merge_max(detail_payload, row(k_ts, k_secondary)) AS detail_payload",
            query.timed_sql,
        )
        self.assertIn("GROUP BY g", query.timed_sql)
        self.assertNotIn("jsono(", query.timed_sql)

    def test_jsono_project_paths_query_is_filterless_multi_extract(self) -> None:
        query = run_benchmarks.build_jsono_query(
            {
                "operation": "project_paths",
                "scenario": "field_sample_plain",
                "json_column": "event_properties",
                "paths": ["$.clientID", "$.browser"],
                "targets": ["jsono", "json"],
            },
            Path("events.parquet"),
        )

        self.assertIn("jsono(event_properties::VARCHAR)", query.prepare_sql[0])
        self.assertIn("t->>'$.clientID' AS p0", query.timed_sql)
        self.assertIn("t->>'$.browser' AS p1", query.timed_sql)
        self.assertNotIn("WHERE", query.timed_sql)

    def test_core_project_paths_query_reads_text_directly(self) -> None:
        query = run_benchmarks.build_json_query(
            {
                "operation": "project_paths",
                "scenario": "field_sample_plain",
                "json_column": "event_properties",
                "paths": ["$.clientID", "$.browser"],
                "targets": ["jsono", "json"],
            },
            Path("events.parquet"),
        )

        self.assertEqual(query.prepare_sql, ())
        self.assertIn("event_properties->>'$.clientID' AS p0", query.timed_sql)
        self.assertIn("event_properties->>'$.browser' AS p1", query.timed_sql)

    def test_jsono_optimizer_project_query_exercises_repeated_extracts(self) -> None:
        query = run_benchmarks.build_jsono_query(
            {
                "operation": "optimizer_project",
                "scenario": "repeated_filter_project",
                "json_column": "json_nested",
                "targets": ["jsono"],
            },
            Path("events.parquet"),
        )

        self.assertIn("t->>'$.event_name' = 'page_view'", query.timed_sql)
        self.assertIn("t->>'$.device_type' = 'mobile'", query.timed_sql)
        self.assertIn("t->>'$.geo_country' IN ['US', 'DE', 'ES']", query.timed_sql)
        self.assertIn("t->>'$.user_id' AS user_id", query.timed_sql)
        self.assertIn("MIN(CAST(t->>'$.event_ts' AS BIGINT))", query.timed_sql)
        self.assertIn("GROUP BY user_id", query.timed_sql)

    def test_jsono_filter_paths_query_keeps_wide_miss_first(self) -> None:
        missing_values = [f"__jsono_missing_{index:04d}__" for index in range(1024)]
        query = run_benchmarks.build_jsono_query(
            {
                "operation": "filter_paths",
                "scenario": "in_miss_1024",
                "json_column": "json_nested",
                "predicates": [
                    {"path": "$.event_name", "values": missing_values},
                    {"path": "$.device_type", "values": ["mobile", "desktop", "tablet"]},
                ],
                "targets": ["jsono"],
            },
            Path("events.parquet"),
        )

        event_predicate = query.timed_sql.index("t->>'$.event_name' IN")
        device_predicate = query.timed_sql.index("t->>'$.device_type' IN")
        self.assertLess(event_predicate, device_predicate)
        self.assertEqual(query.timed_sql.count("__jsono_missing_"), 1024)
        self.assertIn("'__jsono_missing_0000__'", query.timed_sql)
        self.assertIn("'__jsono_missing_1023__'", query.timed_sql)

    def test_core_extract_string_query_uses_core_json_baseline(self) -> None:
        query = run_benchmarks.build_json_query(
            {
                "operation": "extract_string",
                "scenario": "nested_array_index",
                "json_column": "json_nested",
                "base_path": "$.ec_items",
                "path": 0,
                "targets": ["jsono", "json"],
            },
            Path("events.parquet"),
        )

        self.assertIn(
            "SELECT json_extract_string(json_extract(json_nested, '$.ec_items'), 0) AS r",
            query.timed_sql,
        )


class GroupObjectBenchmarkTest(unittest.TestCase):
    def test_every_input_row_is_a_member_of_its_group_object(self) -> None:
        (scenario_config,) = [
            scenario for scenario in run_benchmarks.SCENARIOS if scenario["operation"] == "group_object_jsono"
        ]
        target = run_benchmarks.Target("current", "jsono", run_benchmarks.JSONO_EXTENSION_PATH)
        conn = run_benchmarks.create_connection(target)
        with tempfile.TemporaryDirectory() as temp_dir:
            data_path = Path(temp_dir) / "events.parquet"
            conn.execute(f"""
                COPY (
                    SELECT '{{"n": ' || i || '}}' AS json_flat, i % 3 AS {scenario_config["group_col"]}
                    FROM range(10) AS t(i)
                ) TO {run_benchmarks.sql_string(str(data_path))}
                """)
            query = run_benchmarks.build_query(target, scenario_config, data_path)
            run_benchmarks.prepare_case(conn, query)
            conn.execute(query.timed_sql)

        groups = conn.execute("""
            SELECT list_sort(ARRAY(SELECT (member.value->>'n')::INTEGER FROM json_each(to_json(r)) AS member)) AS rows
            FROM _bench_out
            ORDER BY rows
            """).fetchall()
        self.assertEqual(groups, [([0, 3, 6, 9],), ([1, 4, 7],), ([2, 5, 8],)])


class GroupPatchWindowBenchmarkTest(unittest.TestCase):
    def test_the_window_folds_each_snapshot_patch_stream_back_into_the_snapshots(self) -> None:
        target = run_benchmarks.Target("current", "jsono", run_benchmarks.JSONO_EXTENSION_PATH)
        conn = run_benchmarks.create_connection(target)
        with tempfile.TemporaryDirectory() as temp_dir:
            data_path = Path(temp_dir) / "diff_pairs.parquet"
            # Three objects of four snapshots each, written newest first, so the file order is not the snapshot
            # order; a key k0 or k1 comes and goes between consecutive snapshots.
            conn.execute(f"""
                COPY (
                    SELECT i % 3 AS transaction_id, (i // 3 + 1)::UBIGINT AS seq,
                        json_object('n', i, 'k' || (i // 3 % 2), i // 3) AS snapshot_json
                    FROM range(12) AS t(i)
                    ORDER BY i DESC
                ) TO {run_benchmarks.sql_string(str(data_path))}
                """)
            for operation in ("group_patch_keyed_max_window_jsono", "group_merge_keyed_max_window_jsono"):
                (scenario_config,) = [
                    scenario
                    for scenario in run_benchmarks.SCENARIOS
                    if scenario["operation"] == operation and scenario["scenario"] == "snapshot_diffs"
                ]
                query = run_benchmarks.build_query(target, scenario_config, data_path)
                run_benchmarks.prepare_case(conn, query)
                # The stream starts at each object's first snapshot (seq 1, n < 3), its diff from nothing.
                first = conn.execute("""
                    SELECT list_sort(list((to_json(t)->>'n')::INTEGER)) FROM _bench_in
                    WHERE (g, k_ts) IN (SELECT (g, min(k_ts)) FROM _bench_in GROUP BY g)
                    """).fetchone()[0]
                conn.execute(query.timed_sql)
                folded = conn.execute("SELECT list_sort(list(to_json(r)::VARCHAR)) FROM _bench_out").fetchone()[0]
                snapshots = conn.execute(f"""
                    SELECT list_sort(list(to_json(jsono(snapshot_json::VARCHAR))::VARCHAR))
                    FROM {run_benchmarks.table_sql(data_path)}
                    """).fetchone()[0]
                with self.subTest(operation=operation):
                    self.assertEqual(first, [0, 1, 2])
                    if operation == "group_patch_keyed_max_window_jsono":
                        self.assertEqual(folded, snapshots)
                    else:
                        # jsono_group_merge_max reads the null of a dropped key as "no information" and keeps it.
                        self.assertNotEqual(folded, snapshots)


class RequirePreloadTest(unittest.TestCase):
    def test_stops_before_any_case_when_a_required_library_is_not_mapped(self) -> None:
        argv = ["run_benchmarks.py", "--require-preload", "/usr/lib64/libjemalloc.so.2", "--list"]
        with (
            patch.object(run_benchmarks, "get_preloaded_libraries", return_value=[]),
            patch.object(run_benchmarks, "build_cases") as build_cases,
            patch.object(sys, "argv", argv),
            self.assertRaises(SystemExit) as stop,
        ):
            run_benchmarks.main()
        self.assertEqual(stop.exception.code, 2)
        build_cases.assert_not_called()


class PreloadedLibrariesTest(unittest.TestCase):
    def test_reports_only_preloaded_libraries_present_in_the_memory_map(self) -> None:
        maps = (
            "7f00-7f10 r-xp 00000000 08:01 42 /usr/lib64/libjemalloc.so.2\n"
            "7f10-7f20 r-xp 00000000 08:01 43 /usr/lib64/libtcmalloc.so.4\n"
            "7f20-7f30 rw-p 00000000 00:00 0\n"
        )
        preload = "/usr/lib64/libjemalloc.so.2:/usr/lib64/missing.so libtcmalloc.so.4 libmissing.so"
        with (
            patch.object(environment.platform, "system", return_value="Linux"),
            patch.dict(environment.os.environ, {"LD_PRELOAD": preload}),
            patch("builtins.open", mock_open(read_data=maps)),
        ):
            self.assertEqual(environment.get_preloaded_libraries(), ["/usr/lib64/libjemalloc.so.2", "libtcmalloc.so.4"])

    def test_reports_nothing_outside_linux(self) -> None:
        with (
            patch.object(environment.platform, "system", return_value="Darwin"),
            patch.dict(environment.os.environ, {"LD_PRELOAD": "/usr/lib64/libjemalloc.so.2"}),
        ):
            self.assertEqual(environment.get_preloaded_libraries(), [])

    def test_reports_nothing_without_ld_preload(self) -> None:
        with patch.dict(environment.os.environ, clear=True):
            self.assertEqual(environment.get_preloaded_libraries(), [])


class RunBenchmarksDataPathTest(unittest.TestCase):
    def test_missing_data_file_names_its_generator_only_for_generated_data(self) -> None:
        target = run_benchmarks.Target("current", "jsono", Path("jsono.duckdb_extension"))
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            expected_hints = {
                data_dir / "ecom_10k.parquet": "--kind ecom --size 10k\n",
                data_dir / "keyed_pair_1M.parquet": "--kind keyed_pair --size 1M\n",
                data_dir
                / "field_sample"
                / "events_nested.parquet": "bench/generate_data.py does not generate this file\n",
            }
            for data_path, expected_hint in expected_hints.items():
                output = io.StringIO()
                with (
                    patch.object(config, "DATA_DIR", data_dir),
                    contextlib.redirect_stdout(output),
                    self.assertRaises(SystemExit) as stop,
                ):
                    run_benchmarks.run_benchmarks(
                        [target],
                        [(target, "100k", {"operation": "extract_string", "scenario": "s", "data_file": data_path})],
                        runs=1,
                        thread_modes=[1],
                    )

                self.assertEqual(stop.exception.code, 2)
                self.assertTrue(output.getvalue().endswith(expected_hint), output.getvalue())

    def test_parse_shred_result_stores_struct_constructor_checksum(self) -> None:
        target = run_benchmarks.Target("current", "jsono", Path("jsono.duckdb_extension"))
        checksum = {"rows": 4, "hash_sum": "12", "json_bytes": 34}

        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch.object(run_benchmarks, "create_connection", return_value=Mock()),
            patch.object(run_benchmarks, "build_query", return_value=Mock()),
            patch.object(
                run_benchmarks,
                "run_single_benchmark",
                return_value={"min_ms": 1.0, "median_ms": 1.0, "max_ms": 1.0},
            ),
            patch.object(
                run_benchmarks,
                "collect_struct_constructor_checksum",
                return_value=checksum,
            ),
        ):
            data_path = Path(temp_dir) / "events_nested.parquet"
            data_path.touch()
            results = run_benchmarks.run_benchmarks(
                [target],
                [
                    (
                        target,
                        "245760",
                        {
                            "operation": "parse_shred",
                            "scenario": "field_sample_nested",
                            "row_count": 245_760,
                            "data_file": data_path,
                            "json_column": "event_properties",
                            "shredding": {"clientID": "VARCHAR"},
                            "targets": ["jsono"],
                        },
                    )
                ],
                runs=1,
                thread_modes=[1],
            )

        self.assertEqual(results[0]["result_checksum"], checksum)

    def test_filter_paths_result_stores_matched_checksum(self) -> None:
        target = run_benchmarks.Target("current", "jsono", Path("jsono.duckdb_extension"))
        checksum = {"matched": 0}

        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch.object(run_benchmarks, "create_connection", return_value=Mock()),
            patch.object(run_benchmarks, "build_query", return_value=Mock()),
            patch.object(
                run_benchmarks,
                "run_single_benchmark",
                return_value={"min_ms": 1.0, "median_ms": 1.0, "max_ms": 1.0},
            ),
            patch.object(run_benchmarks, "collect_filter_paths_checksum", return_value=checksum),
        ):
            data_path = Path(temp_dir) / "events.parquet"
            data_path.touch()
            results = run_benchmarks.run_benchmarks(
                [target],
                [
                    (
                        target,
                        "100k",
                        {
                            "operation": "filter_paths",
                            "scenario": "in_miss_1024",
                            "data_file": data_path,
                            "json_column": "json_nested",
                            "predicates": [
                                {"path": "$.event_name", "values": ["missing"]},
                                {"path": "$.device_type", "values": ["mobile"]},
                            ],
                            "targets": ["jsono"],
                        },
                    )
                ],
                runs=1,
                thread_modes=[1],
            )

        self.assertEqual(results[0]["result_checksum"], checksum)

    def test_reshred_result_stores_struct_constructor_checksum(self) -> None:
        target = run_benchmarks.Target("current", "jsono", Path("jsono.duckdb_extension"))
        checksum = {"rows": 4, "hash_sum": "12", "json_bytes": 34}

        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch.object(run_benchmarks, "create_connection", return_value=Mock()),
            patch.object(run_benchmarks, "build_query", return_value=Mock()),
            patch.object(
                run_benchmarks,
                "run_single_benchmark",
                return_value={"min_ms": 1.0, "median_ms": 1.0, "max_ms": 1.0},
            ),
            patch.object(run_benchmarks, "collect_struct_constructor_checksum", return_value=checksum),
        ):
            data_path = Path(temp_dir) / "events.parquet"
            data_path.touch()
            results = run_benchmarks.run_benchmarks(
                [target],
                [
                    (
                        target,
                        "100k",
                        {
                            "operation": "reshred",
                            "scenario": "widening",
                            "data_file": data_path,
                            "json_column": "json_flat",
                            "source_spec": {"event_name": "VARCHAR"},
                            "target_spec": {"event_name": "VARCHAR", "user_id": "VARCHAR"},
                            "targets": ["jsono"],
                        },
                    )
                ],
                runs=1,
                thread_modes=[1],
            )

        self.assertEqual(results[0]["result_checksum"], checksum)

    def test_closes_previous_target_connection_before_opening_next(self) -> None:
        first = run_benchmarks.Target("first", "jsono", Path("first.duckdb_extension"))
        second = run_benchmarks.Target("second", "jsono", Path("second.duckdb_extension"))
        scenario_config = {
            "operation": "shape_plan_recovery_transform",
            "scenario": "stable_only",
            "size": "100k",
            "row_count": 100_000,
            "shape_stream": "stable_only",
            "targets": ["jsono"],
        }
        events: list[str] = []

        def create_connection(target: run_benchmarks.Target) -> Mock:
            events.append(f"create:{target.label}")
            conn = Mock()
            conn.close.side_effect = lambda: events.append(f"close:{target.label}")
            return conn

        def run_single_benchmark(conn: Mock, query: run_benchmarks.BenchmarkQuery, runs: int) -> dict:
            del conn, query, runs
            events.append("run")
            return {"min_ms": 1.0, "median_ms": 1.0, "max_ms": 1.0}

        with (
            patch.object(run_benchmarks, "create_connection", side_effect=create_connection),
            patch.object(
                run_benchmarks,
                "run_single_benchmark",
                side_effect=run_single_benchmark,
            ),
        ):
            run_benchmarks.run_benchmarks(
                [first, second],
                [
                    (first, "100k", scenario_config),
                    (second, "100k", scenario_config),
                ],
                runs=1,
                thread_modes=[1],
            )

        self.assertEqual(
            events,
            [
                "create:first",
                "run",
                "close:first",
                "create:second",
                "run",
                "close:second",
            ],
        )

    def test_synthetic_parse_struct_does_not_require_events_parquet(self) -> None:
        self.assertFalse(
            run_benchmarks.case_uses_data_path(
                {
                    "operation": "parse_struct",
                    "scenario": "typed_scalar_array",
                    "typed_shape": "typed_scalar_array",
                    "size": "1M",
                    "row_count": 1_000_000,
                    "targets": ["jsono"],
                }
            )
        )

    def test_field_sample_parse_struct_requires_its_parquet(self) -> None:
        self.assertTrue(
            run_benchmarks.case_uses_data_path(
                {
                    "operation": "parse_struct",
                    "scenario": "field_sample_typed_products",
                    "struct_spec": {"products": [{"name": "VARCHAR"}]},
                    "targets": ["jsono"],
                }
            )
        )

    def test_shape_plan_recovery_transform_does_not_require_events_parquet(
        self,
    ) -> None:
        target = run_benchmarks.Target("current", "jsono", Path("jsono.duckdb_extension"))
        scenario_config = {
            "operation": "shape_plan_recovery_transform",
            "scenario": "stable_only",
            "size": "100k",
            "row_count": 100_000,
            "shape_stream": "stable_only",
            "targets": ["jsono"],
        }
        conn = Mock()

        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch.object(run_benchmarks, "DATA_DIR", Path(temp_dir)),
            patch.object(run_benchmarks, "create_connection", return_value=conn),
            patch.object(
                run_benchmarks,
                "run_single_benchmark",
                return_value={"min_ms": 1.0, "median_ms": 1.0, "max_ms": 1.0},
            ),
        ):
            results = run_benchmarks.run_benchmarks(
                [target],
                [(target, "100k", scenario_config)],
                runs=1,
                thread_modes=[1],
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["operation"], "shape_plan_recovery_transform")
        self.assertEqual(results[0]["row_count"], 100_000)


class CompareResultsCompatibilityTest(unittest.TestCase):
    def test_schema2_baseline_matches_highest_thread_latest_result(self) -> None:
        diff = compare_results.generate_diff(
            {
                "schema_version": 2,
                "results": [
                    {
                        "id": "current/parse/10k/flat",
                        "median_ms": 100.0,
                    }
                ],
            },
            {
                "schema_version": 4,
                "results": [
                    {
                        "id": "current/parse/10k/flat/t1",
                        "threads": 1,
                        "median_ms": 200.0,
                    },
                    {
                        "id": "current/parse/10k/flat/t8",
                        "threads": 8,
                        "median_ms": 95.0,
                    },
                ],
            },
            0.0,
            0.01,
        )

        self.assertEqual(diff["summary"]["missing_in_baseline"], 0)
        self.assertEqual(diff["summary"]["missing_in_latest"], 0)
        self.assertEqual(len(diff["cases"]), 1)
        self.assertEqual(diff["cases"][0]["id"], "current/parse/10k/flat")
        self.assertEqual(diff["cases"][0]["current_ms"], 95.0)


if __name__ == "__main__":
    unittest.main()
