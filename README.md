# DuckDB JSONO

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Main Extension Distribution Pipeline](https://github.com/Flamefork/duckdb-jsono/actions/workflows/MainDistributionPipeline.yml/badge.svg)](https://github.com/Flamefork/duckdb-jsono/actions/workflows/MainDistributionPipeline.yml)

A DuckDB extension for analytics-optimized JSON storage and queries.

- **Parse one time, read many times.** `jsono(payload)` converts a JSON document into a pre-parsed binary value. Queries navigate the binary structure and do not parse text again.
- **Columnar reads of hot paths.** With `shredding := spec`, the same constructor also shreds hot paths (the paths that queries read most) into typed columns. Filters and extractions on these paths read narrow typed columns and can prune Parquet row groups. `->>` and `to_json` do not change, and the conversion is lossless.
- **A typed SQL toolset.** One-pass projection into a typed `STRUCT` (`jsono_transform`), merge aggregates for observations and for RFC 7396 patches, structural diff, and introspection of the document, the row, and the type — see the [Function reference](#function-reference).

> [!WARNING]
> This extension is experimental. The maintainer does not write C++ professionally and maintains the extension on a best-effort basis. Rough edges are possible. The extension is not hardened for production. Do tests of the behavior and the performance on your own data before you use the extension. Give feedback and contributions through GitHub.

> [!NOTE]
> **Stability.** Stored values stay readable across upgrades: a newer build reads the values that an older release wrote. The SQL API is not frozen: function names and signatures can change while the version is `0.x`.

## Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [The JSONO format](#the-jsono-format)
- [Function reference](#function-reference)
- [Troubleshooting](#troubleshooting)
- [Configuration](#configuration)
- [Interop and limits](#interop-and-limits)
- [Build from source](#build-from-source)
- [Development](#development)
- [Benchmarks](#benchmarks)
- [Contributing](#contributing)
- [License](#license)

## Installation

Install the extension from the [DuckDB Community Extensions](https://duckdb.org/community_extensions/) repository:

```sql
INSTALL jsono FROM community;
LOAD jsono;
```

Community builds are signed. No special flags are necessary.

For development, or for a platform that has no community build, see [Build from source](#build-from-source).

## Quick Start

> [!NOTE]
> JSONO is a format, not a SQL type. There is no `JSONO` name for a `CAST` or a column definition — see [The JSONO format](#the-jsono-format).

```sql
SELECT jsono_transform(
    jsono('{"id": 42, "name": "duck", "active": true}'),
    {id: 'BIGINT', name: 'VARCHAR', active: 'BOOLEAN'}
);
-- {'id': 42, 'name': duck, 'active': true}
```

Convert a column to JSONO when queries will read the same JSON values many times:

```sql
CREATE TABLE events AS
SELECT jsono(payload) AS payload_jsono
FROM read_parquet('events.parquet');

SELECT (jsono_transform(payload_jsono, {user_id: 'VARCHAR', event_ts: 'BIGINT'})).*
FROM events;
```

## The JSONO format

JSONO is a format. It is not a SQL type. A JSONO value is the extension's pre-parsed binary version of a JSON document, carried in a plain nested `STRUCT`:

```text
STRUCT                             -- a JSONO value
└─ jsono                           -- the layout anchor field
   ├─ body$2                       -- the document body
   │  ├─ slots          BLOB
   │  ├─ key_heap       BLOB
   │  ├─ string_heap    BLOB
   │  ├─ skips          BLOB
   │  ├─ lengths        BLOB
   │  └─ nums           BLOB
   └─ shreds$2                     -- shredded values only
      ├─ $jsono$set                -- reserved fields (marker, spill bitmap)
      ├─ $jsono$spill$…
      └─ <encoded path>  <TYPE>    -- one typed lane per shredded path
```

Each storage layer (DuckDB-native, Parquet, DuckLake) sees this same shape.

There is no `JSONO` type name to use in a `CAST` or in a column definition. Make values with `jsono(...)`; declare columns with `jsono_storage_type()`. The functions, the `->` / `->>` operators, and `to_json` identify the `STRUCT` shape itself, so a value that comes back from Parquet or DuckLake binds with no cast.

The field names are physical storage details, not a public API. A shred field name is the encoded form of its path; read the lane set with `jsono_layout_lanes(value)`. The `$N` suffixes are layout revisions. A value that this build cannot decode — a foreign revision, an unreadable header — fails loudly on read, never silently incorrect; only an absent value (a slots blob too short for a header) reads as SQL `NULL`.

The binary layout of the body BLOBs, the lane-name encoding, and the revision history are specified in [jsono_format.md](docs/jsono_format.md).

### Shredded storage

With `shredding := spec`, [`jsono()`](#jsonovalue-shredding) fills the `shreds$2` branch above: each path in the spec gets a typed lane column, and the residual keeps the rest of the document. Reads do not change — `->>`, `jsono_extract_string`, `to_json`, and the casts operate the same as on a plain value. But an extraction of a shredded path becomes a direct read of its typed lane, which the planner can push down and prune on.

The usual workflow has three steps:

1. Aggregate the plain column with [`jsono_suggest_shredding`](#jsono_suggest_shredding) to get a spec string.
2. Construct the shredded column with [`jsono(value, shredding := spec)`](#jsonovalue-shredding).
3. Measure the lanes with [`jsono_shred_stats`](#jsono_shred_stats).

The conversion is lossless. `to_json` reconstructs the initial document, and a path that is not in the spec still reads from the residual. A value that does not fit its shred type (a string in a `BIGINT` lane, an explicit JSON `null`, a missing key) stays in the residual with no change. A top-level shredded path is stored one time — in the lane, not also in the residual — so the shredded column is usually smaller than the plain column for the same data.

```sql
SELECT to_json(jsono('{"kind":"commit","time_us":1700,"extra":"e1"}',
                     shredding := '{"$.kind": "VARCHAR", "$.time_us": "BIGINT"}'));
-- {"extra":"e1","kind":"commit","time_us":1700}
```

The shredded shape survives a plain Parquet round trip, and the scalar lanes keep projection and filter pushdown. Values with different shred sets combine freely: a set operation, a `CASE`, or a `COALESCE` merges them on the union of the shred sets, and an `INSERT` into a column with a different shred set — including a fully different one — reshreds losslessly (a path with no lane in the target stays in the residual). The lane fields are stored in canonical order (sorted by name), so the same shred set always makes the identical column type.

To change the shred set of an existing column, rewrite the column through `jsono(value, shredding := spec)` with the new spec. Do not edit the shred fields with DDL — a field name that the codec did not make refuses JSON reads (see [Troubleshooting](#a-jsono-column-answers-null-or-refuses-reads)).

Most reads use the lanes directly. A read of a path that has a scalar lane and no lane below it — as text (`->>`) or as JSON (`->`, `json_extract`, `jsono_extract`, `jsono_type`) — uses that lane and the residual, and no other lane. A read that requires more of the logical value first reconstructs it to plain JSONO, at a 3–10× per-row cost. The usual examples are a `jsono_transform` field that goes down into an array shred, a `->` of an array shred, and a `->` of an object that has a lane in it. The plan shows this: see [Is my read pushed down?](#is-my-read-pushed-down).

The *shred manifest* protects the data when the extension optimizer is not available (a different process, `SET disabled_optimizers='extension'`). Each shredded value records in its residual which of its paths are shredded, and their types. A raw struct cast that removes a lane makes the record disagree with the data, and a read of such a narrowed row causes an error instead of silent partial data: a read of the full value for a removed lane anywhere in it, a read of one path for a removed lane that reaches its answer. The record is in the value's own blobs, so the protection rides through Parquet and DuckLake.

A lane that DuckDB converts to another type after the write reads as the value the row wrote. DuckDB converts a lane when files with different lane types are read together (with `union_by_name`, the lane takes the common type; without it, the type of the first file), and when a `UNION` runs without the extension optimizer. The manifest names the written type, and every read — `->>`, a JSON read, the full value, an `INSERT` that reshreds — answers as on the written document:

```sql
COPY (SELECT jsono('{"n":7}', shredding := '{"$.n": "BIGINT"}') AS d) TO 'a.parquet';
COPY (SELECT jsono('{"n":"x"}', shredding := '{"$.n": "VARCHAR"}') AS d) TO 'b.parquet';

-- the lane is VARCHAR in this scan; the first row still reads its number
SELECT d -> '$.n', jsono_type(d, '$.n')
FROM read_parquet(['a.parquet', 'b.parquet'], union_by_name := true);
-- 7     BIGINT
-- "x"   VARCHAR
```

Some conversions lose the written value: an integer of magnitude 2^53 or more in a `DOUBLE` lane, `BIGINT` read as `BOOLEAN` without `union_by_name`. A read whose answer depends on such a value causes an error that names the path and both types. The read of the full value is such a read for every value in it. `jsono_type` of the path and a `CAST(... ->> ... AS DOUBLE)` of an integer rounded into a `DOUBLE` do not depend on which value it was, and answer. The exception is a `UBIGINT` value that rounds to exactly 2^63: integers on both sides of 2^63 round to it, and their `jsono_type` differs, so `jsono_type` causes the error too. To read such rows, read their files separately, or reshred the files to one lane type with `jsono(value, shredding := spec)`.

### Get row-group pruning

A filter over shredded Parquet data prunes row groups (skips them on the per-row-group min/max statistics) only under the two conditions below. Without them, the scan reads the full file.

- **Filter a typed shred in its own type.** A `VARCHAR` shred prunes on the plain `payload ->> '$.kind' = 'commit'`. A numeric or boolean shred prunes only when the comparison is in the shred's type: `CAST(payload ->> '$.time_us' AS BIGINT) = 1700`, not the string form `payload ->> '$.time_us' = '1700'`. `->>` is textual. So the string form compares the shred after a conversion back to text. That is a computed expression: the scan cannot push it down and reads each row group. To get pruning on a typed shred, compare with `CAST(... AS <shred type>)`, or project the typed value with `jsono_transform`.
- **Cluster the rows on the leaf at write time.** Pruning is possible only when each row group holds a separate range of the filtered path. So add `ORDER BY` on that path to the `CREATE TABLE … AS SELECT` (or to the `COPY`). Without this order, each row group contains the full domain, and the scan cannot skip a row group. This order also improves compression. So one `ORDER BY` on the primary filter path helps two times.

```sql
CREATE TABLE events AS
SELECT jsono(payload, shredding := '{"$.kind": "VARCHAR", "$.time_us": "BIGINT"}') AS payload
FROM read_parquet('events.parquet')
ORDER BY CAST(payload ->> '$.time_us' AS BIGINT);   -- cluster on the hot filter path

-- prunes to the matching row groups (typed shred compared as BIGINT)
SELECT count(*) FROM events WHERE CAST(payload ->> '$.time_us' AS BIGINT) BETWEEN 1700 AND 1800;
```

**For reads across many Parquet files, use `union_by_name := true`.** A plain multi-file scan (`read_parquet('dir/*.parquet')`, `read_parquet([...])`, or a DuckLake table over many data files) returns no per-file column statistics to the optimizer. Then nothing proves which type each row wrote a lane as, and a shred read becomes a lane read that checks the row's shred set against its manifest (`__jsono_internal_lane_extract_string`). This read uses the lane but cannot prune row groups. With `union_by_name := true`, the engine supplies merged statistics. For files with different shred sets, the engine also recovers statistics, and the lane types of the files show the types the rows wrote. When the statistics of every file prove that no row of it kept the value in the residual, the shred is total, and the read becomes a bare `struct_extract_at` that can prune — the same plan as a single-file read. Otherwise the read is the bare lane with a `COALESCE` fallback to the residual. Both plans stay so when the files differ only in a lane type whose conversion keeps the `->>` text (`BIGINT`, `UBIGINT` or `BOOLEAN` read as `VARCHAR`); files that differ in another lane type read through the lane read that checks each row's manifest. A `BIGINT` lane and a `UBIGINT` lane are not such a pair: `union_by_name` reads them as a `HUGEINT` lane, which is not a jsono lane type: read such files separately. Make this option the default for multi-file shredded facts:

```sql
-- prunes across files; without union_by_name this keeps a non-prunable lane read
SELECT count(*) FROM read_parquet('events/*.parquet', union_by_name := true)
WHERE CAST(payload ->> '$.time_us' AS BIGINT) BETWEEN 1700 AND 1800;
```

## Function reference

Build and convert:

- [`jsono(json)` / `try_jsono(json)`](#jsonojson) — parse JSON text into JSONO, or take the document of a `VARIANT`.
- [`jsono(struct)`](#jsonostruct) — construct JSONO from typed DuckDB values.
- [`to_json(value)`](#to_json) — serialize JSONO back to `JSON`.

Extract and project:

- [`jsono_extract(value, path)` / `value -> path`](#jsono_extract) — one value as JSONO.
- [`jsono_extract_string(value, path)` / `value ->> path`](#jsono_extract_string) — one value as `VARCHAR`.
- [`jsono_transform(value, spec[, on_type_mismatch])`](#jsono_transform) — many fields as a typed `STRUCT`, in one pass.
- [`jsono_entries(value[, key_style, array_style])`](#jsono_entries) — scalar leaves as a key/value list.
- [`jsono_members(value)`](#jsono_members) — every object member with its path, dotted key, type, leaf count, and JSON value.
- [`jsono_array_elements(value[, path])`](#jsono_array_elements) — array elements as a `LIST` of JSONO values.

Merge and aggregate:

- [`jsono_merge_patch(target, patch[, ...])`](#jsono_merge_patch) — RFC 7396 merge patch.
- [`jsono_drop_values(value, values)`](#jsono_drop_values) — remove the object members whose value is in a list, at any depth.
- [`jsono_group_merge(value [ORDER BY ...])`](#jsono_group_merge) — aggregate a stream of observations, where `null` means "no information".
- [`jsono_group_merge_max(value, order_key)` / `jsono_group_merge_min(value, order_key)`](#jsono_group_merge_max--jsono_group_merge_min) — keyed order-independent merge of observations.
- [`jsono_group_patch(value [ORDER BY ...])`](#jsono_group_patch) — aggregate a stream of RFC 7396 patches, where `null` deletes a key.
- [`jsono_group_patch_max(value, order_key)`](#jsono_group_patch_max) — keyed order-independent fold of patches.
- [`jsono_diff(prev, cur[, arrays])`](#jsono_diff) — structural difference of two documents.
- [`jsono_group_array(value [ORDER BY ...])` / `jsono_group_object(key, value)`](#jsono_group_array--jsono_group_object) — collect a group into one array or object.

Shredded storage:

- [`jsono(value, shredding := spec)`](#jsonovalue-shredding) — the shredding constructor.
- [`jsono_suggest_shredding(value[, min_presence, min_fit])`](#jsono_suggest_shredding) — suggest a spec from a plain column.
- [`jsono_shred_stats(value)`](#jsono_shred_stats) — lane and divert rates of a shredded column.

[Introspection](#introspection) — three question groups: the document, this row, the type:

- document: [`jsono_type`, `jsono_keys`, `jsono_array_length`](#introspection)
- row: [`jsono_validate`, `jsono_storage_size`, `jsono_shred_manifest`](#introspection)
- type: [`jsono_layout_diagnose`, `jsono_layout_lanes`, `jsono_storage_type`](#introspection)

**Options.** An option written `name := value` in this reference — `shredding`, `on_type_mismatch`, `key_style`, `array_style`, `arrays`, `min_presence`, `min_fit` — is a declared parameter, so it also takes a positional value in the order the signature lists it:

```sql
-- both return [{'key': a.b, 'value': 1}]
SELECT jsono_entries(jsono('{"a":{"b":1}}'), key_style := 'dotted');
SELECT jsono_entries(jsono('{"a":{"b":1}}'), 'dotted');
```

### `jsono(json)`

`jsono(json)` parses JSON text or a `JSON` value into JSONO. The parse is strict.

```sql
SELECT jsono('{"a":1,"b":"x"}');
```

Invalid or empty input causes an error. Use `try_jsono` if invalid input must become `NULL`:

```sql
SELECT try_jsono('{not json') IS NULL;
```

A `VARIANT` argument is not parsed as text: it becomes the document that its `::JSON` holds — see [VARIANT values as JSONO](#interop-and-limits).

`try_jsono` causes an error only when the query runs out of memory. A limit violation on valid JSON (nesting past the depth limit, a key or a string that is too large) also becomes `NULL`, and you cannot know the difference from invalid input. Use the strict `jsono` when a limit overflow must cause an error and must not drop the row.

Parsing takes its memory from DuckDB's buffer pool, as DuckDB's own JSON functions do, so it counts against `memory_limit`. A document whose parse does not fit causes an `Out of Memory Error` in `jsono`, `try_jsono`, and every cast to JSONO, `TRY_CAST` included — never a `NULL`:

```sql
SET memory_limit = '16MB';
SELECT try_jsono('{' || repeat('"a":1,', 250000) || '"a":1}');
-- Out of Memory Error
```

To parse the text and shred the hot paths in one pass, give a constant `shredding := '{…}'` specification — see [`jsono(value, shredding)`](#jsonovalue-shredding):

```sql
SELECT jsono('{"kind":"commit","time_us":1700}', shredding := '{"$.kind": "VARCHAR", "$.time_us": "BIGINT"}');
```

### `jsono(struct)`

`jsono(struct)` makes JSONO directly from typed DuckDB values. It does not serialize the input through JSON text first.

```sql
SELECT to_json(jsono({'b': 2, 'a': 'x', 'n': NULL, 'arr': ['c', NULL, 'd']}));
```
*Result:*
```json
{"a":"x","arr":["c",null,"d"],"b":2,"n":null}
```

`STRUCT` fields become JSON object keys. `LIST` values become arrays. The function parses `JSON` children as JSON subtrees. `VARCHAR` children stay JSON strings. Exact integer and decimal values do not change.

JSON has no NaN or Infinity representation, so the function refuses non-finite `DOUBLE` values. SQL `NULL` object fields become JSON nulls.

Input types and their JSON output:

| Input type | JSON |
|---|---|
| `BOOLEAN` | `true` / `false` |
| `TINYINT` … `BIGINT`, unsigned narrow ints, `HUGEINT`/`UHUGEINT`/`UBIGINT`, `VARINT`, `DECIMAL` | number, exact digits |
| `FLOAT`, `DOUBLE` | number (the function refuses non-finite values) |
| `VARCHAR` | string |
| `JSON` | parsed subtree |
| `VARIANT` | the subtree of its document, as its `::JSON` gives it, with no text round trip — see [VARIANT values as JSONO](#interop-and-limits) |
| `DATE`, `TIME`(`_NS`), `TIMETZ`, `TIMESTAMP`(`_S`/`_MS`/`_NS`/`TZ`), `UUID`, `ENUM`, `INTERVAL`, `BLOB`, `BIT` | string, identical to the core `to_json` output |
| `STRUCT`, `MAP` | object |
| `LIST`, `ARRAY` | array |
| a `jsono` value | a subtree, with no text round trip (a shredded value is reconstructed first) |

A `MAP` builds an object whose keys are per-row data: the keys become text and are **sorted** (core `to_json` keeps insertion order; the pairs are the same). Two typed keys that make the same text would collapse into one entry, so that case is an error. `UNION` is not supported and gives a bind error.

`TIMESTAMPTZ` values become UTC text (`2024-01-01 12:00:00+00`), independent of the session `TimeZone`: the same instant must make the same bytes — and the same lane statistics — in each session. Core `to_json` writes the same UTC text.

The document root does not have to be an object. `jsono(MAP {...})`, `jsono([1, 2, 3])`, and `jsono(array_value(1, 2))` make object or array documents. The related casts let you `INSERT` a `MAP`, a `LIST`, or an `ARRAY` directly into a JSONO column. A `VARCHAR` root is the text parser by contract. So you cannot construct a scalar root — put the scalar in a list or in an object, or pass it as a `VARIANT`: `jsono(42::VARIANT)` is the document `42`.

A cast of a `STRUCT`, `MAP`, `LIST`, or `ARRAY` to JSONO builds the same document as `jsono(value)`, and it rejects the same values: a non-finite number, a nesting depth past the limit, a key (a `STRUCT` field name too) or a string that is too large, a row too large to store. `CAST` and `INSERT` cause an error. `TRY_CAST` makes only that row `NULL`. Corrupt storage of a JSONO value inside the input still causes an error, also under `TRY_CAST`:

```sql
SELECT to_json(TRY_CAST(s AS STRUCT(jsono STRUCT("body$2" STRUCT(slots BLOB, key_heap BLOB, string_heap BLOB,
    skips BLOB, lengths BLOB, nums BLOB)))))
FROM (VALUES ({'a': 1}), ({'a': 'inf'::DOUBLE})) t(s);
-- {"a":1}
-- NULL
```

The input `STRUCT` has its field names and types, so `jsono(struct)` shreds automatically — the same operation that the [`shredding`](#jsonovalue-shredding) constructor does for text, with no `shredding` argument. The lane per field type (`to_json` output does not change):

| Field type | Lane |
|---|---|
| `BIGINT`, `UBIGINT`, `DOUBLE`, `BOOLEAN`, `VARCHAR` | the same type |
| `TINYINT`/`SMALLINT`/`INTEGER`, `UTINYINT`/`USMALLINT`/`UINTEGER` | `BIGINT` |
| `FLOAT` | `DOUBLE` |
| string-rendered types (`TIMESTAMP`, `DATE`, `UUID`, `ENUM`, `BLOB`, …) | `VARCHAR`, exactly the text that the document holds |
| `LIST<TYPE>` / `ARRAY<TYPE>`, with `TYPE` from the rows above | scalar-array lane |
| `LIST<STRUCT<...>>` with supported scalar children | object-array lane |
| nested `STRUCT` leaves (`$.parent.child`, `$.URL.query_params.utm_source`, …) down to a high depth limit | one lane per leaf |
| `HUGEINT`/`UHUGEINT`/`VARINT`, `DECIMAL`, `MAP`, `NULL`, `JSON` and `VARIANT` subtrees, unsupported lists, leaves past the depth limit | none — the value stays in the residual |

The depth limit exists only to keep a pathologically deep whole-value reconstruction from super-linear cost; a deeper leaf can still be shredded explicitly with `shredding := '{…}'`. Shredding applies to named top-level object fields, which only a `STRUCT` root has — `MAP`, `LIST`, `ARRAY`, and `jsono` roots make plain JSONO, and an embedded `jsono` field is a document, not a struct to walk: it stays in the residual as a whole.

```sql
SELECT typeof(jsono({'kind': 'commit', 'time_us': 1700::BIGINT}));
-- a shredded STRUCT: a `jsono` layout with the body blobs plus one lane per field. Each lane name is
-- the encoding of its path (`ddkmsp0000` VARCHAR for `kind`, `ehkmqpavelpg000` BIGINT for `time_us`).
-- Read the paths back with jsono_layout_lanes(value).
```

### `to_json`

`to_json` serializes JSONO back to compact `JSON`.

```sql
SELECT to_json(jsono('{"b":2,"a":1}'));
```
*Result:*
```json
{"a":1,"b":2}
```

The output shows object keys in sorted byte order. Explicit casts are also available:

```sql
SELECT CAST(jsono('{"a":1}') AS JSON);
SELECT CAST(jsono('{"a":1}') AS VARCHAR);
```

The `JSON` cast and `to_json` make DuckDB's core `JSON` logical type. The bundled `json` extension supplies this type. Each standard DuckDB distribution includes this extension, so no manual setup is necessary.

### `jsono_extract`

`jsono_extract` extracts one value at a constant path. `value -> path` is an alias for the same operation. A plain string path identifies a literal top-level key. A string path that starts with `$` is a [path address](#path-addresses). A `BIGINT` path is an index into an array. Wildcard list extraction and negative array indexes are not supported.

> [!IMPORTANT]
> In a boolean condition, put an operator extraction in parentheses: write `WHERE cond AND (e ->> '$.k') = 'v'`. The `->` operator binds more loosely than a comparison or `IS NULL`, the same as in core `json` — the arrow token is shared with the [lambda syntax](https://duckdb.org/docs/stable/sql/functions/lambda.html), and a lambda body must bind loosely. Without parentheses, DuckDB parses `cond AND e -> '$.k' = 'v'` as `cond AND (e -> ('$.k' = 'v'))` and fails because the path is a `BOOLEAN`. DuckDB v2.0 gives `->>` the tighter precedence, so parentheses are what keeps a condition correct for either operator.

```sql
SELECT CAST(jsono_extract(jsono('{"a.b":"dot","a":{"b":"nested"}}'), 'a.b') AS VARCHAR);
-- "dot"

SELECT CAST(jsono('{"a.b":"dot","a":{"b":"nested"}}') -> '$.a' AS VARCHAR);
-- {"b":"nested"}

SELECT jsono('{"items":[{"name":"duck"}]}') -> 'items' -> 0 ->> 'name';
-- duck
```

A JSON null at the path returns a JSONO null value. A missing path returns SQL `NULL`.

On a shredded value, the read of a path that has a scalar lane keeps the JSON type and the spelling of the value, whether the value is in the lane or stayed in the residual:

```sql
SELECT id, payload -> '$.price' AS price, jsono_type(payload, '$.price') AS type
FROM (SELECT id, jsono(doc, shredding := '{"$.price": "BIGINT", "$.sku": "VARCHAR"}') AS payload
      FROM (VALUES (1, '{"price":10,"sku":"a"}'), (2, '{"price":477.60,"sku":"b"}'), (3, '{"price":"n/a"}')) v(id, doc))
ORDER BY id;
-- 1  10      BIGINT
-- 2  477.60  DOUBLE
-- 3  "n/a"   VARCHAR
```

### `jsono_extract_string`

`jsono_extract_string` extracts one value at a constant path. `value ->> path` is an alias for the same operation. The path rules are the same as for `jsono_extract`:

```sql
SELECT jsono_extract_string(jsono('{"a.b":"dot","a":{"b":"nested"}}'), 'a.b');
-- dot

SELECT jsono('{"a.b":"dot","a":{"b":"nested"}}') ->> 'a.b';
-- dot

SELECT jsono_extract_string(jsono('{"a.b":"dot","a":{"b":"nested"}}'), '$.a.b');
-- nested
```

A JSON string returns text without quotation marks. A number or a boolean returns its JSON text. A JSON null or a missing path returns SQL `NULL`. An array or an object returns compact JSON text.

### `jsono_transform`

`jsono_transform` extracts fields from JSONO into a typed DuckDB `STRUCT`. The `spec` argument must be a constant `STRUCT`. It maps each output field name to an extraction rule.

```sql
SELECT jsono_transform(
    jsono('{"a":42,"b":3.5,"c":"hi","d":true}'),
    {a: 'BIGINT', b: 'DOUBLE', c: 'VARCHAR', d: 'BOOLEAN'}
);
```

A rule is a type shorthand string or a wrapper `STRUCT`. These scalar types are supported:

- `BIGINT`
- `UBIGINT`
- `DOUBLE`
- `VARCHAR`
- `BOOLEAN`

A scalar type that is not in this list causes a bind-time error.

A shorthand reads the top-level key with the same name (the path default is `$."field"`). A wrapper `STRUCT` reads from an explicit JSONPath:

```sql
SELECT jsono_transform(
    jsono('{"event":{"timestamp":1234567890}}'),
    {ts: {type: 'BIGINT', path: '$.event.timestamp'}}
);
```

A path is a [path address](#path-addresses), and it can also have one `[*]` wildcard after a step: `$.user.name`, `$.items[0].id`, `$."my-key"`, `$.tags[*]`.

The constant `on_type_mismatch` argument controls the behavior for a type mismatch:

- `convert` (default): the function does a CAST-type scalar conversion to the requested type. A value that it cannot convert becomes `NULL`.
- `null`: the function keeps the legacy silent-`NULL` behavior. It returns a scalar value only when the stored JSON type is the same as the requested projection type.
- `fail`: the function does the same scalar conversions as `convert`, but it stops with an error when it cannot convert a present value.

A missing path and an explicit JSON `null` return SQL `NULL` in each mode. `on_type_mismatch` applies independently to each projected field and to each wildcard list element.

```sql
SELECT jsono_transform(jsono({'a':'12345'}), {'a':'UBIGINT'});
-- {'a': 12345}

SELECT jsono_transform(jsono({'a':'12345'}), {'a':'UBIGINT'}, on_type_mismatch := 'null');
-- {'a': NULL}

SELECT jsono_transform(jsono({'a':'abc'}), {'a':'UBIGINT'}, on_type_mismatch := 'fail');
-- error: cannot convert value at $.a from VARCHAR to UBIGINT
```

To collect array elements into a typed list, use a list type with one element. To join the elements into one string, use `join_separator`:

```sql
SELECT jsono_transform(
    jsono('{"values":["1",2,true,"bad"]}'),
    {values: {type: ['UBIGINT'], path: '$.values[*]'}}
);
-- {'values': [1, 2, 1, NULL]}

SELECT jsono_transform(
    jsono('{"tags":["a","b","c"]}'),
    {tags: {type: 'VARCHAR', path: '$.tags[*]', join_separator: ','}}
);
```

The field names `type`, `path`, and `join_separator` are reserved in a wrapper `STRUCT`.

### `jsono(value, shredding)`

The named argument `shredding` changes `jsono()` into a *shredding* constructor. It produces a *shredded* `STRUCT` — the JSONO residual plus one typed shred per path in `spec`. [Shredded storage](#shredded-storage) describes the read behavior, pruning, and maintenance; this section gives the input contract and the spec grammar.

The primary form takes JSON **text**. It parses and shreds in one pass. If you give an existing **JSONO** value, the function shreds it directly. A **`VARIANT`** becomes the JSONO value of its document, which the function then shreds. These are the only three permitted `value` inputs. There is no `jsono(struct, shredding := …)` overload, because [`jsono(struct)`](#jsonostruct) already shreds its result. To shred a struct-built value, build it with `jsono({…})` directly. Do not put it in a wrapper.

`spec` is a constant string that holds a JSON object. The object maps each path to its shred type string. This is the same carrier that core json's `json_transform` uses for its spec: JSON keys stay byte-exact, so two case-spellings of one key declare two lanes. The path grammar is the same as in `jsono_transform`, without wildcards. Scalar shreds use `VARCHAR`, `BIGINT`, `UBIGINT`, `DOUBLE`, or `BOOLEAN`. Scalar-array shreds use `VARCHAR[]`, `BIGINT[]`, `UBIGINT[]`, `DOUBLE[]`, or `BOOLEAN[]`. Object-array shreds use `STRUCT(<supported scalar children>)[]`.

A `$` at the start of a path starts a `$.`-rooted path. To shred a document key that starts with `$`, write the key as a quoted step below the root: `'{"$.\"$foo\"": "VARCHAR"}'` shreds the key `$foo`. This is the only reserved spelling in the spec grammar. The storage format itself reserves no key.

```sql
CREATE TABLE events AS
SELECT jsono(payload, shredding := '{"$.kind": "VARCHAR", "$.did": "VARCHAR", "$.time_us": "BIGINT"}') AS payload
FROM read_parquet('events.parquet');

-- queried like any JSONO column; the planner reads the shreds
SELECT payload ->> '$.kind' AS kind, count(*) AS n
FROM events GROUP BY kind;

SELECT max(CAST(payload ->> '$.time_us' AS BIGINT)) FROM events;
```

An array-shred spec gives the object-key path of the array. It does not use an indexed or wildcard element path. Elements or subfields that do not fit the requested shred type stay in the residual skeleton. So reconstruction never loses data and never converts data.

```sql
SELECT to_json(jsono('{"products":[{"id":1,"name":"a"}]}',
                     shredding := '{"$.products": "STRUCT(id UBIGINT, name VARCHAR)[]"}'));
-- {"products":[{"id":1,"name":"a"}]}
```

### `jsono_suggest_shredding`

`jsono_suggest_shredding` aggregates a **plain** JSONO column and returns a `shredding :=` spec string that you can paste. You do not have to select shred paths and types manually.

The function walks each document over the set that the constructor auto-shreds: top-level scalar keys; nested scalar keys (`$.parent.child`, `$.a.b.c` — down to the same high auto-shred depth limit, so web-event leaves such as `$.URL.query_params.utm_source` are included); and top-level arrays (as scalar-array `TYPE[]` or object-array `STRUCT(...)[]`). For each path, the function selects the narrowest lane type that holds each present value losslessly. Nested arrays (`$.parent.items`) are not in that set, although the constructor shreds them. So a nested list path never appears in the suggested spec. Each key of the spec is the [path address](#path-addresses) of its path, a top-level key too (`$.kind`), so it also works as a path argument.

```sql
SELECT jsono_suggest_shredding(payload) FROM events;
-- {"$.kind": "VARCHAR", "$.meta.seq": "BIGINT", "$.tags": "BIGINT[]"}

-- paste the result straight into the shredding constructor
CREATE TABLE shredded AS
SELECT jsono(payload, shredding := '{"$.kind": "VARCHAR", "$.meta.seq": "BIGINT", "$.tags": "BIGINT[]"}') AS payload
FROM events;
```

Two named arguments adjust the thresholds. Both are fractions in `[0.0, 1.0]`:

- `min_presence` (default `0.5`) — the function keeps a path only when the path is present in at least this fraction of the non-`NULL` rows. Sparse fields do not appear in the result.
- `min_fit` (default `1.0`, fully lossless) — a lane type must hold at least this fraction of the rows that have the path. Rows whose value is an object count in the denominator, so a scalar-or-object key does not qualify at `1.0`. A lower value accepts a majority type, and the off-type values stay in the residual. An explicit JSON `null` fits every lane and never blocks a shred.

```sql
SELECT jsono_suggest_shredding(payload, min_presence := 0.9, min_fit := 0.99) FROM events;
```

Number lanes use the `BIGINT` > `DOUBLE` > `BOOLEAN` > `VARCHAR` preference. The function selects `UBIGINT` only when a value is out of the `int64` range. A path with no applicable lane is not in the result. If no path qualifies, or if the column is all `NULL`, the result is `NULL`. The input must be the **plain** column. To examine a column that is already shredded, use `jsono_shred_stats`.

One output is not paste-able: an object-array whose element keys differ only in letter case. Its `STRUCT(...)` element type is refused by the SQL type parser — see the paste-back note under `jsono_layout_lanes` in [Introspection](#introspection).

### `jsono_shred_stats`

`jsono_shred_stats` aggregates an existing **shredded** column. For each shred, it reports how well the shred set operates. The result is a `LIST<STRUCT(path VARCHAR, type VARCHAR, lane_rate DOUBLE, divert_rate DOUBLE)>`, in the lane order of the type (the same order that `jsono_layout_lanes` reports):

- `lane_rate` — the fraction of non-`NULL` rows whose typed lane holds a shredded value.
- `divert_rate` — the fraction of non-`NULL` rows where the lane is `NULL` because the value did not fit its shred type and stayed in the residual. A high divert rate means that the shred type is too narrow. An explicit JSON `null` (a complete NULL lane) is lossless and does **not** count as a divert.

```sql
SELECT to_json(jsono_shred_stats(payload)) FROM shredded;
-- [{"path":"$.kind","type":"VARCHAR","lane_rate":1.0,"divert_rate":0.0},
--  {"path":"$.time_us","type":"BIGINT","lane_rate":0.98,"divert_rate":0.02}]
```

The function refuses plain (non-shredded) input. Use `jsono_suggest_shredding` to get shred suggestions for a plain column.

### `jsono_entries`

`jsono_entries` flattens the scalar leaves of a JSONO document into a list of key/value structs. The default `key_style` is `'jsonpath'`. Use the named argument `key_style := 'dotted'` for keys with dot separators:

```sql
SELECT unnest(jsono_entries(jsono('{"a":1,"b":{"c":"x"},"d":true}')));
-- {'key': $.a, 'value': 1}
-- {'key': $.b.c, 'value': x}
-- {'key': $.d, 'value': true}

SELECT unnest(jsono_entries(jsono('{"a":1,"b":{"c":"x"}}'), key_style := 'dotted'));
-- {'key': a, 'value': 1}
-- {'key': b.c, 'value': x}
```

A `'jsonpath'` key is a [path address](#path-addresses): it parses back to the same keys, so an ambiguous key is quoted and escaped: `{"a.b":1}` gives `$."a.b"` (one key, not two levels). `'dotted'` keys are display text and are not quoted.

A `'dotted'` key is the steps of the path joined by dots. Each object key and each array index is one step, and an empty object key is an empty step in each position: `{"":{"k":2}}` gives `.k`, `{"a":{"":2}}` gives `a.`, `{"":{"":3}}` gives `.`, and `{"":1}` gives the empty string.

The named argument `array_style` selects where the walk stops at an array. The default `'indexed_elements'` goes into arrays and gives each element an indexed key (`arr[0]`, `arr.0`, …). Use `array_style := 'whole_json'` to stop at the array boundary. Then each array becomes one leaf whose value is the full array as JSON text:

```sql
SELECT unnest(jsono_entries(jsono('{"items":[{"sku":"a"},{"sku":"b"}],"name":"x"}'), array_style := 'whole_json'));
-- {'key': $.items, 'value': [{"sku":"a"},{"sku":"b"}]}
-- {'key': $.name,  'value': x}
```

`array_style` and `key_style` are independent, and their argument order has no effect. In `'whole_json'`, the `value` of an array leaf is a JSON literal (parse it as JSON), and a scalar leaf stays bare text. An empty array appears as a present `[]` value. A document whose top level is an array is refused at run time — the mode is defined for object documents whose array-valued fields appear whole.

A JSON null leaf keeps its key and returns SQL `NULL` as `value`. Empty objects make no entries. With `indexed_elements`, empty arrays also make no entries. Dotted output can collide when a literal dotted key and a nested path make the same string, for example `"a.b"` and `{"a":{"b":...}}`.

The order of the returned entries is unspecified — a shredded value can flatten in a different order than its plain form. If you require a stable order, sort the result.

#### Path addresses

A `'jsonpath'` key is a *path address*. Every path that jsono shows is a path address: `jsono_entries` keys, `jsono_members.path`, the paths of `jsono_layout_lanes`, `jsono_shred_manifest`, and `jsono_shred_stats`, the keys of the `jsono_suggest_shredding` spec, and the paths in error messages. A path address has these steps:

- `$` is the root.
- `.name` is an object key. A numeric name is a key: `$.0` is the key `"0"`.
- `[N]` is an array index: a non-negative decimal number. It can come directly after `$`: `[{"a":1},2]` gives `$[0].a` and `$[1]`.

A key is in double quotes when any of these conditions occurs:

- the key is empty;
- the key starts with `*`;
- the key contains `.`, `[`, `]`, `"`, or `\`.

A `*` in another position does not cause quotes: `{"a*b":7}` gives `$.a*b`. Inside the quotes, a `\` precedes each `"` and each `\`. All other bytes stay as they are in the key, spaces and control characters too: a key with a line feed gives an address with that line feed byte, not `\n`.

```sql
SELECT unnest(jsono_entries(jsono('{"*":9,"a":[5],"a*b":7}')));
-- {'key': $."*", 'value': 9}
-- {'key': $.a[0], 'value': 5}
-- {'key': $.a*b, 'value': 7}

SELECT jsono('{"*":9}') ->> '$."*"' AS jsono, json_extract_string('{"*":9}', '$."*"') AS core;
-- 9  9
```

Every path address is a valid constant path argument of `jsono_extract` and `->`, `jsono_extract_string` and `->>`, `jsono_type`, `jsono_keys`, and `jsono_array_elements`, and a valid `path` of a `jsono_transform` field. It points at the same position on a plain value and on a shredded value. One exception: on a shredded value, `->` and `->>` go to core json (see [Interop and limits](#interop-and-limits)), and core json refuses an address with an empty name at bind time, so `v ->> '$.""'` over a shredded value is a bind error; `jsono_extract` and `jsono_extract_string` read it. Core `json_extract(to_json(value), address)` selects the same position too, with one exception: core does not accept an address with an empty name, such as `$.""`.

An unquoted step that starts with `*` (`$.*`, `$.*a`, `$.a.*`) is a bind error wherever jsono reads a `$`-path: path arguments, the `path` of a `jsono_transform` field, and the `shredding` spec. Core JSONPath reads such a step as a wildcard, so jsono does not read it as a key. The message names the function and shows the quoted spelling, as in `$."*"`. A path without `$` in `jsono_extract` is still a literal top-level key: `'*'` reads the key `*`. The only wildcard is `[*]` in `jsono_transform`.

To put a path address into JSON, encode the whole address as a JSON string (`to_json`, `json.dumps`) and do not unescape it. To get a key name out of a quoted step, first unescape the name (`\"` becomes `"`, `\\` becomes `\`), then encode the name as a JSON string. A control character in a name is a raw byte, and the JSON encoder escapes it.

### `jsono_members`

`jsono_members` returns one record for each member of each object in a JSONO document, with the value of the member as a JSON literal. One call gives the two key forms, the type, and the typed value of each member, so a query does not have to extract each value again from the document:

```sql
jsono_members(value) -> LIST(STRUCT(path VARCHAR, key VARCHAR, depth BIGINT, type VARCHAR, leaves BIGINT, value JSON))
```

```sql
SELECT m.path, m.key, m.depth, m.type, m.leaves, m.value
FROM (SELECT unnest(jsono_members(jsono('{"user":{"id":7,"tags":["a","b"]},"note":null}'))) AS m);
-- $.note       note       1  NULL    0  null
-- $.user       user       1  OBJECT  2  {"id":7,"tags":["a","b"]}
-- $.user.id    user.id    2  BIGINT  1  7
-- $.user.tags  user.tags  2  ARRAY   1  ["a","b"]
```

The walk goes into objects and stops at arrays. An array is one value, and the objects inside an array give no records. A member with a JSON `null` value and a member that is an empty object each have a record.

- `path` is the [path address](#path-addresses) of the member, the same text as a `jsono_entries` key with `key_style := 'jsonpath'`.
- `key` is the dotted key of the member, by the rule of `jsono_entries` with `key_style := 'dotted'`: the object keys from the root joined by dots, not quoted. `{"a.b":1,"a":{"b":2}}` gives two members with the key `a.b`; their `path` and `depth` are different.
- `depth` is the number of steps in the path. A member of the root object has depth 1.
- `type` is the result of `jsono_type(value, path)` for the member. This is not core `json_type`: for a non-negative integer that fits `BIGINT`, `jsono_type` gives `BIGINT` and core `json_type` gives `UBIGINT`.
- `leaves` is the number of leaves below the member. A leaf is a scalar that is not JSON `null`, or an array (an empty array also). A leaf has `leaves` 1, a JSON `null` has 0, and an object has the sum of its members (an empty object has 0).
- `value` is the member as a JSON literal: a quoted and escaped string, a number, `true`, `false`, `null`, a full array, or a full object. The text is byte for byte the text of `to_json(jsono_extract(value, path))`. A number keeps the text that jsono stores. `value` is never SQL `NULL`.

To get only the members that hold data, filter on `leaves > 0`. To get only the leaves, also remove the objects:

```sql
SELECT m.path, m.value
FROM (SELECT unnest(jsono_members(jsono('{"user":{"id":7,"tags":["a","b"]},"note":null}'))) AS m)
WHERE m.leaves > 0 AND m.type <> 'OBJECT';
-- $.user.id    7
-- $.user.tags  ["a","b"]
```

An empty root object gives an empty list. A root that is not an object (an array, a scalar, or a JSON `null`) and a SQL `NULL` give `NULL`, as in `jsono_keys`. The order of the returned records is unspecified. A plain value and a shredded value of the same document give the same set of records.

`value` and core json. `value` has the same bytes as core `json_extract(to_json(value), pointer)`, where `pointer` is the JSON Pointer of the member, with two exceptions. The exceptions also apply to an array or an object that contains such a value:

- A number with a fraction or an exponent that fits a `DOUBLE`. Core json reads it as a `DOUBLE` and prints it again in its own form (`199.00` becomes `199.0`, `1e2` becomes `100.0`, `1e-5` becomes `0.00001`), and jsono keeps the text of the document. The two texts are the same only when the document already has the form that core json prints (`1.5`, `0.00001`). A number too large for a `DOUBLE` (`1E+999`) is not in this class: core json also keeps its text.
- A string with one of the control characters U+000B, U+000E, U+000F, or U+001A to U+001F. jsono writes the hexadecimal digits of the `\uXXXX` escape in lower case (`\u001f`), and core json writes them in upper case (`\u001F`).

### `jsono_array_elements`

`jsono_array_elements` returns the elements of a JSON array as a `LIST` of complete JSONO values. Each element becomes a full JSONO document of its own. So `unnest` of the list gives one native JSONO value per row, with no `to_json` + reparse round trip:

```sql
SELECT unnest(jsono_array_elements(jsono('[{"name":"a"},{"name":"b"}]'))) ->> 'name';
-- a
-- b
```

The optional `path` gives a nested array. It has the same grammar as `jsono_extract`: a constant JSONPath (`'$.items'`), a bare top-level key (`'items'`), or a non-negative array index:

```sql
SELECT to_json(jsono_array_elements(jsono('{"items":[7,8,9]}'), '$.items')[2]);
-- 8
```

An empty array gives an empty `LIST` (`[]`). A non-array value (an object, a scalar, or a JSON `null`), a missing path, and a SQL `NULL` input each give SQL `NULL`. A JSON `null` *element* becomes a JSONO null document, in its position. The function reconstructs a shredded value through the validated read path before it splits out the elements.

### `jsono_group_merge`

`jsono_group_merge` aggregates a stream of observations: JSON objects that each tell some fields of one document, where a `null` member means "no information". It merges them like [RFC 7396](https://datatracker.ietf.org/doc/html/rfc7396) patches, except for `null`: in the ordered stream, later observations overwrite earlier keys, and an array replaces the earlier array as a whole. The function removes `null` object members before the merge, so existing keys do not change. A member object with nothing left once its `null` members are removed, at any depth, also changes nothing: `{"a":7}`, then `{"a":{}}`, `{"a":{"x":null}}` or `{"a":{"x":{"y":null}}}`, gives `{"a":7}`. Give an `ORDER BY` clause to make the fold deterministic. To fold patches where `null` deletes a key — for example the output of `jsono_diff` — use [`jsono_group_patch`](#jsono_group_patch).

```sql
WITH patches(patch, ts) AS (
    VALUES
        (jsono('{"a":1,"b":{"x":1}}'), 1),
        (jsono('{"a":null,"b":{"y":2}}'), 2),
        (jsono('{"c":3}'), 3)
)
SELECT to_json(jsono_group_merge(patch ORDER BY ts))
FROM patches;
```
*Result:*
```json
{"a":1,"b":{"x":1,"y":2},"c":3}
```

Use `GROUP BY` for state accumulation per group, or a window frame (`OVER (ORDER BY … ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)`) to get the running state after each patch.

### `jsono_group_merge_max` / `jsono_group_merge_min`

`jsono_group_merge_max` and `jsono_group_merge_min` are order-independent versions of `jsono_group_merge`. They take the order key as a usual second argument, not as an `ORDER BY` clause. The result is the same fold of observations, with the rows applied by **increasing** `order_key` (`jsono_group_merge_max` — the largest key is applied last and wins), or by **decreasing** `order_key` (`jsono_group_merge_min` — the smallest key wins). `null` object members never overwrite, exactly as in `jsono_group_merge`. When the keys in a group are unique, the functions are direct replacements for the ordered form:

```text
jsono_group_merge_max(value, order_key)  ≡  jsono_group_merge(value ORDER BY order_key ASC NULLS FIRST)
jsono_group_merge_min(value, order_key)  ≡  jsono_group_merge(value ORDER BY order_key DESC NULLS FIRST)
```

```sql
WITH hits(params, event_ts) AS (
    VALUES
        (jsono('{"utm":{"source":"google"},"page":"/a"}'), 1),
        (jsono('{"utm":{"medium":"cpc"}}'), 2),
        (jsono('{"page":"/b"}'), 3)
)
SELECT to_json(jsono_group_merge_max(params, event_ts)) AS latest_wins,
       to_json(jsono_group_merge_min(params, event_ts)) AS earliest_wins
FROM hits;
```
*Result:*
```text
latest_wins                                          earliest_wins
{"page":"/b","utm":{"medium":"cpc","source":"google"}}   {"page":"/a","utm":{"medium":"cpc","source":"google"}}
```

`order_key` can have each comparable type. For a composite tie-break, use a `ROW(...)` or a struct — the comparison is lexicographic:

```sql
SELECT to_json(jsono_group_merge_max(params, ROW(event_ts, hit_id)))
FROM hits;
```

**Why a separate function?** The ordered form buffers and sorts each input row before the fold — `O(rows)` memory, which a large group can exhaust. The keyed versions are commutative and associative, so DuckDB streams the rows with no buffer and the state holds one value per distinct path of the group — the one that wins, an array as a whole — however many rows wrote the path; a path a shredded input keeps in a lane holds up to two, the lane's and the rest of the document's. Use them when the ordered form runs out of memory. In a running window (`ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`), they give the fold of each prefix even when the key order is not the window order.

A shredded input keeps its shredding in the output, the same as with `jsono_group_merge`.

A path can change kind between rows. A scalar or an array erases everything that rows with a smaller key wrote at its path and under it. An object that comes after it starts fresh and holds only the members of later rows. A scalar on an ancestor erases the whole subtree in the same way:

```sql
WITH webhooks(doc, seq) AS (
    VALUES
        (jsono('{"extra":{"url":"/old"},"status":"new"}'), 1),
        (jsono('{"extra":[]}'), 2),
        (jsono('{"extra":{"url_0":"/a"}}'), 3)
)
SELECT to_json(jsono_group_merge_max(doc, seq)) AS latest_wins,
       to_json(jsono_group_merge_min(doc, seq)) AS earliest_wins
FROM webhooks;
```
*Result:*
```text
latest_wins                                    earliest_wins
{"extra":{"url_0":"/a"},"status":"new"}        {"extra":{"url":"/old"},"status":"new"}
```

At the document root, a JSON `null`, a scalar, or an array replaces the whole document, and an object (even `{}`) after it starts a fresh document. Below the root, a member object that is empty after its `null` members are removed changes nothing.

Rows with an equal `order_key` make one shared patch, which is applied at that key's place in the order. Their objects merge. A scalar or an array wins over an object at the same path and over everything under it. Between two different scalars or arrays at one path, a fixed order of the values selects the winner. So the result does not depend on the order of the rows, but it does not follow one specific row. To make one row win, give a unique key, for example `ROW(event_ts, hit_id)`.

A row with a SQL `NULL` `order_key` is the oldest in both functions: these rows make the first shared patch, and each row with a key overwrites them. A `ROW(...)` key with a `NULL` field is not a `NULL` key. It compares as DuckDB orders it, with the `NULL` field after the values.

`order_key` compares the way `ORDER BY` sorts it. A string key compares under its collation: an explicit `COLLATE`, a collated field of a `ROW(...)` key, or `default_collation`. A `TIMETZ` key compares by its instant in UTC, and of two keys at one instant the one with the larger offset comes first. An `INTERVAL` key compares after normalization, so `INTERVAL '1 month'` and `INTERVAL '30 days'` are equal. Keys that are equal under the collation are equal keys:

```sql
WITH p(doc, k) AS (VALUES (jsono('{"a":1}'), 'a'), (jsono('{"a":2}'), 'B'), (jsono('{"b":3}'), 'b'))
SELECT to_json(jsono_group_merge_max(doc, k)) AS bytewise,
       to_json(jsono_group_merge_max(doc, k COLLATE NOCASE)) AS nocase
FROM p;
```
*Result:*
```text
bytewise         nocase
{"a":1,"b":3}    {"a":2,"b":3}
```

With no `default_collation` set, the key `k` compares bytewise, and `'B'` comes before `'a'`. Under `NOCASE`, `'B'` and `'b'` are one shared patch after `'a'`.

### `jsono_group_patch`

`jsono_group_patch` aggregates a stream of [RFC 7396](https://datatracker.ietf.org/doc/html/rfc7396) merge patches: changes of one document, where a `null` member deletes its key. The result is the sequential `jsono_merge_patch` fold from the empty document: when the group has documents that are not SQL `NULL`, `v1, …, vn` in `k` order, `jsono_group_patch(v ORDER BY k)` equals `jsono_merge_patch(jsono('{}'), v1, …, vn)`; a group with none gives SQL `NULL`. Objects merge by key, a scalar or an array replaces the value as a whole, and a member object over a scalar or a missing key makes an object, even `{}`. A `null` in the first row deletes too: there is no target document to keep it. Give an `ORDER BY` clause to make the fold deterministic.

```sql
WITH patches(patch, ts) AS (
    VALUES
        (jsono('{"a":1,"b":{"x":1}}'), 1),
        (jsono('{"a":null,"b":{"y":2}}'), 2),
        (jsono('{"c":3}'), 3)
)
SELECT to_json(jsono_group_patch(patch ORDER BY ts))
FROM patches;
```
*Result:*
```json
{"b":{"x":1,"y":2},"c":3}
```

`jsono_group_merge` gives `{"a":1,"b":{"x":1,"y":2},"c":3}` for the same rows: it reads the `null` as "no information". At the document root, a JSON `null`, a scalar, or an array replaces the whole document, and an object after it starts a fresh document. A row with a SQL `NULL` document is skipped, and a group with no other rows gives SQL `NULL`. A shredded input keeps its shredding in the output, the same as with `jsono_group_merge`.

### `jsono_group_patch_max`

`jsono_group_patch_max` is the order-independent version of `jsono_group_patch`, as `jsono_group_merge_max` is for `jsono_group_merge`: the order key is a usual second argument, the rows are applied by **increasing** `order_key`, DuckDB streams them with no buffer, and the state holds one value per distinct path the group wrote — an array as a whole, an erased path as its `null`; a path a shredded input keeps in a lane holds up to two, as with `jsono_group_merge_max`. When the keys in a group are unique:

```text
jsono_group_patch_max(value, order_key)  ≡  jsono_group_patch(value ORDER BY order_key ASC NULLS FIRST)
```

The function is made for a running window over a stream of changes. Fold the `jsono_diff` patches of consecutive snapshots, and each row gets its snapshot back:

```sql
WITH snapshots(id, doc, ts) AS (
    VALUES
        (1, jsono('{"status":"new","owner":{"name":"Ann"},"tags":["a"]}'), 1),
        (1, jsono('{"status":"paid","owner":{"name":"Ann","team":"B"},"tags":["a","b"]}'), 2),
        (1, jsono('{"status":"paid","owner":{"team":"C"}}'), 3)
),
patches AS (
    SELECT id, ts, jsono_diff(lag(doc) OVER (PARTITION BY id ORDER BY ts), doc) AS patch FROM snapshots
)
SELECT ts, to_json(jsono_group_patch_max(patch, ts) OVER (PARTITION BY id ORDER BY ts))
FROM patches
ORDER BY ts;
```
*Result:*
```text
ts  to_json(...)
1   {"owner":{"name":"Ann"},"status":"new","tags":["a"]}
2   {"owner":{"name":"Ann","team":"B"},"status":"paid","tags":["a","b"]}
3   {"owner":{"team":"C"},"status":"paid"}
```

This round trip holds for snapshots with no explicit `null` at an object key, the same condition as for [`jsono_diff`](#jsono_diff) with `jsono_merge_patch`. In a running window (`ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`), the function gives the fold of each prefix even when the key order is not the window order.

The rules for equal keys, for a SQL `NULL` key and for the collation of a string key are the ones of [`jsono_group_merge_max`](#jsono_group_merge_max--jsono_group_merge_min), where a `null` member is a scalar value of its path: rows with an equal key make one shared patch, so a `null` and an object on one path with an equal key delete the path, and members on different paths merge. Rows with a SQL `NULL` key are the oldest shared patch. A deleted key stays deleted in the state, so the result does not depend on how DuckDB splits a group between threads.

### `jsono_merge_patch`

`jsono_merge_patch` applies one or more [RFC 7396](https://datatracker.ietf.org/doc/html/rfc7396) merge patches from left to right. The function is variadic and requires at least one argument. Each `null` object member in a patch deletes that key from the result.

```sql
SELECT to_json(jsono_merge_patch(
    jsono('{"a":1,"b":2}'),
    jsono('{"b":null,"c":3}')
));
```
*Result:*
```json
{"a":1,"c":3}
```

Give more patches to fold them in sequence:

```sql
SELECT to_json(jsono_merge_patch(
    jsono('{"a":1}'),
    jsono('{"a":2,"b":2}'),
    jsono('{"c":3}')
));
```
*Result:*
```json
{"a":2,"b":2,"c":3}
```

`jsono_merge_patch` is a scalar function over a fixed set of patch arguments. To fold the patches of a group of rows the same way, use the aggregate [`jsono_group_patch`](#jsono_group_patch).

### `jsono_drop_values`

`jsono_drop_values` removes from a document every object member whose value is in a list, at any depth. Use it when some values mean "no value" — for example an empty string, a JSON `null`, or an empty object:

```sql
jsono_drop_values(value, values) -> the type of value
```

```sql
SELECT to_json(jsono_drop_values(
    jsono('{"a":"","b":{"c":""},"d":{},"i":[{"n":"","q":1},{"n":""},null,""],"k":1,"t":["","x"]}'),
    '[null, {}, ""]'
));
```
*Result:*
```json
{"i":[{"q":1},{},null,""],"k":1,"t":["","x"]}
```

`values` is a constant string with a JSON array of the values to remove. The array can hold any JSON values, also non-empty objects and arrays. There is no default list. An empty list `'[]'` returns the document unchanged. A `values` that is not constant, is SQL `NULL`, is not JSON, or is not a JSON array is a bind error.

- **Equality.** A member is removed when its value is equal to a value of the list. Values are equal as in [`jsono_diff`](#jsono_diff): by type and text. `1`, `1.0`, and `1e0` are different values. A number from a `DOUBLE` (`jsono(struct)`, a `VARIANT`) is equal to the number with the same `to_json` text: `2.5::DOUBLE` removes the member for `2.5` in the list, not for `2.50`, and `1.0::DOUBLE` is not `1`. Two strings are equal when their contents are equal, whatever escapes the JSON text used. Two objects are equal when they have the same members; two arrays are equal when they have equal elements in the same order.
- **Bottom up.** The function compares a member's value with the list after it has processed the content of that value. With `{}` in the list, an object that loses all its members is removed too: `{"b":{"c":""}}` with `'[{}, ""]'` gives `{}`. A second call with the same list does not change the result, and the result has no object member whose value is in the list.
- **Arrays.** The function goes into arrays and processes the objects among their elements, also in nested arrays. It never removes an element: `null`, `""`, and an object that became `{}` stay, and the number and positions of the elements do not change. So a value of the list can stay as an array element. A member whose array, after this processing, is equal to a value of the list is removed (for example `[{}]` in the list).
- **Root.** The root is never removed. A root object stays, even when it becomes `{}`. A root array is processed like any array. A root scalar and a root JSON `null` are returned unchanged. SQL `NULL` gives SQL `NULL`.
- **Shredded input.** A shredded value gives a value of the same type as the input, with the same document as the plain value of the same content. The one exception is an input whose shred-set marker or spill columns are narrower than `BIGINT`, which only a hand-written cast gives: it gets the shredded type that `jsono(…, shredding := …)` builds for the same lanes. A lane value that is in the list becomes absent, not JSON `null`. The function edits the lanes in place where it can. Every changed row takes a slower way through the whole document when the list holds a non-empty object or array, when the list holds `[]` and the input has an array lane, or when the input's fields differ, beyond their order, from the ones `jsono(…, shredding := …)` builds for its lanes (a `UNION` across the 63-lane spill boundary gives one spill column too few, and a generic value round trip can widen the marker to `HUGEINT`). Otherwise only some rows take it, for example a row where an array of objects lane holds a value of the list.

| `values` | Document | Result |
|---|---|---|
| `'[""]'` | `{"a":{"b":""},"c":[{"d":""}]}` | `{"a":{},"c":[{}]}` |
| `'[null]'` | `{"a":{"b":null},"l":[null,{"x":null}]}` | `{"a":{},"l":[null,{}]}` |
| `'[0, "0000-00-00"]'` | `{"n":0,"m":0.0,"d":"0000-00-00"}` | `{"m":0.0}` |
| `'["", {}]'` | `[{"a":""},""]` | `[{},""]` |

Two lists give the results of other functions:

- With `'[null]'`, the result is the same JSON value as core `json_strip_nulls` of the same document. The order of the keys can be different: jsono stores the keys sorted, and core json keeps them in the order of the input. A number with a fraction or an exponent can also be different, because core json prints it again in its own form.
- With `'[null, {}]'`, the paths of [`jsono_members`](#jsono_members) of the result are the paths of the members of the document with `leaves > 0`.

### `jsono_diff`

`jsono_diff` returns the structural difference of `prev → cur`: a minimal document that contains only the keys and paths that changed. Each changed value appears with its **`cur`-side type** (the diff tells how to get to `cur`). A removed key, or a value that changed to `null`, appears as `key: null`. A changed scalar keeps its native JSON type.

```sql
SELECT to_json(jsono_diff(
    jsono('{"status":"new","total":10,"note":"x"}'),
    jsono('{"status":"paid","total":10}')
));
```
*Result:*
```json
{"note":null,"status":"paid"}
```

The optional named parameter `arrays` selects the format of an array-valued change. The handling of objects and scalars is identical in all three modes:

| `arrays` | an array change appears as | |
|----------|----------------------------|---|
| `'atomic'` *(default)* | the whole new `cur` array | order-sensitive; the exact inverse of `jsono_merge_patch` |
| `'counts'` | `{"added": N, "removed": M}` | multiset cardinalities; element order has no effect |
| `'elements'` | `{"added": [...], "removed": [...]}` | multiset elements; element order has no effect |

```sql
SELECT to_json(jsono_diff(
    jsono('{"items":[{"sku":"a"},{"sku":"b"}]}'),
    jsono('{"items":[{"sku":"a"},{"sku":"c"}]}'),
    arrays := 'counts'
));
```
*Result:*
```json
{"items":{"added":1,"removed":1}}
```

The default `'atomic'` mode makes a round trip with `jsono_merge_patch`: `jsono_merge_patch(prev, jsono_diff(prev, cur)) = cur`. This holds for `cur` with no explicit `null` at an object key, because `null` is the merge-patch delete signal. The `'counts'` and `'elements'` modes are change *reports*, not patches that you can apply (a pure array reorder is a no-op there). The function uses the empty document for a `NULL` argument: `jsono_diff(NULL, cur)` is "all new", `jsono_diff(prev, NULL)` is "all removed" — useful with a `lag()` window over a stream of snapshots.

The representation of a number is part of its identity. So `1`, `1.0`, and `1e0` compare as not equal. A number from a `DOUBLE` (`jsono(struct)`, a `VARIANT`) has the text that `to_json` writes for it and equals the number with that text: `2.5::DOUBLE` equals `2.5` but not `2.50`, and `1.0::DOUBLE` is not `1`. If a serializer changes the form of a number, the snapshot reports a change — normalize upstream if this is important.

### `jsono_group_array` / `jsono_group_object`

These aggregates collect the values of a group into one JSONO array or one JSONO object. They are the JSONO equivalents of core JSON's `json_group_array` and `json_group_object`.

```sql
-- Collect values into an array, in the ORDER BY fold order:
SELECT to_json(jsono_group_array(j ORDER BY ts))
FROM (VALUES (jsono('1'), 1), (jsono('"x"'), 2), (jsono('[3]'), 3)) t(j, ts);
-- [1,"x",[3]]

-- Collect key -> value pairs into an object:
SELECT to_json(jsono_group_object(k, j))
FROM (VALUES ('b', jsono('2')), ('a', jsono('1'))) t(k, j);
-- {"a":1,"b":2}
```

`jsono_group_array` keeps a `NULL` input row as a JSON `null` element (the same as `json_group_array`). It returns SQL `NULL` for an empty group. `jsono_group_object` casts the key to `VARCHAR` and stops with a loud error for a `NULL` key. JSONO stores unique sorted keys. So `jsono_group_object` writes the keys in **sorted** order, and for duplicate keys it keeps the **last** value in fold order. This is different from `json_group_object`, which keeps each duplicate in input order. A shredded input is accepted (the function reconstructs the full document), and the result is always plain JSONO.

### Introspection

The introspection functions answer three different questions, and which question a function answers is the first thing to know about it: the JSON *document*, the bytes of this *row*, or the *type* that the column declares. Only the functions in the row group read data.

```sql
-- the document
jsono_type(value[, path])         -> VARCHAR    -- OBJECT/ARRAY/VARCHAR/BIGINT/UBIGINT/DOUBLE/BOOLEAN/NULL
jsono_keys(value[, path])         -> VARCHAR[]  -- object keys
jsono_array_length(value[, path]) -> BIGINT     -- array element count, NULL for a non-array

-- this row (reads the value, per row)
jsono_validate(value)             -> BOOLEAN    -- strict current-format validation
jsono_storage_size(value)         -> STRUCT     -- physical byte sizes (body blobs + shreds + total)
jsono_shred_manifest(value)       -> STRUCT[]   -- the shredded paths of THIS ROW, with their types

-- the type (answered at bind, reads no bytes)
jsono_layout_diagnose(value)      -> STRUCT     -- what this build sees the TYPE as, and why not JSONO when it is not
jsono_layout_lanes(value)         -> STRUCT[]   -- the shred lanes the TYPE declares, as logical paths
jsono_storage_type()              -> VARCHAR    -- DDL of the physical STRUCT backing plain JSONO
jsono_storage_type(<spec>)        -> VARCHAR    -- same, shredded: residual plus the spec's shred lanes
```

A lane that the *type* declares and a lane that a *row* used are different facts. On a healthy column, `jsono_shred_manifest` is a subset of `jsono_layout_lanes`, and an anti-join of the two on `(path, type)` answers which declared lanes a row did not use. Both functions give each path as a [path address](#path-addresses). `jsono_shred_manifest` lists the paths in the byte order of the address.

`jsono_type` and `jsono_keys` examine the shape of unknown JSON before you extract it with `jsono_transform`. The optional `path` is a constant JSONPath that points at a nested position. It has the same grammar as in `jsono_transform`, without wildcards. A missing path gives `NULL`.

```sql
SELECT jsono_keys(jsono('{"user":{"name":"a","age":1}}'), '$.user');
-- [age, name]
SELECT jsono_type(jsono('{"items":[1,2,3]}'), '$.items[0]');
-- BIGINT
```

`jsono_array_length` returns the number of elements in the array at the root or at `path`. A non-array value (an object, a scalar, or a JSON `null`), a missing path, and a SQL `NULL` each give `NULL`. Core DuckDB `json_array_length` is different: it returns `0` for a non-array. jsono uses the `NULL`-on-mismatch convention of `jsono_type` and `jsono_keys`.

```sql
SELECT jsono_array_length(jsono('[10,20,30]'));
-- 3
SELECT jsono_array_length(jsono('{"items":[1,2,3,4]}'), '$.items');
-- 4
SELECT jsono_array_length(jsono('{"a":1}'));
-- NULL
```

`jsono_validate` examines the current binary format contract: the header flags, sorted unique keys, the slots, the heaps, the navigation metadata, UTF-8 strings, and raw number text. It returns `false` for damaged physical blobs and `NULL` for SQL `NULL`. On a shredded value, it validates the residual encoding. It also compares the length of each non-`NULL` array lane with the element count in the residual skeleton, and a mismatch returns `false`. Each reader enforces this lockstep framing, so jsono must assert it. The *values* in a typed shred lane are DuckDB-native and are not jsono's to check: a lane that DuckDB converted to another type leaves the value valid, also where the conversion lost the written value. A lane that the row's manifest names and the value no longer carries returns `false`.

`jsono_storage_size` reports the `slots`, `key_heap`, `string_heap`, `skips`, `lengths`, `nums`, `shreds`, and `total` byte counts. `shreds` is the shred payload of the row (0 for a plain value). `total` is the sum of the body blobs and the shreds. The function is a physical diagnostic and does not validate the value.

`jsono_storage_type` returns the DDL of the physical `STRUCT` that a JSONO value is — the form in each storage layer (DuckDB-native, DuckLake, plain Parquet). Use it to declare storage columns without hardcoded field names. A column of that exact shape binds to the jsono operations and to `to_json` structurally, with no cast.

```sql
SELECT jsono_storage_type();
-- STRUCT(jsono STRUCT("body$2" STRUCT(slots BLOB, key_heap BLOB, string_heap BLOB, skips BLOB, lengths BLOB, nums BLOB)))
```

With a shredding spec argument — the same JSON object string that the constructor's `shredding :=` takes — the function returns the *shredded* storage type with those lanes. This type is byte-identical to the type of a value that the same spec constructs. This is also the way to get the encoded physical field name of a lane, which the [Troubleshooting](#a-jsono-column-answers-null-or-refuses-reads) recovery needs.

```sql
SELECT jsono_storage_type('{"event_name": "VARCHAR", "$.commit.seq": "BIGINT"}');
-- STRUCT(jsono STRUCT("body$2" STRUCT(slots BLOB, key_heap BLOB, string_heap BLOB, skips BLOB, lengths BLOB, nums BLOB), "shreds$2" STRUCT("$jsono$set" BIGINT, "$jsono$spill$0" BIGINT, cdnmqrb9eg000sr5e4000 BIGINT, clr6arjkbtn62rb50000 VARCHAR)))
```

`jsono_shred_manifest` returns a `LIST<STRUCT(path VARCHAR, type VARCHAR)>`. It lists the shredded paths of the value — the paths whose values are in shred columns, not in the residual — each with the written shred type, in canonical (sorted) order. A plain value returns an empty list (nothing is shredded). A SQL `NULL` returns `NULL`. The function reads the row's own manifest record and, unlike the other readers, does not stop on a narrowed row. Use it together with `jsono_validate` to examine shredding, layout, or migration questions — which paths are shredded, or did a cast remove one. A shred value that did not fit its declared type stays in the residual, and the manifest correctly does not show it. So a short manifest does not mean "shredding did not occur".

The answers describe the *row*, not the type, and the two can put items in different orders. The manifest stores the element subfields of an object-array lane sorted by key, and `jsono_shred_manifest` reports them in that order. `jsono_layout_lanes` reports the element struct in the field order of the type. For paste-back into a `shredding :=` spec, use the latter: the field order of the element struct is part of the type.

```sql
SELECT jsono_shred_manifest(jsono('{"a":"x","b":1}', shredding := '{"a": "VARCHAR", "b": "BIGINT"}'));
-- [{'path': $.a, 'type': VARCHAR}, {'path': $.b, 'type': BIGINT}]
```

`jsono_layout_diagnose` tells what this build sees the argument's **type** as, and, if that type is not a JSONO value, which rule failed. The question is about the type, and the answer comes at bind time. The function never reads the bytes of the value, and a `NULL` value gets the same diagnosis as other values. The answer is a `STRUCT`:

| field | |
|---|---|
| `kind VARCHAR` | `plain`, `shredded`, `foreign` (a layout revision that this build does not read), or `not jsono` |
| `reason VARCHAR` | the refusal text from the grammar; `NULL` for the two readable kinds — so `reason IS NULL` *is* "this build can read it" |
| `body_revision UBIGINT` | the layout revision that the value was written under, after the anchor parsed one |
| `shreds_revision UBIGINT` | the same for the shred set; `NULL` for a plain value, which has no shred set |
| `spill_columns UBIGINT` | the number of spill bitmap columns in the type; `NULL` unless the grammar read the full shred set |

Each item that the grammar did not reach is `NULL`, not `0`. For the lane count, use `len(jsono_layout_lanes(value))`. `reason` is the same string that the refused reads throw.

The function exists for one specific failure mode. A type of the current revision that fails the layout grammar is classified as "not JSONO" *silently* — a refusal in recognition would break legal write paths that narrow types. Reads of such a column fall through to core json (`->>` reads `NULL`, `to_json` serializes the raw physical struct), and this is the function that says why. One miss is loud instead: a lane name that the codec did not make refuses JSON reads — see [Troubleshooting](#a-jsono-column-answers-null-or-refuses-reads).

```sql
SELECT jsono_layout_diagnose(jsono('{"a":1,"b":2}', shredding := '{"a": "BIGINT"}'));
-- {'kind': shredded, 'reason': NULL, 'body_revision': 2, 'shreds_revision': 2, 'spill_columns': 1}
SELECT jsono_layout_diagnose({'a': 1}).reason;
-- the value's single field is named 'a', not the layout anchor 'jsono'

-- a column that should be JSONO and is not, without parsing any prose
SELECT jsono_layout_diagnose(payload).kind <> 'shredded' AS lost_its_shreds FROM events LIMIT 1;
```

The function *diagnoses* a value of a foreign layout revision. It does not refuse it, although each other consumer of that value throws. A diagnostic that fails on the value that you diagnose is not a diagnostic.

`jsono_layout_lanes` lists the shred lanes of the argument's **type** as a `LIST<STRUCT(path VARCHAR, type VARCHAR)>`, in the type's own field order. Like `jsono_layout_diagnose`, the answer comes at bind time, and the function reads no bytes. The empty list means one thing only: a plain JSONO value, which really has no lanes. A foreign revision or a non-JSONO argument is a bind error, because an answer of `[]` there would look the same as the plain answer. `jsono_layout_diagnose` is the question that always answers.

You cannot read the lane set from the type text: a lane's field name is the base32hex encoding of its path (see [lane names](docs/jsono_format.md#lane-names)), which keeps case-colliding keys such as `gclid` / `GCLID` apart. This function is the way to read a shredded schema, and its answers are spec DSL: paste one back into `jsono(value, shredding := '{…}')` or `jsono_storage_type('{…}')` and you get the same lane.

One exception has no paste-back: an object-array lane whose element subfields differ only in letter case. The spec carries the element struct as SQL type text, and DuckDB's type parser folds the two spellings into a `Duplicate type parameter` refusal. Such a lane itself is correct — there is just no spec spelling for it.

```sql
SELECT jsono_layout_lanes(jsono('{"URL":{"path":"/x"},"n":1}', shredding := '{"$.URL.path": "VARCHAR", "n": "BIGINT"}'));
-- [{'path': $.URL.path, 'type': VARCHAR}, {'path': $.n, 'type': BIGINT}]
SELECT jsono_layout_lanes(jsono('{"a":1}'));
-- []
```

The primary users of these helpers are the JSONO workflows and the tests. Their exact surface is less stable than `jsono_transform`, `jsono`, and `to_json`.

## Troubleshooting

### Is my read pushed down?

The plan shows if a read touches a shred lane (fast, and prunable per row group) or rebuilds the document. Run `EXPLAIN <your query>` (or `EXPLAIN ANALYZE` for timings) and read the `physical_plan`. If the only jsono operation over a shredded column is a read of its `.shreds$2.<lane>` column, the read is pushed down. The other tokens below show what else the read costs.

- **Pushed** — the plan reads a typed shred column, prunable on its min/max statistics:
  - a bare `.shreds$2.<lane>` — a total shred, with no `COALESCE`. A projection shows it as a scan projection column (`ep.jsono.shreds$2.<lane>`). A filter or an aggregate shows it as `struct_extract_at(...shreds$2.<lane>...)`. `<lane>` is the encoded path. Compare it with the output of `jsono_layout_lanes`. Do not read it as text.
  - `COALESCE(struct_extract_at(...shreds...), jsono_extract_string(...))` — a partial shred. The plan reads the lane (prunable) and keeps a per-row residual fallback for diverted rows. The `divert_rate` from `jsono_shred_stats` shows how frequently that fallback operates.
- **Lane value** — the plan reads one lane, the `$jsono$set` marker and the six body blobs, with no pruning and no other lane:
  - `__jsono_internal_lane_extract` — a JSON read (`->`, `json_extract`, `jsono_extract`, an element of a `json_extract` path list, a chain of `->`) of a path that has a scalar lane.
  - `__jsono_internal_lane_type` — `jsono_type(value, path)` of such a path.
  - `__jsono_internal_lane_extract_string` / `__jsono_internal_lane_cast` — `->>` of such a path, and the `CAST` of it to the lane's type, where the statistics do not prove which type each row wrote the lane as: a plain multi-file scan, a scan whose files convert the lane in a way that changes the answer, a value computed in the query.
- **Residual** — the plan parses the six body blobs for each row, with no pruning:
  - `jsono_extract_string` / `jsono_extract` — one extraction on a path that has no shred.
  - `__jsono_internal_project` — two or more residual extractions on the same column, fused into one document walk.
- **Reconstruct** — the plan rebuilds the full document (a 3–10× cost per row):
  - `__jsono_reconstruct` — explicit (a `jsono_transform` field that goes down into an array shred).
  - `jsono_overlay` / `__jsono_shred_patch` — a whole-value read as JSON (`to_json`, `::JSON`). Over a column that the statistics do not prove free of converted lanes, the plan first applies `__jsono_internal_restore_written_lanes`, which re-encodes only the rows whose lanes DuckDB converted.
  - an anonymous `CAST(… AS STRUCT("jsono" …))` — an extraction of an array shred, of a path in it, or of an object that has a lane in it, `jsono_array_elements`, the collect aggregates, and `jsono_diff` when its lane-aware fast path declines (array shreds, or the two sides typed differently).

If a read that must be fast shows a residual or a reconstruct token, shred the exact path. If it shows a lane value token and a filter on it must prune, read the path with `->>`. The plan says if a read *can* push down; [`jsono_shred_stats`](#jsono_shred_stats) says how well an existing lane serves the read. Then apply the rules in [Get row-group pruning](#get-row-group-pruning): filter the typed shred in its own type, `ORDER BY` the hot leaf at write time, and use `union_by_name := true` across many Parquet files. Then the lane stays a bare `struct_extract_at` that can prune, not a `COALESCE`.

### A JSONO column answers `NULL` or refuses reads

When a JSONO column starts to answer `NULL` for paths that you know are there, or a read stops with a layout error, find the cause with [`jsono_layout_diagnose`](#introspection):

1. Run `SELECT jsono_layout_diagnose(col) FROM t LIMIT 1`. The answer comes at bind time and reads no bytes.
2. If `reason IS NULL`, this build reads the type, and the layout is not the problem. Examine the rows instead: `jsono_validate` and `jsono_shred_manifest` describe each row.
3. If `kind` is `'not jsono'` and the reason gives a lane name, DDL changed a shred field to a name that the codec did not make — see the recovery below.
4. If `kind` is `'foreign'`, the value was written under a layout revision that this build does not read — see [jsono_format.md §Layout revisions](docs/jsono_format.md#layout-revisions).
5. If the extension optimizer is disabled, reads fall through to core json: `->>` reads `NULL`, and `to_json` serializes the raw physical struct — see [Interop and limits](#interop-and-limits).

**Recovery from a renamed lane.** The data is intact: JSON reads refuse loudly with the grammar's reason, and passthrough (`SELECT *`, `COPY`, the raw `::VARCHAR` render) stays open. Use `ALTER TABLE … RENAME COLUMN` back to the encoded lane name — `jsono_storage_type(<spec>)` prints it. The rename restores each read in place. `ALTER TABLE … DROP COLUMN` recovers only a lane that held no shredded values: the shred manifest refuses the rows whose values were shredded into a dropped lane, and a drop of the only lane makes the struct silently stop being JSONO.

An error on one specific row, not on the type, usually comes from the shred manifest: a raw struct cast removed a shred column, and the read of the narrowed row refuses to return partial data, or DuckDB converted a lane in a way that lost the value the row wrote. A read of one path refuses only when the change reaches its answer, so the other paths of the row still read — see [Shredded storage](#shredded-storage).

## Configuration

`JSONO_SHAPE_CACHE_SIZE` controls the size of the JSONO writer shape cache:

```bash
JSONO_SHAPE_CACHE_SIZE=16384 duckdb
```

Use power-of-two values for performance comparisons. The default is adjusted for the local benchmark workloads, but real data can be different.

## Interop and limits

**Shredded values and core json.** The jsono-named functions (`jsono_extract`, `jsono_extract_string`, `jsono_type`, `jsono_keys`, `jsono_validate`, `jsono_storage_size`), `jsono_group_merge`, the `::VARCHAR` cast, and the shredded→plain JSONO reconstruction are bind-correct: they accept a shredded value directly and operate correctly with the extension optimizer off. The operators and casts that go to the bundled core `json` extension — `->>`, `->`, `json_extract`, `::JSON`, and `to_json` — are correct over a shredded value only with the extension optimizer on (the default). The optimizer changes them to read the shreds and the residual. With the optimizer fully off (`PRAGMA disable_optimizer`), those core-routed operations bind into core json and serialize the physical fields. This is a structural DuckDB limit: core json owns the `STRUCT → JSON` cast, and the extension cannot intercept it.

**JSONO values inside what core json serializes.** Core json serializes some values itself: `to_json` and `json_quote` of a `LIST`, `ARRAY`, `STRUCT`, `MAP`, or `UNION`, `array_to_json`, `row_to_json`, the values of `json_array` and `json_object`, a container cast to `JSON`, and the rows of `COPY … (FORMAT JSON)` and `COPY … (FORMAT GEOJSON)`. A JSONO value in them, plain or shredded and at any depth, is written as its document, the way `to_json` writes `value::JSON` at that place. A `MAP` key is written as the text of the document. A container cast to `JSON` is written the way `to_json` writes the container, so a SQL `NULL` in a `LIST` becomes `null`, where core json's own `JSON[] → JSON` cast writes `[NULL]`.

```sql
SELECT to_json({'id': 1, 'payload': jsono('{"a":1}')});
-- {"id":1,"payload":{"a":1}}
```

The extension optimizer makes this rewrite, so it has the limits of the paragraphs above and below, for a plain value too. With `PRAGMA disable_optimizer`, core json writes the physical fields (`{"jsono":{"body$2":…}}`). It does the same for a fully constant value in an argument of another function, for example `upper(to_json({'k': jsono('{"a":1}')}))`.

**JSONO values cast to VARIANT.** A JSONO value, plain or shredded and at any depth of a `LIST`, `ARRAY`, `STRUCT`, `MAP`, `UNION`, or `TUPLE`, cast to `VARIANT` becomes the VARIANT of its document: the VARIANT that `JSON` with the same document cast to `VARIANT` gives. So a JSON `null` document cast on its own becomes SQL `NULL`, as `'null'::JSON::VARIANT` does, and a JSON `null` below the root of the cast, inside a document or as a JSONO value inside a container, becomes `VARIANT_NULL`. The cast can be explicit (`::VARIANT`) or one that DuckDB adds itself, as in an `INSERT` into a `VARIANT` column or a `UNION` with a `VARIANT` branch. Numbers follow core json's rule: a non-negative integer becomes `UINT64`, a negative integer `INT64`, and a fraction, an integer beyond 64 bits, or a number with an exponent becomes `DOUBLE`, so `1.50` becomes `1.5` and `1e400` becomes `inf`. The cast is part of the extension's casts, not of the optimizer rewrite: it also holds with `PRAGMA disable_optimizer` and for a constant value. There is no implicit cast: a function that takes `VARIANT`, such as `variant_typeof`, does not take a JSONO value without `::VARIANT`.

```sql
SELECT jsono('{"p":1.50,"n":5,"big":12345678901234567890123}')::VARIANT::JSON;
-- {"big":1.2345678901234568e22,"n":5,"p":1.5}
SELECT variant_typeof(({'payload': jsono('{"n":-5}')}::VARIANT).payload.n);
-- INT64
```

**VARIANT values as JSONO.** A `VARIANT` becomes the JSONO value of its document — the document of the same `VARIANT` cast to `JSON` — wherever it enters jsono: as the argument of `jsono`, `try_jsono`, or `jsono(value, shredding := …)`; in a cast to JSONO, explicit or the one that an `INSERT` into a JSONO column adds, also at any depth of a `LIST`, `ARRAY`, `STRUCT`, or `MAP` cast to a container with JSONO at that place; and as a field, an element, or a `MAP` value of `jsono(struct)`, where it gets no lane. The value is built from the `VARIANT` itself, with no JSON text in between. A string stays a string: `jsono('"1"'::JSON::VARIANT)` is the string `"1"`. The types that a `VARIANT` holds beyond JSON become what `::JSON` writes for them: `DECIMAL`, `HUGEINT`, `UHUGEINT`, and `BIGNUM` a number with the exact digits (`1.50` stays `1.50`), `FLOAT` a number widened to `DOUBLE`, and dates, times, timestamps (`TIMESTAMPTZ` in UTC), `INTERVAL`, `UUID`, `BLOB`, `BIT`, and `GEOMETRY` a string. A non-finite `DOUBLE` or `FLOAT` anywhere in the `VARIANT` causes an error, as in `jsono(struct)`; `try_jsono` and `TRY_CAST` give `NULL`. A SQL `NULL` `VARIANT`, such as `'null'::JSON::VARIANT`, becomes SQL `NULL`, as its `::JSON` does, also as an element of a container cast; as a field of `jsono(struct)` it becomes JSON `null`, as a SQL `NULL` field does. A `VARIANT_NULL` inside the document, and at the root of a `VARIANT` that is not SQL `NULL`, is JSON `null`. The round trip through `VARIANT` is not exact for fractions: a JSONO `1.50` cast to `VARIANT` becomes the `DOUBLE` `1.5`. There is no cast from `VARIANT` to a shredded JSONO type; shred with `jsono(value, shredding := …)`.

```sql
SELECT to_json(jsono('{"n":"1","p":1.50}'::JSON::VARIANT));
-- {"n":"1","p":1.5}
SELECT to_json(jsono({'id': 7, 'payload': {'p': 1.50::DECIMAL(4,2), 'at': DATE '2024-01-02'}::VARIANT}));
-- {"id":7,"payload":{"at":"2024-01-02","p":1.50}}
```

**Core json reads over a constant shredded value.** A core json read of a shredded value — `->`, `->>`, `json_extract`, `json_extract_string`, `json_value`, `json_type`, `json_keys`, or `json_array_length` — can return `NULL` when the value is fully constant and either the read is an argument of another function or operator, or the read takes the value through an explicit conversion to JSON (`::JSON`, `to_json`). Examples are `upper(jsono({'a': 'q'}) ->> 'a')`, `to_json(jsono({'a': 5}) -> '$.a')`, `(jsono({'a': 5}) ->> 'a') || 'x'`, a chained `value -> 'a' ->> 'b'`, `json_extract_string(jsono({'a': 'q'})::JSON, '$.a')`, and a list-path read under a subscript, `json_extract_string(jsono({'a': 'q'}), ['$.a'])[1]`. A value is constant when it is built from literals or from a prepared-statement parameter. DuckDB evaluates such an argument while it binds the outer function, before the extension optimizer runs, and replaces the whole call with `NULL` when the argument evaluates to `NULL`. At that point core json reads the physical fields instead of the document. A conversion of such a value to JSON — `::JSON`, `to_json`, `json_quote` — in an argument of another function, a lambda body included, returns the physical fields themselves (`{"jsono":{"body$2":…}}`): DuckDB keeps the evaluated argument as a constant. Examples are `upper(jsono('{"a":1}', shredding := '{"a":"BIGINT"}')::JSON)` and `to_json(list_transform([jsono({'a': 1})], lambda x: x::JSON))`. A read that is not inside another function and reads the value directly, a comparison, and values from table columns or `VALUES` entries are correct. For a constant value, use the jsono-native functions with a full path: `jsono_extract`, `jsono_extract_string`, `jsono_type`, `jsono_keys`, or `jsono_array_length`, for example `upper(jsono_extract_string(jsono({'a': 'q'}), '$.a'))`. To convert a constant value to JSON, wrap it in `jsono(…)`, which makes it plain: `upper(jsono(jsono('{"a":1}', shredding := '{"a":"BIGINT"}'))::JSON)`.

**Nesting depth.** The parser refuses JSON that has more than 1000 levels (512 on macOS, where the worker-thread stacks are too small for the deeper recursion). Sanitizer builds decrease the limit only where their larger frames make it necessary: 32 with AddressSanitizer (each platform), and 32 with UndefinedBehaviorSanitizer on macOS. The UndefinedBehaviorSanitizer build on Linux keeps the full 1000.

**Not implemented.** The current surface is intentionally small:

- There is no cast from JSONO to a scalar type (`jsono('42')::INTEGER` is unsupported). Project string values with `->>` / `jsono_extract_string`, or typed fields with `jsono_transform`.
- There is no cast from JSONO to an arbitrary `STRUCT`. Only the physical six-BLOB shape is interchangeable with JSONO. Field extraction goes through `jsono_transform`.
- There is no dedicated table function that changes a JSONO array or object into rows. Use `unnest(jsono_entries(...))` for flattened scalar leaves, or `unnest(jsono_array_elements(...))` for array elements as rows.
- Object key order is not kept: keys are stored and written in sorted byte order.

## Build from source

A local build is the alternative to the community build. Use it for development, or for a platform that has no community build. A local build is unsigned, so DuckDB must permit unsigned extensions.

Prerequisites:

- [`uv`](https://docs.astral.sh/uv/) — controls the build and the Python tools.
- A C++17 toolchain and CMake.
- [Ninja](https://ninja-build.org/) — the build uses the Ninja generator by default. Use `GEN=make` to use Make.
- `ccache` (optional) — makes incremental builds faster.

Build and load (CLI):

1. Build the release extension:

   ```bash
   uv run --frozen make release
   ```

2. Start DuckDB with unsigned extensions permitted:

   ```bash
   ./build/release/duckdb -unsigned
   ```

3. Load the extension:

   ```sql
   LOAD './build/release/extension/jsono/jsono.duckdb_extension';
   ```

Python:

```python
import duckdb

con = duckdb.connect(":memory:", config={"allow_unsigned_extensions": "true"})
con.execute("LOAD './build/release/extension/jsono/jsono.duckdb_extension'")
```

## Development

Run the full local pre-PR gate with one command. The gate does the release build with its tests and the property and row-group pruning harnesses (100 property examples), the assert-enabled build with its tests and the constructor matrix, and the format check:

```bash
uv run --frozen make verify
```

Useful commands:

```bash
uv run --frozen make debug
uv run --frozen make reldebug
uv run --frozen make clean
uv run --frozen python bench/run_benchmarks.py --list
uv run --frozen python bench/compare_results.py --save-baseline
uv run --frozen python bench/compare_results.py
```

The DuckDB submodule is in `duckdb/`. Update it only with explicit submodule commands.

## Benchmarks

The `bench/` directory is the harness for comparisons between `jsono` versions and the core DuckDB `json` baseline. Run a smoke benchmark:

```bash
uv run --frozen python bench/bench.py --filter group_merge/1k --runs 1
```

[bench/README.md](bench/README.md) documents the operation set, the version and core-json comparisons, the field-sample scenarios, and the result-reading contract. [bench/PROFILING.md](bench/PROFILING.md) documents profiling.

## Contributing

Contributions and feedback are welcome. Please:

1. Open an issue first to discuss the changes.
2. Add or update SQLLogic tests in `test/sql/` for new behavior.
3. Run `uv run --frozen make verify` before you send a pull request; [Development](#development) lists what it runs. CI also runs `uv run --frozen make tidy-check`, which requires a local clang-tidy and compile-database setup.

See [GitHub Issues](https://github.com/Flamefork/duckdb-jsono/issues) for current tasks and feature requests.

## License

MIT. See [LICENSE](LICENSE).

For third-party components and their licenses, see [THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).

---
*This extension is based on the [DuckDB Extension Template](https://github.com/duckdb/extension-template).*
