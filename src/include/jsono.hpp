#pragma once

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "jsono_path.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/common/sql_identifier.hpp"

#include "string_view.hpp"

// Force inlining where a small decode is called once per scalar from the hot
// readers: left as a plain call the compiler keeps it out-of-line and pays a
// per-scalar 72-byte struct return; inlined, the struct is scalarized away.
// JSONO_COLD marks the throw-only slow paths out-of-line so the inlined hot
// path stays a compare-and-load.
#if defined(__GNUC__) || defined(__clang__)
#define JSONO_ALWAYS_INLINE inline __attribute__((always_inline))
#define JSONO_COLD          __attribute__((noinline, cold))
#else
#define JSONO_ALWAYS_INLINE inline
#define JSONO_COLD
#endif

namespace duckdb {

class ExtensionLoader;
class ClientContext;

// A jsono value is physically a nested STRUCT with exactly one layout field, named "jsono" for
// both plain and shredded values. Inside the layout field live a `body$2` STRUCT of six BLOBs (the
// binary JSONO body, see JsonoBodyStructType) and, for shredded values, a `shreds$2` STRUCT holding
// a reserved `$jsono$set` marker (the shred-set hash), the reserved `$jsono$spill$0`, `$jsono$spill$1`,
// … bitmap columns (per-row spilled-shred bits) plus one field per shred — a scalar shred is a bare
// typed lane, an array shred is a LIST. The `$<N>` suffixes are the layout revisions (see
// JSONO_BODY_REVISION); the layout field name `jsono` never carries one. The single layout name is
// deliberate: DuckDB reconciles set-operation branch types by field name (CombineStructTypes), so
// differently-shredded branches merge into one ordinary shredded type whose `shreds` is the union of
// the branches' shred sets — never a field-superset "union-merged" double struct. The struct cast
// NULL-fills a branch's missing shreds, which is exactly the writer's own "value stayed in the
// residual" encoding, so the merged value reads losslessly by construction. The flip side — a
// by-name cast silently dropping shreds when the target carries fewer shreds — is caught at read time
// by the shred manifest stored in the residual (see docs/jsono_format.md), not by the type system.
// The `$jsono$set` marker is the mandatory shared `shreds` member that lets such a by-name cast bind
// between ANY two shred sets, including fully disjoint ones. There is no user-defined logical-type
// alias: such an alias cannot survive Parquet (stripped) or DuckLake (rejected), so every stored
// value — DuckDB-native, Parquet or DuckLake — is just this nested STRUCT, recognised structurally
// (see TryParseJsonoLayoutType / IsJsonoType). Dispatch is structural rather than name-based; no JSON
// key or shred path is reserved, because user paths live only inside `.shreds`.
//
// Split heap design: keys (which are byte-identical across rows that share
// a schema) live in key_heap; per-row string values live in string_heap.
// Parquet column-dictionary encoding then dedups key_heap to a single
// entry per column chunk for shape-stable data, and KEY slot byte patterns
// become identical across rows (the offset into key_heap for "browser" is
// always the same byte position when the keys section is the same).

// Materialise the plain jsono STRUCT type. Helper so writers/readers and
// pluck-on-jsono can agree on the exact STRUCT shape; identical to
// JsonoRawStructType (kept as the name the function registrations read against).
LogicalType JsonoType();

// The physical plain JSONO STRUCT: STRUCT("jsono" STRUCT("body$2" STRUCT(6 BLOB))). There is no
// logical-type alias on top (DuckLake/Parquet reject user-defined aliases, so jsono carries none);
// this is the single source of truth for the plain layout. `jsono_storage_type()` exposes its DDL
// string so writers can declare storage columns without hardcoding the fields.
LogicalType JsonoRawStructType();

// The six-BLOB body STRUCT shared by every layout: STRUCT(slots BLOB, key_heap BLOB,
// string_heap BLOB, skips BLOB, lengths BLOB, nums BLOB). The binary JSONO body lives here,
// identical for plain and shredded.
LogicalType JsonoBodyStructType();

// One lane of a shred set as its producers hold it: the LOGICAL object-key path it lifts and the
// lane's value type. The physical STRUCT field name is derived from the path, never spelled by the
// caller — see JsonoShreddedStructType. The type is the PHYSICAL lane type: an object-array lane's
// element subfield names arrive already encoded (a logical element type is not a lane any writer
// emits, and the layout grammar classifies a struct carrying one as NotJsono rather than throwing —
// see ShredSubfieldNamesAreCanonical); JsonoLaneLogicalType is the decoded rendering.
struct JsonoLaneSpec {
	vector<PathStep> path;
	LogicalType type;
};

// The physical STRUCT of a shredded JSONO value: STRUCT("jsono" STRUCT("body$2" STRUCT(6 BLOB),
// "shreds$2" STRUCT("$jsono$set" BIGINT, "$jsono$spill$0" BIGINT [, "$jsono$spill$1" …], <shred fields>))).
// One shred field per `shreds` entry — a scalar shred is its bare value type, an array shred is the
// LIST as-is. This is the single source of truth for the shredded shape: the constructor and
// `jsono_storage_type` both build it here, so a column declared from the same shreds is
// byte-identical to the value's type.
//
// It is also the ONE place a lane's physical field name is minted (JsonoEncodeLaneName over the
// logical path). Taking paths rather than names is what makes that true: a producer holding an
// already-encoded name (a merged layout, the optimizer's canonical order) must decode it to get
// here, so no caller can smuggle a hand-spelled name into the type. An object-array lane's element
// SUBFIELD names are the one part minted elsewhere: they live inside the lane's value type, so the
// producer that builds that element type encodes them (JsonoEncodeLaneSubfieldName) before the
// spec reaches here — see JsonoLaneSpec.
//
// Shred field order follows `shreds`; callers pass them in canonical (encoded-name-sorted) order so
// the type is a pure function of the shred set, and they write shreds in that same order (shreds
// are written by index, so field and value order must agree). Sorting is deliberately NOT done here
// — it would silently desync a caller's own shred write order from the type's field order.
LogicalType JsonoShreddedStructType(const vector<JsonoLaneSpec> &shreds);

// A shred set in canonical order: sorted by the ENCODED lane name, which is sorting by path — both
// stages of the lane-name codec are order-preserving (see the lane-name boundary in jsono_path.hpp).
// Every canonical sort in the project uses this same key (the shred bind, the merge bind,
// jsono_storage_type, the spill ranks), and the equality it rests on is a property of that specific
// serialization: re-verify it first if the codec ever changes.
child_list_t<LogicalType> JsonoSortedShreds(const child_list_t<LogicalType> &shreds);

// The shredded type the shred writer builds for these lanes: the canonical order of `shreds`.
// `context` names the caller in a lane-name decode error.
LogicalType JsonoCanonicalShreddedType(const child_list_t<LogicalType> &shreds, const char *context);

// A lane's type as the shred manifest spells it: identical to the stored type except that an
// object-array lane's element subfield names are decoded back to the JSON keys they encode. The
// manifest is a per-row statement about the DOCUMENT, so neither half of an entry may carry the
// encoding — otherwise a future codec change would rewrite the bytes of every stored row, which is
// exactly what keeping the manifest logical buys. Writer and reader both build their side through
// this, so the comparison stays a byte compare.
inline LogicalType JsonoLaneLogicalType(const LogicalType &lane_type) {
	if (lane_type.id() != LogicalTypeId::LIST) {
		return lane_type;
	}
	auto &element = ListType::GetChildType(lane_type);
	if (element.id() != LogicalTypeId::STRUCT || StructType::IsUnnamed(element)) {
		return lane_type;
	}
	child_list_t<LogicalType> children;
	for (auto &sub : StructType::GetChildTypes(element)) {
		children.emplace_back(JsonoLaneSubfieldKey(sub.first.GetIdentifierName(), "jsono lane subfield"), sub.second);
	}
	return LogicalType::LIST(LogicalType::STRUCT(std::move(children)));
}

// The top-level field name of every layout (plain and shredded): "jsono". The permanent anchor —
// it never carries a revision, so a value of ANY revision stays recognizable as JSONO.
string JsonoLayoutName();

// The revisioned name of the residual field inside the layout struct: "body$2".
string JsonoBodyName();

// The revisioned name of the nested STRUCT (sibling of the residual) that holds the shred set:
// "shreds$2". Shredded-ness is exactly the presence of this field.
string JsonoShredsName();

// The reserved name of the shred-set marker, the field every writer emits first inside `shreds`. A BIGINT carrying the
// canonical layout hash (JsonoLayoutHashOf) of the shred set the row was written under — its uint64
// bits reinterpreted as signed — on a clean row, and that hash with its lowest bit flipped
// (JSONO_DIRTY_HASH_FLIP) on a dirty row (one whose `$jsono$spill` bitmap is non-empty); NULL only
// on a SQL-NULL row. The two-valued stamp keeps every totality proof a plain min/max question,
// which survives Parquet zone-maps, native storage and DuckLake's global min/max strings alike:
// min==max==H proves the scan all-clean under exactly the read shred set (every scalar shred reads
// as a bare struct_extract, zone-map pushable), while markers within the {H, H^1} pair prove the
// set identity with some dirty rows — whose spill statistics then decide per shred. A multi-file
// read unioning narrower shred sets carries an unrelated hash per file, which fails both patterns
// and keeps the residual COALESCE fallback. BIGINT not UBIGINT so the Parquet writer emits its
// min/max zone-map (unsigned ints get none). Reserved so no shred path can collide; the layout
// parser identifies it by name with any integer width (IsIntegral), tolerating a value
// round-tripped through a generic value->SQL->value path (e.g. DuckLake inlined-data INSERT) where
// the width may shift to HUGEINT.
string JsonoShredSetName();

// The reserved name of a per-row spill bitmap column — the ⌈N/63⌉ fields every writer emits right after the marker
// inside `shreds`: "$jsono$spill$0", "$jsono$spill$1", "$jsono$spill$2", … (every column carries its
// ordinal — nearly every real set fits column 0 alone). Each is a BIGINT whose bit b (0-based, low
// 63 bits — the sign bit stays clear so masks order as non-negative numbers in every zone-map) is set
// when the scalar shred at canonical rank 63*column + b diverted on this row: the value stayed in
// the residual (a type-gate miss or a container at the path) and a bare lane read would miss it.
// Canonical rank = the shred's position in the byte-wise sorted name list of the shred set, NOT
// the physical field position — a reorder-only cast (SameShredSet) keeps field order
// branch-dependent while the order-independent `$jsono$set` hash still matches, so the numbering
// must be permutation-invariant too. Array shreds get ranks but never set bits (they are never
// bare-read). All spill columns are NULL on a clean row (an all-zero mask is never stored) and on
// a SQL-NULL row, and all non-NULL on a dirty one (zeroes allowed per column), so min/max
// statistics describe the DIRTY rows alone: a systematic divert gives min==max==M per column,
// which decodes per shred exactly — one source's dirty lane never demotes its row-group's other
// shreds. The all-clean case deliberately leaves the columns with no values at all (the clean
// proof lives in the marker, see JsonoShredSetName): DuckLake's global stats carry no num_values,
// so neither an all-NULL bitmap nor an all-NULL LIST (the encoding rejected in plan 054 phase 0)
// can prove anything there by itself. Interpretation is identity-gated: a raw by-name cast copies
// the bitmaps across shred sets, where the foreign `$jsono$set` hash fails the identity check and
// the foreign numbering is conservatively ignored.
string JsonoShredSpillName(idx_t column);

// Whether `name` is a shred-spill column name ("$jsono$spill$<digits>"), whatever its column
// number. Shared by MatchJsonoLayoutField and the JsonoShredVector/JsonoShredSetVector/
// JsonoSpillColumnsOf family so recognition and reads classify the same field the same way.
bool JsonoIsShredSpillName(const string &name);

// The struct field index of `name` inside a `shreds` STRUCT LogicalType, or DConstants::INVALID_INDEX
// if absent. A set-op merge of a narrow and a wide shred set (CombineStructTypes) appends the wide
// branch's unique fields — including a second spill column — past the narrow branch's own fields, so
// the marker, the spill columns and the shreds are not always contiguous nor in a fixed relative
// order; every reader of a `shreds`-shaped STRUCT/stats pair must locate a field by this name lookup,
// never by a positional formula.
idx_t JsonoFindShredsFieldIndex(const LogicalType &shreds_type, const string &name);

// The marker stamp of a dirty row: the layout hash with its lowest bit flipped. Two adjacent
// values keep the marker's min/max decodable ({H} all-clean, {H^1} all-dirty, the pair mixed);
// stamping the mask itself would scatter min/max across 2^63 values and prove nothing.
constexpr uint64_t JSONO_DIRTY_HASH_FLIP = 1;

// Bits per spill column (the sign bit stays clear).
constexpr idx_t JSONO_SPILL_BITS = 63;

// The spill columns a shred set of `shred_count` needs: ⌈N/63⌉. Recognition additionally accepts
// FEWER columns than this (never more): a set-op merged type unites both branches' shreds but only
// the by-name union of their spill columns, which can under-provision a crossing union's set. Such
// a type stays fully readable — bits for ranks beyond its columns simply do not exist, so those
// shreds are never proven total and every read keeps the residual COALESCE.
inline idx_t JsonoSpillColumnCount(idx_t shred_count) {
	return (shred_count + JSONO_SPILL_BITS - 1) / JSONO_SPILL_BITS;
}

// Canonical layout hash of a shredded jsono type: HashShredSetIdentity over its shreds
// (encoded lane name + logical value type) in type order. Returns 0 for a plain / non-shredded type.
// Writers stamp this into the shred-set marker; the optimizer recomputes it from the read type
// to verify per-scan shred-set coverage before trusting the spill bitmap.
uint64_t JsonoLayoutHashOf(const LogicalType &type);

// The rank of each string in `names` (parallel vector): its position in the byte-wise sorted list.
// Nothing more — which order that IS belongs to what the caller ranks, and callers rank BOTH
// framings of a lane. Ranked over encoded lane names this is the spill-bit numbering and the type's
// canonical field order — permutation-invariant, so a set-op reorder-only cast (which keeps the
// order-independent set hash) cannot renumber the bits. Ranked over logical paths it is the
// manifest's emission order, a genuinely different permutation of the same lanes; the definition
// spells out why, and what the encoded-name order structurally is.
vector<idx_t> JsonoRanksInByteOrder(const vector<string> &names);

// The one loud exception to "a current-revision grammar miss stays silent": when the miss is a
// malformed LANE NAME inside a fully-anchored type (JsonoLayoutType::lane_name_malformed), every
// consumer that interprets the document would treat the value as an ordinary struct. A JSON read
// (`->>`, `->`, to_json, ::JSON) would silently answer NULL for every path — including paths in
// intact lanes and in the residual — and serialize the raw struct: a whole column going dark over
// one catalog typo. A JSONO conversion (jsono(), the cast to JSONO — and therefore the
// INSERT ... SELECT into a plain JSONO column that LOOKS like the "move the bytes" recovery this
// refusal recommends) would rebuild the document out of the raw layout fields, destroying it. The
// optimizer calls this where it declined a shredded rewrite, and the constructor/cast binds call it
// beside their foreign-layout refusal; it is a no-op for every other type and throws the grammar's
// own reason for this one. Passthrough (SELECT *, COPY), ::VARCHAR and DDL stay untouched, so
// backup and recovery work — RENAME back to the encoded name always, DROP only for a lane that
// held no stripped values (README, "Evolving the shred set").
void JsonoRejectMalformedAnchoredRead(const LogicalType &type);

// The classification of one JSONO layout field.
enum class JsonoLayoutKind : uint8_t { Plain, Shredded };

// The layout revisions this build reads and writes. They are carried in the layout field NAMES
// (`body$2`, `shreds$2`) because a name is the only thing that survives Parquet and DuckLake, and
// they are split because they version independent things: `body$N` the residual format WHOLE — its
// column layout (the set, names and types of the body blobs) AND the byte encoding inside them —
// `shreds$M` the shred layout (the reserved fields inside `shreds`, how a lane's path becomes its
// field name, the lane shape, the spill bit numbering, the marker's meaning). Splitting them keeps
// a shred-layout change from invalidating plain values, which are the bulk of stored data. There
// is no third axis: the header byte that once versioned the blob bytes separately is reserved
// space now, because a byte change and a column change invalidate exactly the same data, and only
// a version the TYPE carries can be refused at bind — once per column, before any partial output —
// and can force the rewrite-before-new-writes policy on an old column, which a byte inside the
// blobs never could.
//
// Bump `body$N` when a body blob column is added, removed, renamed or retyped, AND when the byte
// encoding inside the blobs changes — slot tags, payload semantics, heap layout, navigation
// metadata, required header flags. Bump `shreds$M` when the reserved field set inside `shreds`,
// the LANE NAMING (the path → field-name codec), the lane shape, the canonical rank numbering, the
// marker semantics or the spill bit encoding change — INCLUDING purely semantic changes the type
// cannot show, which is the case golden-byte tests exist to catch. Neither is bumped by the user's
// shred set or by the ⌈N/63⌉ spill column count: those are data under a fixed layout.
//
// The per-row shred manifest lives INSIDE the skips blob, so its framing is versioned by `body$N`
// like every other residual byte. What a shred-layout change does to it — a lane's path spelled
// differently, a different emission order — follows from the change that bumped `shreds$M` in the
// first place, and golden bytes are what pin it either way.
//
// Closing a revision is one commit with four parts; the checklist lives in docs/jsono_format.md →
// "Layout revisions" and is deliberately not restated here. The part easy to forget from this seat:
// since the first published revision, storage read-compat is a commitment, so the bump ships the
// compat reader for the revision it closes, with a read-test over that revision's own golden bytes
// (they move out of test/sql/jsono_layout_golden.test into that read-fixture).
constexpr idx_t JSONO_BODY_REVISION = 2;
constexpr idx_t JSONO_SHREDS_REVISION = 2;

// A parsed JSONO layout field: its shred (PHYSICAL lane name, LOGICAL-value-type) columns — the
// name as the type spells it, encoded, which ShredNamePath decodes to the lane's path — (empty for
// plain; a scalar shred's bare lane and an array shred's list are recorded by their value type) and the
// number of spill bitmap columns. The single grammar all predicates read against. Every writer
// emits the shred-set marker, then the spill columns, then the shreds, contiguously in that order —
// but a set-op merge of a narrow and a wide shred set (CombineStructTypes) can push a wide-only spill
// column and its wide-only shreds past the narrow branch's own shreds, so a READ type's `shreds`
// struct is not guaranteed to keep them contiguous or in that relative order. All three are
// therefore located BY NAME (JsonoFindShredsFieldIndex / JsonoIsShredSpillName), never by a
// positional formula. `body_revision` is set whenever the anchor parsed (so it is always known on a
// refusal); `shreds_revision` stays DConstants::INVALID_INDEX for a value carrying no shreds field at
// all. When several revisioned stems of one kind are present — a revision MIXTURE — the revision
// recorded is a foreign one, so the refusal reads the same whatever order the branches were merged
// in.
struct JsonoLayoutType {
	JsonoLayoutKind kind = JsonoLayoutKind::Plain;
	child_list_t<LogicalType> shreds;
	idx_t spill_columns = 0;
	idx_t body_revision = DConstants::INVALID_INDEX;
	idx_t shreds_revision = DConstants::INVALID_INDEX;
	// Set on a NotJsono answer whose failure is a LANE NAME — or an array lane's element SUBFIELD
	// name, minted by the same codec — that does not decode, reached only after the full
	// current-revision anchor matched (exact residual, `shreds$2`, marker and spill found by name).
	// That combination is a catalog-evolution typo or a hand-built imitation, never a type any
	// legal write narrows: generic value->SQL->value round-trips (the DuckLake flush) change TYPES
	// and keep names, so the type-narrowing near-misses this flag deliberately excludes stay
	// silent. JSON reads and JSONO conversions of a type with this flag are refused (see
	// JsonoRejectMalformedAnchoredRead) instead of silently answering NULL or grinding the value.
	bool lane_name_malformed = false;
};

// How a type relates to the JSONO layout grammar. `Foreign` is the whole point of the anchor: a
// value written by another layout revision — or a type mixing revisions, which is what a
// `union_by_name` scan over an old and a current file produces — stays recognizable AS JSONO instead
// of decaying into "some struct", which is what let core json silently serialize it. A type carrying
// only THIS revision but failing the grammar is NotJsono, not Foreign (see MatchJsonoLayoutField).
enum class JsonoLayoutMatch : uint8_t { NotJsono, Current, Foreign };

// Classify `type` against the layout grammar. NEVER throws — most callers only want to know what
// they are holding, so refusing is a separate decision and lives in exactly one place
// (JsonoRejectForeignLayout): one wording of the message, one place to change the policy. The
// anchor is deliberately narrow and permanent: a top-level STRUCT with exactly one field named
// `jsono` whose own field 0 is named `body` or `body$<digits>` AND is a STRUCT of nothing but
// BLOBs. Everything else about the layout may change across revisions; the anchor may not.
// `reason` is the explain-mode sink: pass nullptr (the hot path — every bind classifies ordinary
// types here) to skip formatting entirely, or a string to receive why a NotJsono was refused.
JsonoLayoutMatch MatchJsonoLayoutType(const LogicalType &type, JsonoLayoutType &out, string *reason = nullptr);

// Classification of `type` against the grammar, for `jsono_layout_diagnose`. The classification
// facts are handed out as struct FIELDS rather than rendered into a sentence: the grammar already
// holds them as JsonoLayoutMatch + JsonoLayoutType, and flattening them into prose left callers
// (this repo's own tests included) parsing the prose back. `reason` is the exception and stays free
// text — it is the grammar's OWN refusal text (see MatchJsonoLayoutType's `reason`), the same string
// the reads that refuse throw, so there is no second copy of the rules to drift from the one that
// decides. This is the only way to see why a value of the current revision failed the grammar — that
// case is deliberately silent at read time, so the read path hands the value to core json instead (an
// extract reads NULL, to_json serializes the physical struct).
LogicalType JsonoLayoutDiagnoseResultType();
Value JsonoDiagnoseLayoutMatch(const LogicalType &type);

// The revision phrase a foreign layout is described by ("layout revision body=0 shreds=0, this build
// reads body=2 shreds=2"), shared by the refusal and the diagnosis so the two cannot describe the
// same value differently.
string JsonoDescribeForeignLayout(const JsonoLayoutType &layout);

// The single refusal point for a foreign layout. No-op unless `type` is JsonoLayoutMatch::Foreign;
// otherwise throws an InvalidInputException naming the revisions read (the body one always, the
// shreds one when the value carries shreds) and the ones this build expects. `context` is the
// user-facing operation (a function name, "cast to VARCHAR", …).
void JsonoRejectForeignLayout(const LogicalType &type, const string &context);

// Parse `type` as an ordinary JSONO value of the CURRENT revision: a top-level STRUCT with exactly
// one valid `jsono` layout field (`body$2` only for plain, `body$2` + non-empty `shreds$2` for
// shredded). The single classifier the thin predicates (IsJsonoType / IsShreddedJsonoType) delegate
// to; a foreign layout answers false here, so callers that must reject it loudly go through
// JsonoRejectForeignLayout first.
bool TryParseJsonoLayoutType(const LogicalType &type, JsonoLayoutType &out);

// True when `type` is the plain JSONO STRUCT (a `jsono` layout field carrying only `body$2`). Strict:
// a shredded value is not a plain value (extending this to shredded would give silently wrong
// results where call sites read only the residual body).
bool IsJsonoType(const LogicalType &type);

// True when `type` is a shredded JSONO struct: a `jsono` layout field carrying `body$2` plus a
// non-empty `shreds$2`. Set operations over differently-shredded values reconcile into this same
// shape (the shred union), so there is no separate merged classification.
bool IsShreddedJsonoType(const LogicalType &type);

class Expression;

// Resolve a function's first (JSONO) argument and return the type to assign to its
// arguments[0]. SQLNULL/plain JSONO -> JsonoType(). Shredded -> JsonoType() when
// `reconstruct_shredded` (the binder then inserts the lossless reconstruct cast so the executor
// sees plain JSONO), else the shredded type itself (the executor reads its residual natively).
// Throws BinderException naming the function for any non-JSONO type, so an arbitrary struct is
// rejected loudly rather than silently routed through the struct constructor cast;
// ParameterNotResolvedException for an unresolved prepared parameter.
void JsonoRequireExtensionOptimizerForShredded(ClientContext &context, const LogicalType &type,
                                               const string &function_name);
LogicalType JsonoResolveJsonoArgument(ClientContext &context, const Expression &arg, const string &function_name,
                                      bool reconstruct_shredded);

// DuckDB casts the arguments to the bound function's argument types before the bind callback and
// rejects a bind that changes them, so argument types are decided in the resolve_types callback.
// This one serves a function whose only typing decision is its first argument's.
template <bool RECONSTRUCT_SHREDDED>
void JsonoResolveJsonoArg0Types(ResolveScalarFunctionTypesInput &input) {
	auto &bound_function = input.GetBoundFunction();
	bound_function.GetArguments()[0] =
	    JsonoResolveJsonoArgument(input.GetClientContext(), input.GetArgument(0),
	                              bound_function.GetName().GetIdentifierName(), RECONSTRUCT_SHREDDED);
}

// For a bind whose argument types fall out of the same analysis that builds its bind data: run it
// as resolve_types over copies of the uncast arguments and drop the bind data. The bind proper then
// sees the cast arguments and must assign the same types again.
template <bind_scalar_function_t BIND>
void JsonoResolveTypesThroughBind(ResolveScalarFunctionTypesInput &input) {
	vector<unique_ptr<Expression>> arguments;
	for (auto &argument : input.GetArguments()) {
		arguments.push_back(argument->Copy());
	}
	auto names = input.GetArgumentNames();
	if (names) {
		BindScalarFunctionInput bind_input(input.GetClientContext(), input.GetBoundFunction(), arguments, *names);
		BIND(bind_input);
	} else {
		BindScalarFunctionInput bind_input(input.GetClientContext(), input.GetBoundFunction(), arguments);
		BIND(bind_input);
	}
}

class Allocator;
class Vector;

// Parse a VARCHAR/JSON `source` vector into a plain JSONO `result` vector, throwing on
// invalid JSON (the jsono() text contract). Exposed so the shred constructor overload can
// parse-then-shred in one pass without duplicating the parser. Parsing takes its memory from
// `allocator`.
void JsonoParseTextVector(Vector &source, idx_t count, Vector &result, Allocator &allocator);

//===--------------------------------------------------------------------===//
// JSONO binary format
//
// A JSONO value is physically split into six BLOB children:
//   slots        — [Header (8 bytes)] [Slots (n × 8 bytes)]
//   key_heap     — key bytes referenced by KEY slots
//   string_heap  — string bytes consumed by STRING/NUMBER slots in walk order
//   skips        — [ContainerMetadataHeader] [sorted u32 container ids]
//                  [ContainerSpan...] [ObjectCheckpointIndex...]
//                  [ObjectCursorCheckpoint...] [shred manifest]
//   lengths      — u32 LE byte lengths of VAL_STR_HEAP / VAL_EXT-NUMBER values,
//                  walk order
//   nums         — u64 LE numeric payloads of VAL_INT60 / VAL_DEC60 /
//                  VAL_EXT-INT64/UINT64/DOUBLE values, walk order
//
// Header (little-endian throughout):
//   u32 magic        = 'JSNO' (0x4F4E534A)
//   u8  reserved     (0; held the blob format version until `body$N` took over versioning the bytes)
//   u8  flags        (bit0 = SORTED_KEYS)
//   u16 reserved
//
// Slot encoding: 64-bit little-endian word.
//   Top 4 bits  = tag
//   Low 60 bits = payload (semantics depend on tag)
//
// Key invariants enforced by writer:
//   - Every object's keys appear in ascending byte-wise order.
//   - Heaps may contain duplicate strings; deduplication is delegated to
//     Parquet column-dictionary encoding.
//===--------------------------------------------------------------------===//

namespace jsono {

constexpr uint32_t MAGIC = 0x4F4E534A; // 'JSNO' little-endian

namespace flags {
constexpr uint8_t SORTED_KEYS = 0x01;
}

// Tag namespace follows docs/jsono_format.md. Structure tags (0x0–0x4) carry
// containers and keys; literals (0x5–0x7) are payload-free single slots; hot
// value tags (0x8, 0xA, 0xB) cover the mass text-parse path; VAL_EXT (0xF) is
// the escape that absorbs the rare numeric tail via a subtype byte.
namespace tag {
constexpr uint64_t OBJ_START = 0x0;
constexpr uint64_t OBJ_END = 0x1;
constexpr uint64_t ARR_START = 0x2;
constexpr uint64_t ARR_END = 0x3;
constexpr uint64_t KEY = 0x4;
constexpr uint64_t VAL_NULL = 0x5;
constexpr uint64_t VAL_TRUE = 0x6;
constexpr uint64_t VAL_FALSE = 0x7;
constexpr uint64_t VAL_STR_HEAP = 0x8;
constexpr uint64_t VAL_INT60 = 0xA;
constexpr uint64_t VAL_DEC60 = 0xB; // fractional mantissa/scale, value = mantissa / 10^scale
constexpr uint64_t VAL_EXT = 0xF;
} // namespace tag

// VAL_EXT subtype byte (low 8 bits of the VAL_EXT slot payload). Selects the
// concrete extended encoding. Every VAL_EXT value is a single slot: INT64/
// UINT64/DOUBLE store their 64 raw bits as one `nums` entry, NUMBER stores its
// byte-exact text in string_heap with its length as one `lengths` entry.
namespace ext_subtype {
constexpr uint64_t INT64 = 0;  // signed 2^59..2^63, one nums entry
constexpr uint64_t UINT64 = 1; // unsigned 2^63..2^64-1, one nums entry
constexpr uint64_t DOUBLE = 2; // IEEE double bits (jsono(STRUCT) path), one nums entry
constexpr uint64_t NUMBER = 3; // raw bignum/high-precision text in string_heap, one lengths entry
constexpr uint64_t COUNT = 4;
} // namespace ext_subtype

constexpr uint64_t TAG_SHIFT = 60;
constexpr uint64_t PAYLOAD_MASK = (uint64_t(1) << 60) - 1;

inline uint64_t MakeSlot(uint64_t t, uint64_t payload) {
	return (t << TAG_SHIFT) | (payload & PAYLOAD_MASK);
}

inline uint64_t SlotTag(uint64_t slot) {
	return slot >> TAG_SHIFT;
}

inline uint64_t SlotPayload(uint64_t slot) {
	return slot & PAYLOAD_MASK;
}

inline uint64_t MakeExtSlot(uint64_t subtype) {
	return MakeSlot(tag::VAL_EXT, subtype);
}

inline uint64_t ExtSubtype(uint64_t slot) {
	return SlotPayload(slot) & 0xFF;
}

// KEY payload layout: heap_offset (36 bits high) << 24 | heap_len (24 bits low).
// KEYs still carry their heap offset because key_heap is dict-encoded by
// Parquet (every row has the same key set in the same sorted order, so the
// dictionary collapses to a single entry per column chunk and the offsets
// are byte-identical across rows already).
//
// VAL_STR_HEAP carries no payload: the byte length lives in the `lengths`
// stream and the byte offset into string_heap is implicit — the reader
// maintains a cursor pair (heap bytes + lengths index) in walk order.
constexpr uint64_t HEAP_LEN_BITS = 24;
constexpr uint64_t HEAP_LEN_MASK = (uint64_t(1) << HEAP_LEN_BITS) - 1;

inline uint64_t MakeKeyPayload(uint64_t heap_offset, uint64_t heap_len) {
	return (heap_offset << HEAP_LEN_BITS) | (heap_len & HEAP_LEN_MASK);
}

inline uint64_t KeyOffset(uint64_t payload) {
	return payload >> HEAP_LEN_BITS;
}

inline uint64_t KeyLen(uint64_t payload) {
	return payload & HEAP_LEN_MASK;
}

// OBJ_START/ARR_START payload: container id into skips plus inline
// child count. Only OBJ_START uses child_count; arrays store 0.
constexpr uint64_t CONTAINER_CHILD_COUNT_BITS = 24;
constexpr uint64_t CONTAINER_CHILD_COUNT_MASK = (uint64_t(1) << CONTAINER_CHILD_COUNT_BITS) - 1;
constexpr uint64_t CONTAINER_ID_MAX = PAYLOAD_MASK >> CONTAINER_CHILD_COUNT_BITS;

constexpr uint32_t NO_OBJECT_CHECKPOINTS = std::numeric_limits<uint32_t>::max();
// Container ids below this resolve through the downward hint scan in TryContainerSpan
// (<= SPAN_HINT_LIMIT probes, usually 1-2) instead of the binary search; the bound also
// caps the scan length.
constexpr uint64_t SPAN_HINT_LIMIT = 4;
constexpr uint32_t OBJECT_CHECKPOINT_STRIDE = 16;

// Whether this translation unit is built with AddressSanitizer instrumentation.
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define JSONO_ADDRESS_SANITIZER 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#define JSONO_ADDRESS_SANITIZER 1
#endif
// Whether this translation unit is built with UBSan instrumentation (without ASan). The detection
// is clang-only (`__has_feature`); GCC defines no equivalent, so a GCC UBSan build keeps the
// uninstrumented bounds.
#if defined(__has_feature) && !defined(JSONO_ADDRESS_SANITIZER)
#if __has_feature(undefined_behavior_sanitizer)
#define JSONO_UB_SANITIZER 1
#endif
#endif
// Whether this translation unit is built with ThreadSanitizer instrumentation. TSan's shadow
// bookkeeping makes frames fatter than ASan's, so a build that keeps the uninstrumented depth
// bound dies in jsono_depth_limit.test before it can report a single race — which is what the
// first TSan run of this repository did.
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define JSONO_THREAD_SANITIZER 1
#endif
#endif
#if defined(__SANITIZE_THREAD__)
#define JSONO_THREAD_SANITIZER 1
#endif

// Maximum container nesting accepted by the writer and the recursive readers.
// The tape walkers recurse per nesting level, so an unbounded depth overflows
// the C++ stack; this bound makes the guard trip before that happens. The release
// bounds (1000, or 512 on macOS) stay far above any realistic document (real JSON
// nests a few dozen levels deep); a sanitizer build drops far lower, close to that
// ceiling, because its instrumented frames overflow the stack much sooner.
// AddressSanitizer's fat frames sit atop a deep execution pipeline on a ~512 KiB
// macOS worker-thread stack, and the
// over-limit exception is itself serialized (yyjson, via DuckDB's ToJSON exception
// constructor) at the deepest recursion frame, so the guard must fire much sooner
// there to stay ahead of a stack overflow. 50 was still too high — the serialized
// throw overflowed ~2/3 of runs (ASLR-dependent). 32 clears the deepest exercised
// document (depth 30 in jsono_depth_limit.test) yet leaves ~18 recursion frames of
// headroom below the observed overflow point for the throw's own serialization.
// A UBSan-only build keeps the full depth EXCEPT on macOS: UBSan frames are thinner than
// ASan's but still overflow macOS's ~512 KiB worker-thread stacks ASLR-dependently anywhere
// past a few dozen levels (observed: strip recursion died between 128 and 150; the over-limit
// guard throw at the deepest parse frame died 4/10 runs even at 64). Linux worker threads get
// the platform-default 8 MiB stack, which fits the full 1000-level recursion — that is where
// the UBSan full-depth CI job runs depths the ASan bound never reaches.
// The depth-999 stress showed even the RELEASE recursion plus the guard throw overflowing the macOS
// stack ASLR-dependently (2/10 unittest runs, bus error) — the guard must trip before the stack does,
// so the release bound is halved on macOS.
// ThreadSanitizer is the fattest of the three: its per-frame shadow bookkeeping killed the depth-30
// document outright (SIGILL, no diagnostic — a stack overflow, not a race report), so it takes the
// same low bound as ASan on every platform rather than only on macOS.
#if defined(JSONO_ADDRESS_SANITIZER) || defined(JSONO_THREAD_SANITIZER)
constexpr size_t JSONO_MAX_NESTING_DEPTH = 32;
#elif defined(JSONO_UB_SANITIZER) && defined(__APPLE__)
constexpr size_t JSONO_MAX_NESTING_DEPTH = 32;
#elif defined(__APPLE__)
constexpr size_t JSONO_MAX_NESTING_DEPTH = 512;
#else
constexpr size_t JSONO_MAX_NESTING_DEPTH = 1000;
#endif

// Shape-hash helpers — short-input wyhash-inspired mixer. Both the writer (per-object
// shape fingerprint stored in ContainerSpan) and the DOM builder (DOM-order key
// fingerprint for its shape cache) hash key bytes; one definition shared here.
//
// The two consumers trust a hash match differently. The persisted ContainerSpan.shape_hash
// is always re-validated: read caches (RankCache/JsonoTrieRankCache) use it only as a
// prefilter and re-confirm the actual key on every hit, and jsono_validate recomputes it —
// a collision costs a recompute, never a wrong answer. The DOM shape-cache LOOKUP
// fingerprint is the one site that trusts a hash match authoritatively (a hit reuses the
// cached key permutation with no re-check); its collision failure mode and the per-builder
// salt that guards against constructed collisions are documented in jsono_dom.hpp. The
// mixer is NOT keyed (fixed seed/prime below) — which is exactly why that lookup is salted
// while the re-validated persisted hash is not.
// The compiler chooses the branch, so the two MUST agree bit for bit: this value is persisted in
// ContainerSpan.shape_hash, and jsono_validate recomputes it, so a writer built by a compiler
// without __int128 (MSVC) would otherwise store bytes a reader built by clang calls invalid — the
// format would depend on the compiler. The portable half is split into named steps because a C++11
// constexpr body is one return expression, and these are static_asserted below; a compiler that has
// __int128 never executes them at run time.
constexpr uint64_t MulPartialT(uint64_t a, uint64_t b) {
	return (a >> 32) * (b & 0xFFFFFFFFULL) + (((a & 0xFFFFFFFFULL) * (b & 0xFFFFFFFFULL)) >> 32);
}
constexpr uint64_t MulPartialMid(uint64_t a, uint64_t b) {
	return (a & 0xFFFFFFFFULL) * (b >> 32) + (MulPartialT(a, b) & 0xFFFFFFFFULL);
}
constexpr uint64_t MulHigh64(uint64_t a, uint64_t b) {
	return (a >> 32) * (b >> 32) + (MulPartialT(a, b) >> 32) + (MulPartialMid(a, b) >> 32);
}
constexpr uint64_t MulLow64(uint64_t a, uint64_t b) {
	return (MulPartialMid(a, b) << 32) | ((a & 0xFFFFFFFFULL) * (b & 0xFFFFFFFFULL) & 0xFFFFFFFFULL);
}
constexpr uint64_t HashMix64Portable(uint64_t a, uint64_t b) {
	return MulLow64(a, b) ^ MulHigh64(a, b);
}

inline uint64_t HashMix64(uint64_t a, uint64_t b) {
#if defined(__SIZEOF_INT128__)
	__uint128_t r = static_cast<__uint128_t>(a) * b;
	return static_cast<uint64_t>(r) ^ static_cast<uint64_t>(r >> 64);
#else
	return HashMix64Portable(a, b);
#endif
}

#if defined(__SIZEOF_INT128__)
// Pin the portable half against the branch this build actually runs. The suite cannot do this: every
// document it covers stays inside the operand range where even a carry-dropping fold agrees, which is
// exactly how a fold that dropped the carry out of `ah*bl + al*bh` survived here unnoticed — and it
// would have shipped a Windows writer whose shape_hash disagreed with every other platform's. The
// three pairs below are ones where that fold diverged.
static_assert(HashMix64Portable(0xEB8F624FB804D820ULL, 0x633A50EEE0F9E038ULL) == 0x167271FF02080419ULL,
              "portable HashMix64 must fold the full 128-bit product");
static_assert(HashMix64Portable(0xC9C18070B6D13089ULL, 0x6D4B9ADBEBCD1F5EULL) == 0xC8DBD2A74E1AF1A3ULL,
              "portable HashMix64 must fold the full 128-bit product");
static_assert(HashMix64Portable(0xAC0AE4E2F729B4C8ULL, 0xC76ABF436FA84DCAULL) == 0x402D847F4B4C1896ULL,
              "portable HashMix64 must fold the full 128-bit product");
#endif

// THE key order: unsigned byte comparison, then length. Every path that sorts, dedups, binary-searches
// or validates object keys must go through this one function.
//
// It is spelled with an explicit memcmp rather than `nonstd::string_view::compare` because that is not
// the same order on every compiler. Under C++11 string-view-lite compares through its own
// `detail::compare`, which is a per-character `*s1 < *s2` over `char` — signed on the usual targets —
// and only a `__builtin_memcmp` overload, gated on the compiler having that builtin, rescues it. Clang
// and GCC take the rescue; MSVC does not, and sorted `"ключ"` (0xD0 → -48) ahead of `"s"` (0x73), so a
// Windows writer stored a different key order, in the blob bytes, than every other platform.
JSONO_ALWAYS_INLINE int CompareJsonoKeys(nonstd::string_view a, nonstd::string_view b) {
	auto n = std::min(a.size(), b.size());
	if (n > 0) {
		auto c = std::memcmp(a.data(), b.data(), n);
		if (c != 0) {
			return c;
		}
	}
	if (a.size() < b.size()) {
		return -1;
	}
	if (a.size() > b.size()) {
		return 1;
	}
	return 0;
}

constexpr uint64_t HASH_PRIME = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t HASH_SEED = 0xCBF29CE484222325ULL;

inline uint64_t HashBytes(uint64_t state, const char *data, size_t len) {
	while (len >= 8) {
		uint64_t v;
		std::memcpy(&v, data, 8);
		state = HashMix64(state ^ v, HASH_PRIME);
		data += 8;
		len -= 8;
	}
	if (len > 0) {
		uint64_t v = 0;
		std::memcpy(&v, data, len);
		state = HashMix64(state ^ v, HASH_PRIME);
	}
	return state;
}

inline uint64_t HashKey(uint64_t state, nonstd::string_view key) {
	state = HashBytes(state, key.data(), key.size());
	// Length-prefix so {"ab","c"} and {"a","bc"} don't collide on byte concat.
	return HashMix64(state ^ uint64_t(key.size()), HASH_PRIME);
}

struct ContainerMetadataHeader {
	uint32_t span_count;
	uint32_t checkpoint_index_count;
	uint32_t checkpoint_count;
};

// ContainerSpan carries the subtree's slot span, string_heap byte span, lengths/
// nums entry counts, and (for objects) a shape_hash: the fingerprint of the
// object's sorted key sequence. Spans are stored only for non-empty arrays and
// objects with child_count > OBJECT_CHECKPOINT_STRIDE; a sorted sparse
// container-id index precedes the span records (see docs/jsono_format.md). Arrays
// store shape_hash = 0 (never read — the rank cache only runs on objects).
struct ContainerSpan {
	uint32_t slot_span;
	uint32_t string_byte_span;
	uint64_t shape_hash;
	uint32_t length_count;
	uint32_t num_count;
};

struct ObjectCheckpointIndex {
	uint32_t container_id;
	uint32_t checkpoint_offset;
	uint16_t checkpoint_stride;
	uint16_t reserved;
};

struct ObjectCursorCheckpoint {
	uint32_t slot_delta;
	uint32_t string_delta;
	uint32_t length_delta;
	uint32_t num_delta;
};

static_assert(sizeof(ContainerMetadataHeader) == 12, "ContainerMetadataHeader must be exactly 12 bytes");
static_assert(sizeof(ContainerSpan) == 24, "ContainerSpan must be exactly 24 bytes");
static_assert(sizeof(ObjectCheckpointIndex) == 12, "ObjectCheckpointIndex must be exactly 12 bytes");
static_assert(sizeof(ObjectCursorCheckpoint) == 16, "ObjectCursorCheckpoint must be exactly 16 bytes");

// The reader's walk state over one JSONO value: the slot position plus the three
// implicit-offset stream cursors. string_cursor counts string_heap BYTES;
// length_cursor / num_cursor count `lengths` (u32) / `nums` (u64) ENTRIES. All
// four advance together in tree-walk order; ContainerSpan / ObjectCursorCheckpoint
// carry per-stream deltas so a subtree skip or checkpoint jump moves the whole
// cursor in O(1).
struct JsonoCursor {
	size_t pos = 0;
	size_t string_cursor = 0;
	size_t length_cursor = 0;
	size_t num_cursor = 0;
};

// One shred-manifest entry: a path the shred writer stripped out of this row's residual (its value
// lives only in the shred) and the shred type it was written as. The views point into the skips blob.
//
// An object-array lane records its element subfields SEPARATELY (`subfields`, the raw LV-framed
// block; `type` is then empty) rather than as one rendered type string. That is what lets a reader
// accept a lane whose element struct gained a subfield it does not know: the write-time claim is
// "these subfields were stripped", and a subfield the reading type carries beyond them is simply a
// column of NULLs whose values are still in the residual skeleton. With the type as one string the
// two cases — a subfield ADDED beside mine, and my subfield DROPPED — are the same inequality, so
// the reader had to refuse both, and `read_parquet(union_by_name := true)` over files with
// different element subfields was unreadable.
struct ShredManifestEntry {
	nonstd::string_view path;
	nonstd::string_view type;
	nonstd::string_view subfields;
};

constexpr uint8_t SHRED_MANIFEST_TYPE_VARCHAR = 1;
constexpr uint8_t SHRED_MANIFEST_TYPE_BIGINT = 2;
constexpr uint8_t SHRED_MANIFEST_TYPE_UBIGINT = 3;
constexpr uint8_t SHRED_MANIFEST_TYPE_DOUBLE = 4;
constexpr uint8_t SHRED_MANIFEST_TYPE_BOOLEAN = 5;
constexpr uint8_t SHRED_MANIFEST_TYPE_VARCHAR_LIST = 6;
constexpr uint8_t SHRED_MANIFEST_TYPE_BIGINT_LIST = 7;
constexpr uint8_t SHRED_MANIFEST_TYPE_UBIGINT_LIST = 8;
constexpr uint8_t SHRED_MANIFEST_TYPE_DOUBLE_LIST = 9;
constexpr uint8_t SHRED_MANIFEST_TYPE_BOOLEAN_LIST = 10;
// An object-array lane (LIST<STRUCT<…>>). Its element subfields follow the code as their own
// length-prefixed list, so this is the one code with no entry in the type-name table below.
constexpr uint8_t SHRED_MANIFEST_TYPE_OBJECT_ARRAY = 11;

struct ShredManifestCompactType {
	uint8_t code;
	nonstd::string_view name;
};

// Codes are wire format (format-locked): they are written into the residual skips blob and must not
// be renumbered. OBJECT_ARRAY (11) is not in this table — its type is its subfield list, not a name.
static constexpr ShredManifestCompactType SHRED_MANIFEST_COMPACT_TYPES[] = {
    {SHRED_MANIFEST_TYPE_VARCHAR, nonstd::string_view("VARCHAR", 7)},
    {SHRED_MANIFEST_TYPE_BIGINT, nonstd::string_view("BIGINT", 6)},
    {SHRED_MANIFEST_TYPE_UBIGINT, nonstd::string_view("UBIGINT", 7)},
    {SHRED_MANIFEST_TYPE_DOUBLE, nonstd::string_view("DOUBLE", 6)},
    {SHRED_MANIFEST_TYPE_BOOLEAN, nonstd::string_view("BOOLEAN", 7)},
    {SHRED_MANIFEST_TYPE_VARCHAR_LIST, nonstd::string_view("VARCHAR[]", 9)},
    {SHRED_MANIFEST_TYPE_BIGINT_LIST, nonstd::string_view("BIGINT[]", 8)},
    {SHRED_MANIFEST_TYPE_UBIGINT_LIST, nonstd::string_view("UBIGINT[]", 9)},
    {SHRED_MANIFEST_TYPE_DOUBLE_LIST, nonstd::string_view("DOUBLE[]", 8)},
    {SHRED_MANIFEST_TYPE_BOOLEAN_LIST, nonstd::string_view("BOOLEAN[]", 9)},
};
static_assert(sizeof(SHRED_MANIFEST_COMPACT_TYPES) / sizeof(SHRED_MANIFEST_COMPACT_TYPES[0]) == 10,
              "the manifest type-name table must cover every scalar and scalar-array code");

inline nonstd::string_view ShredManifestCompactTypeName(uint8_t code) {
	for (auto &entry : SHRED_MANIFEST_COMPACT_TYPES) {
		if (entry.code == code) {
			return entry.name;
		}
	}
	throw InvalidInputException("malformed JSONO: unknown shred manifest type code");
}

// One shred of a reading type, in the framing the manifest is verified against: the lane's logical
// path in the manifest spelling plus either its type name (scalar and scalar-array lanes) or its element subfields as
// (JSON key, type name) pairs sorted by key (object-array lanes). Built once per reader from the
// reading type, compared per distinct manifest tail.
struct JsonoShredSignature {
	std::string path;
	std::string type;
	std::vector<std::pair<std::string, std::string>> subfields;
};

// The reading type's shreds in the framing the manifest is verified against. The one builder: every
// reader — the per-chunk cache, the per-call verifier, and the plan constant the optimizer emits —
// goes through it, so writer and reader always name a lane the same way. A type that is not current
// shredded JSONO yields no signatures, which is the strictest reading: any manifest entry then fails.
inline void JsonoBuildShredSignatures(const LogicalType &type, std::vector<JsonoShredSignature> &out) {
	out.clear();
	JsonoLayoutType layout;
	if (!TryParseJsonoLayoutType(type, layout)) {
		return;
	}
	out.reserve(layout.shreds.size());
	for (auto &shred : layout.shreds) {
		JsonoShredSignature signature;
		signature.path = JsonoLaneManifestPath(shred.first.GetIdentifierName());
		auto logical = JsonoLaneLogicalType(shred.second);
		if (logical.id() == LogicalTypeId::LIST && ListType::GetChildType(logical).id() == LogicalTypeId::STRUCT) {
			// An object-array lane is compared subfield by subfield, so it carries them rather than one
			// rendered type. Ascending by key, matching the order the writer stores them in.
			for (auto &sub : StructType::GetChildTypes(ListType::GetChildType(logical))) {
				signature.subfields.emplace_back(sub.first, sub.second.ToString());
			}
			std::sort(signature.subfields.begin(), signature.subfields.end(),
			          [](const std::pair<std::string, std::string> &a, const std::pair<std::string, std::string> &b) {
				          return a.first < b.first;
			          });
		} else {
			signature.type = logical.ToString();
		}
		out.push_back(std::move(signature));
	}
}

// The shred SET's identity hash, over (physical lane name, stored type) pairs — the stamp in the
// `$jsono$set` marker, not anything the manifest reads. Its input is the type's own spelling, so it
// answers "is this the same shred set" without decoding a single lane name.
inline uint64_t HashShredSetIdentity(const std::vector<std::pair<std::string, std::string>> &lanes) {
	uint64_t h = HashMix64(HASH_SEED ^ uint64_t(lanes.size()), HASH_PRIME);
	for (auto &lane : lanes) {
		h = HashKey(h, nonstd::string_view(lane.first.data(), lane.first.size()));
		h = HashKey(h, nonstd::string_view(lane.second.data(), lane.second.size()));
	}
	return h;
}

// The shred manifest is the tail of the skips blob, after the checkpoint sections: an entry count
// then one length-prefixed path and type code each, an object-array lane's entry continuing with its
// element subfields (see docs/jsono_format.md). An entry
// records the lane's LOGICAL path (the `$.`-always text), not its encoded field name: the manifest
// is a per-row statement about the DOCUMENT, while the encoding is a transport artifact of a DuckDB
// limitation at the TYPE level. Entries are sorted by that logical path — which is NOT the type's
// field order (that follows the encoded name), so writers order them explicitly; the two-pointer
// walkers of keyed group_merge merge manifest against shreds under this order. A plain value writes
// no manifest (the skips blob ends at the checkpoints), which reads as zero entries.
// The manifest is the write-time record of which paths are NOT in the residual: a reader holding
// fewer (or differently typed) shreds than the manifest lists cannot reproduce the value — that row
// was narrowed by a raw struct cast — and must fail loud instead of silently dropping the value.

// The byte offset within a residual's skips blob where the shred-manifest tail begins (== skips_size
// for a value with no manifest). The fixed metadata header at the blob's front declares the span and
// checkpoint section sizes; whatever follows them is the manifest. Shared by JsonoView::ParseHeader
// and the soft-residual manifest strip so both agree on the boundary.
inline size_t JsonoSkipsManifestOffset(const uint8_t *skips, size_t skips_size) {
	if (skips_size == 0) {
		return 0;
	}
	if (skips_size < sizeof(ContainerMetadataHeader)) {
		// The writer always emits the fixed metadata header, so a shorter non-empty blob is corruption.
		throw InvalidInputException("malformed JSONO: metadata blob is shorter than its header");
	}
	ContainerMetadataHeader header;
	std::memcpy(&header, skips, sizeof(header));
	auto required = uint64_t(sizeof(ContainerMetadataHeader)) + uint64_t(header.span_count) * sizeof(uint32_t) +
	                uint64_t(header.span_count) * sizeof(ContainerSpan) +
	                uint64_t(header.checkpoint_index_count) * sizeof(ObjectCheckpointIndex) +
	                uint64_t(header.checkpoint_count) * sizeof(ObjectCursorCheckpoint);
	if (required > skips_size) {
		throw InvalidInputException("malformed JSONO: metadata blob is shorter than its declared spans");
	}
	return size_t(required);
}

// Walk an object-array entry's subfield block, calling `fn(key, type_code)` per subfield. The block
// is `u16 count` then `u16 key_len, key bytes, u8 type_code` per subfield, keys ascending. Bounds
// are re-checked here rather than assumed from the framing walk: this also runs over the raw slice
// a caller kept, and a truncated read would otherwise walk off the blob.
template <class FN>
inline void WalkShredManifestSubfields(nonstd::string_view block, FN &&fn) {
	size_t cursor = 0;
	auto read = [&](void *dst, size_t bytes) {
		if (bytes > block.size() - cursor) {
			throw InvalidInputException("malformed JSONO: shred manifest subfield list is truncated");
		}
		std::memcpy(dst, block.data() + cursor, bytes);
		cursor += bytes;
	};
	uint16_t count;
	read(&count, sizeof(count));
	for (uint16_t i = 0; i < count; i++) {
		uint16_t key_len;
		read(&key_len, sizeof(key_len));
		if (key_len > block.size() - cursor) {
			throw InvalidInputException("malformed JSONO: shred manifest subfield list is truncated");
		}
		auto key = nonstd::string_view(block.data() + cursor, key_len);
		cursor += key_len;
		uint8_t code;
		read(&code, sizeof(code));
		fn(key, code);
	}
	if (cursor != block.size()) {
		throw InvalidInputException("malformed JSONO: shred manifest subfield list has trailing bytes");
	}
}

template <class SINK>
struct StrictShredManifestSink {
	explicit StrictShredManifestSink(SINK &sink_p) : sink(sink_p) {
	}

	void OnEntry(ShredManifestEntry entry) {
		if (has_previous && CompareJsonoKeys(previous_path, entry.path) >= 0) {
			throw InvalidInputException("malformed JSONO: shred manifest entries are not strictly sorted");
		}
		previous_path = entry.path;
		has_previous = true;
		sink.OnEntry(entry);
	}

	SINK &sink;
	nonstd::string_view previous_path;
	bool has_previous = false;
};

// The shred-manifest framing walker, shared by the parse (ParseShredManifestBytes) and validate
// (ValidateShredManifestBytes) paths via a sink — the same pattern as DecodeScalarSlot's decode/skip
// twins. The walker owns how the tail's bytes frame into entries; the sink decides what to do with
// each one: collect it (ShredManifestCollectSink) or discard it (ShredManifestDiscardSink). It
// streams entries one at a time through the cursor's bounds-checked reads and NEVER sizes an
// allocation from the untrusted entry_count, so a corrupt over-long count throws
// InvalidInputException on the first over-read before any large allocation — keeping the validate
// path allocation-free (jsono_validate catches only InvalidInputException; a reserve(entry_count) on
// a bogus huge count would std::bad_alloc and crash instead of reporting corruption as `false`).
template <class SINK>
inline void WalkShredManifestFramingBytes(const char *data, size_t size, SINK &sink) {
	if (size == 0) {
		return;
	}
	size_t cursor = 0;
	auto read_bytes = [&](void *dst, size_t bytes) {
		if (bytes > size - cursor) {
			throw InvalidInputException("malformed JSONO: shred manifest is shorter than its declared entries");
		}
		std::memcpy(dst, data + cursor, bytes);
		cursor += bytes;
	};
	uint32_t entry_count;
	read_bytes(&entry_count, sizeof(entry_count));
	auto read_lv = [&]() {
		uint16_t len;
		read_bytes(&len, sizeof(len));
		if (len > size - cursor) {
			throw InvalidInputException("malformed JSONO: shred manifest is shorter than its declared entries");
		}
		auto value = nonstd::string_view(data + cursor, len);
		cursor += len;
		return value;
	};
	for (uint32_t i = 0; i < entry_count; i++) {
		auto path = read_lv();
		uint8_t type_code;
		read_bytes(&type_code, sizeof(type_code));
		if (type_code != SHRED_MANIFEST_TYPE_OBJECT_ARRAY) {
			sink.OnEntry(ShredManifestEntry {path, ShredManifestCompactTypeName(type_code), nonstd::string_view()});
			continue;
		}
		// The subfield list is walked here for its bounds checks but handed on as ONE raw slice: the
		// verify re-walks it only for a manifest tail it has not seen before
		// (ShredManifestVerifier::TailMatches memoizes the rest), and the validate path must stay
		// allocation-free.
		auto block_start = cursor;
		uint16_t subfield_count;
		read_bytes(&subfield_count, sizeof(subfield_count));
		if (subfield_count == 0) {
			// A lane's element STRUCT is never empty (IsShredArrayType refuses one), so a zero count is
			// not a lane a writer emitted. Rejected HERE rather than tolerated in the verify, because an
			// entry claiming nothing was stripped is a claim the verify cannot fail: it would accept any
			// reading type for this path, which is exactly the raw-cast loss the manifest exists to
			// catch — a row whose subfields really were stripped would then read back short, silently.
			throw InvalidInputException("malformed JSONO: object-array manifest entry declares no subfields");
		}
		for (uint16_t s = 0; s < subfield_count; s++) {
			read_lv();
			uint8_t subfield_code;
			read_bytes(&subfield_code, sizeof(subfield_code));
			ShredManifestCompactTypeName(subfield_code);
		}
		auto subfields = nonstd::string_view(data + block_start, cursor - block_start);
		sink.OnEntry(ShredManifestEntry {path, nonstd::string_view(), subfields});
	}
	if (cursor != size) {
		throw InvalidInputException("malformed JSONO: shred manifest has trailing bytes");
	}
}

template <class SINK>
inline void WalkShredManifestBytes(const char *data, size_t size, SINK &sink) {
	StrictShredManifestSink<SINK> strict_sink(sink);
	WalkShredManifestFramingBytes(data, size, strict_sink);
}

// Collecting sink: grows `entries` incrementally with push_back (never reserve(entry_count)), so the
// parse path never allocates beyond bytes the cursor has already bounds-checked.
struct ShredManifestCollectSink {
	std::vector<ShredManifestEntry> &entries;
	void OnEntry(ShredManifestEntry entry) {
		entries.push_back(entry);
	}
};

// Discarding sink: keeps the walker's bounds checks but throws each framed entry away, so the
// validate path stays allocation-free.
struct ShredManifestDiscardSink {
	void OnEntry(const ShredManifestEntry &) {
	}
};

// Parse a shred manifest from its raw tail bytes into `entries` (string_views into `data`).
// Returns the entry count; an empty tail is a value without a manifest. Throws on framing
// corruption (declared entries longer than the tail, or trailing bytes).
inline size_t ParseShredManifestBytes(const char *data, size_t size, std::vector<ShredManifestEntry> &entries) {
	entries.clear();
	ShredManifestCollectSink sink {entries};
	WalkShredManifestBytes(data, size, sink);
	return entries.size();
}

// Validate the framing of a shred-manifest tail without materializing its entries. Accepts exactly
// the same byte sequences as ParseShredManifestBytes; the discarding sink keeps the walk
// allocation-free (see WalkShredManifestBytes).
inline void ValidateShredManifestBytes(const char *data, size_t size) {
	ShredManifestDiscardSink sink;
	WalkShredManifestBytes(data, size, sink);
}

// Fingerprint an object's stored KEY slots (sorted order, length-prefixed) into a
// shape_hash. Path-agnostic: every object-emitting writer routes through this on
// the final KEY slots, so the stored hash is a pure function of the object's key
// set regardless of how the keys were produced.
inline uint64_t HashObjectKeySlots(const uint64_t *slots, size_t key_start, size_t child_count, const char *key_heap) {
	uint64_t h = HASH_SEED;
	for (size_t i = 0; i < child_count; i++) {
		auto payload = SlotPayload(slots[key_start + i]);
		h = HashKey(h, nonstd::string_view(key_heap + KeyOffset(payload), KeyLen(payload)));
	}
	return h;
}

inline uint64_t MakeContainerPayload(uint64_t container_id, uint64_t child_count) {
	return (container_id << CONTAINER_CHILD_COUNT_BITS) | (child_count & CONTAINER_CHILD_COUNT_MASK);
}

inline uint64_t ContainerId(uint64_t payload) {
	return payload >> CONTAINER_CHILD_COUNT_BITS;
}

inline uint64_t ContainerChildCount(uint64_t payload) {
	return payload & CONTAINER_CHILD_COUNT_MASK;
}

// i60 signed: the VAL_INT60 eligibility range. The value itself is stored as a
// full 64-bit two's-complement word in the `nums` stream (the slot is a pure
// tag), so the bound only decides the tag, not the stored width.
constexpr int64_t INT60_MIN = -(int64_t(1) << 59);
constexpr int64_t INT60_MAX = (int64_t(1) << 59) - 1;

inline bool FitsInt60(int64_t value) {
	return value >= INT60_MIN && value <= INT60_MAX;
}

// VAL_DEC60: value = mantissa / 10^scale, packed sign + scale + mantissa. The
// packed word is stored as this value's `nums` entry (top four bits zero); the
// slot is a pure tag.
//   bit 59      : sign (1 = negative mantissa)
//   bits 54..58 : scale  (0..22, 5 bits)
//   bits 0..53  : |mantissa| (< 2^53, 54-bit field)
// Lossless bounds (docs/jsono_format.md §VAL_DEC60): |mantissa| < 2^53 and
// scale <= 22, so both 10^scale and mantissa are exact as double and the
// division `mantissa / pow10[scale]` is correctly-rounded.
constexpr uint64_t DEC60_SCALE_MAX = 22;
constexpr uint64_t DEC60_MANTISSA_LIMIT = uint64_t(1) << 53;
constexpr uint64_t DEC60_MANTISSA_BITS = 54;
constexpr uint64_t DEC60_MANTISSA_MASK = (uint64_t(1) << DEC60_MANTISSA_BITS) - 1;
constexpr uint64_t DEC60_SCALE_SHIFT = 54;
constexpr uint64_t DEC60_SIGN_SHIFT = 59;

// Exact powers of ten as double, 10^0 .. 10^22 (all integers < 2^53 except the
// last two, which remain exactly representable — 10^22 is the largest exact one).
constexpr double DEC60_POW10[DEC60_SCALE_MAX + 1] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,
                                                     1e8,  1e9,  1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
                                                     1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

inline bool FitsDec60(uint64_t abs_mantissa, uint64_t scale) {
	return abs_mantissa < DEC60_MANTISSA_LIMIT && scale <= DEC60_SCALE_MAX;
}

inline uint64_t MakeDec60Payload(bool negative, uint64_t abs_mantissa, uint64_t scale) {
	return (uint64_t(negative) << DEC60_SIGN_SHIFT) | (scale << DEC60_SCALE_SHIFT) |
	       (abs_mantissa & DEC60_MANTISSA_MASK);
}

inline bool Dec60Negative(uint64_t payload) {
	return (payload >> DEC60_SIGN_SHIFT) & 1;
}

inline uint64_t Dec60Mantissa(uint64_t payload) {
	return payload & DEC60_MANTISSA_MASK;
}

inline uint64_t Dec60Scale(uint64_t payload) {
	return (payload >> DEC60_SCALE_SHIFT) & 0x1F;
}

// Reconstruct the double value strictly by division (never multiply by
// 10^-scale): mantissa and 10^scale are exact, IEEE division is
// correctly-rounded, so the result is bit-equal to parse("<text>").
inline double Dec60ToDouble(bool negative, uint64_t mantissa, uint64_t scale) {
	if (scale > DEC60_SCALE_MAX) {
		throw InvalidInputException("malformed JSONO: invalid DEC60 payload");
	}
	double value = double(mantissa);
	if (negative) {
		value = -value;
	}
	return value / DEC60_POW10[scale];
}

// Header (8 bytes) prepended to the slots BLOB.
constexpr size_t JSONO_HEADER_SIZE = 8;

// The byte between `magic` and `flags` held the blob format version until the byte axis collapsed
// into `body$N` (the field name versions the residual format whole, bytes included). It is reserved
// now: written 0 and ignored on every read, jsono_validate included — a body written before the
// collapse still carries its old version stamp there, and the documented rebuild-in-place recipe
// rewraps such bodies under the current name. Ignoring it keeps `flags` at its historical offset 5.
struct JsonoHeader {
	uint32_t magic;
	uint8_t reserved0;
	uint8_t flags;
	uint16_t reserved1;
};

static_assert(sizeof(JsonoHeader) == JSONO_HEADER_SIZE, "JsonoHeader must be exactly 8 bytes");

// View over a single JSONO row. The six borrowed blobs (slots, key_heap,
// string_heap, skips, lengths, nums) must stay alive for the view's lifetime. No
// allocations, no copies — slot access reads via aligned memcpy from the
// slots buffer; heap lookups return string_views into the appropriate heap.
class JsonoView {
public:
	// An empty view (no header, zero slots): the state a row reader leaves its out-param in
	// for an absent value. Every accessor on it fails the same bounds checks as a zero-length
	// blob, so it can never read.
	JsonoView() = default;

	JsonoView(const char *slots, size_t slots_size, const char *key_heap, size_t key_heap_size, const char *string_heap,
	          size_t string_heap_size, const char *skips, size_t skips_size, const char *lengths, size_t lengths_size,
	          const char *nums, size_t nums_size)
	    : slots_(reinterpret_cast<const uint8_t *>(slots)), slots_size_(slots_size),
	      key_heap_(reinterpret_cast<const uint8_t *>(key_heap)), key_heap_size_(key_heap_size),
	      string_heap_(reinterpret_cast<const uint8_t *>(string_heap)), string_heap_size_(string_heap_size),
	      skips_(reinterpret_cast<const uint8_t *>(skips)), skips_size_(skips_size),
	      lengths_(reinterpret_cast<const uint8_t *>(lengths)), lengths_size_(lengths_size),
	      nums_(reinterpret_cast<const uint8_t *>(nums)), nums_size_(nums_size) {
	}

	// Returns false only for an *absent* value: the slots blob is too short to even hold a
	// header (a NULL/empty jsono_slots field), which callers map to SQL NULL. A real jsono
	// value always has a header plus at least one slot, so any blob that has a header but is
	// unreadable — wrong magic, misaligned slots, or a metadata blob shorter than its declared
	// spans — is corruption or non-JSONO bytes and must fail loud, never silently read as SQL
	// NULL. The validate function recovers a boolean by catching these (see ValidateJsonoBlob);
	// read/extract paths let them propagate.
	bool ParseHeader() {
		if (slots_size_ < JSONO_HEADER_SIZE) {
			return false;
		}
		std::memcpy(&header_, slots_, JSONO_HEADER_SIZE);
		if (header_.magic != MAGIC) {
			throw InvalidInputException("not a JSONO value: header magic mismatch (the column holds non-JSONO bytes)");
		}
		auto slots_bytes = slots_size_ - JSONO_HEADER_SIZE;
		if (slots_bytes % sizeof(uint64_t) != 0) {
			throw InvalidInputException("malformed JSONO: slots blob is not a whole number of 8-byte slots");
		}
		if (lengths_size_ % sizeof(uint32_t) != 0) {
			throw InvalidInputException("malformed JSONO: lengths blob is not a whole number of 4-byte entries");
		}
		if (nums_size_ % sizeof(uint64_t) != 0) {
			throw InvalidInputException("malformed JSONO: nums blob is not a whole number of 8-byte entries");
		}
		manifest_offset_ = JsonoSkipsManifestOffset(skips_, skips_size_);
		if (skips_size_ >= sizeof(ContainerMetadataHeader)) {
			std::memcpy(&metadata_header_, skips_, sizeof(metadata_header_));
		} else {
			metadata_header_ = {};
		}
		slot_count_ = slots_bytes / sizeof(uint64_t);
		return true;
	}

	// Parse the shred manifest from the skips tail into `entries`. Returns the entry count
	// (zero for a plain value, whose skips blob ends at the checkpoints).
	size_t ReadShredManifest(std::vector<ShredManifestEntry> &entries) const {
		auto tail = ManifestTail();
		return ParseShredManifestBytes(tail.data(), tail.size(), entries);
	}

	// Raw bytes of the shred-manifest tail (empty for a value without one). The verification
	// layer (jsono_row_read.hpp) memoizes verdicts by these bytes: equal tails are the same
	// manifest, so a vector of same-spec rows verifies with one byte-compare per row.
	nonstd::string_view ManifestTail() const {
		return nonstd::string_view(reinterpret_cast<const char *>(skips_) + manifest_offset_,
		                           skips_size_ - manifest_offset_);
	}

	// True when this row's writer stripped at least one path out of the residual (cheap: a
	// single offset compare, no manifest parse).
	bool HasShredManifest() const {
		return manifest_offset_ < skips_size_;
	}

	uint8_t HeaderFlags() const {
		return header_.flags;
	}

	uint16_t HeaderReserved() const {
		return header_.reserved1;
	}

	const ContainerMetadataHeader &MetadataHeader() const {
		return metadata_header_;
	}

	JSONO_ALWAYS_INLINE uint64_t SlotAt(size_t i) const {
		if (i >= slot_count_) {
			ThrowMalformed("malformed JSONO: slot index out of bounds");
		}
		uint64_t v;
		std::memcpy(&v, slots_ + JSONO_HEADER_SIZE + i * sizeof(uint64_t), sizeof(v));
		return v;
	}

	// Lookup for a KEY slot's payload — reads into key_heap.
	JSONO_ALWAYS_INLINE nonstd::string_view KeyAt(uint64_t payload) const {
		return KeyHeapSlice(KeyOffset(payload), KeyLen(payload));
	}

	// Slice key_heap directly, for bulk copies of contiguous key-byte runs.
	JSONO_ALWAYS_INLINE nonstd::string_view KeyHeapSlice(uint64_t offset, uint64_t len) const {
		if (offset > key_heap_size_ || len > key_heap_size_ - offset) {
			ThrowMalformed("malformed JSONO: key heap reference out of bounds");
		}
		return nonstd::string_view(reinterpret_cast<const char *>(key_heap_) + offset, len);
	}

	// Slice the next `len` bytes of string_heap starting at `string_cursor`.
	// Caller is responsible for advancing the cursor; the view itself is
	// stateless w.r.t. position.
	JSONO_ALWAYS_INLINE nonstd::string_view StringAt(size_t string_cursor, size_t len) const {
		if (string_cursor > string_heap_size_ || len > string_heap_size_ - string_cursor) {
			ThrowMalformed("malformed JSONO: string heap reference out of bounds");
		}
		return nonstd::string_view(reinterpret_cast<const char *>(string_heap_) + string_cursor, len);
	}

	// Sparse span lookup over the sorted container-id index. False when the container
	// stores no span (a small object or an empty array — skipped by a linear walk).
	// The ids are strictly ascending, so ids[i] >= i: the entry for `container_id`, if
	// stored, sits at index <= container_id. Near-root containers (the ids key lookups
	// hit hottest — the row root is always id 0) are therefore found by a short downward
	// scan from min(container_id, count-1), bounded by SPAN_HINT_LIMIT steps; larger ids
	// fall back to the binary search.
	JSONO_ALWAYS_INLINE bool TryContainerSpan(uint64_t container_id, ContainerSpan &span) const {
		size_t count = metadata_header_.span_count;
		if (count == 0) {
			return false;
		}
		auto ids_start = skips_ + sizeof(ContainerMetadataHeader);
		size_t lo;
		if (container_id < SPAN_HINT_LIMIT) {
			lo = container_id < count ? size_t(container_id) : count - 1;
			uint32_t id;
			std::memcpy(&id, ids_start + lo * sizeof(uint32_t), sizeof(id));
			while (id > container_id) {
				if (lo == 0) {
					return false;
				}
				lo--;
				std::memcpy(&id, ids_start + lo * sizeof(uint32_t), sizeof(id));
			}
			if (id != container_id) {
				return false;
			}
		} else {
			lo = 0;
			size_t hi = count;
			while (lo < hi) {
				auto mid = lo + (hi - lo) / 2;
				uint32_t id;
				std::memcpy(&id, ids_start + mid * sizeof(uint32_t), sizeof(id));
				if (id < container_id) {
					lo = mid + 1;
				} else {
					hi = mid;
				}
			}
			if (lo >= count) {
				return false;
			}
			uint32_t id;
			std::memcpy(&id, ids_start + lo * sizeof(uint32_t), sizeof(id));
			if (id != container_id) {
				return false;
			}
		}
		auto offset = SpansOffset() + lo * sizeof(ContainerSpan);
		std::memcpy(&span, skips_ + offset, sizeof(span));
		return true;
	}

	// Span lookup for containers that must be spanned (non-empty arrays, objects with
	// child_count > OBJECT_CHECKPOINT_STRIDE): a missing span is corruption.
	JSONO_ALWAYS_INLINE ContainerSpan ContainerSpanAt(uint64_t container_id) const {
		ContainerSpan span;
		if (!TryContainerSpan(container_id, span)) {
			ThrowMalformed("malformed JSONO: container span missing");
		}
		return span;
	}

	uint32_t SpanIdAt(size_t index) const {
		if (index >= metadata_header_.span_count) {
			throw InvalidInputException("malformed JSONO: span id index out of bounds");
		}
		uint32_t id;
		std::memcpy(&id, skips_ + sizeof(ContainerMetadataHeader) + index * sizeof(uint32_t), sizeof(id));
		return id;
	}

	JSONO_ALWAYS_INLINE uint32_t LengthAt(size_t length_index) const {
		if (length_index >= LengthCount()) {
			ThrowMalformed("malformed JSONO: lengths stream index out of bounds");
		}
		uint32_t length;
		std::memcpy(&length, lengths_ + length_index * sizeof(uint32_t), sizeof(length));
		return length;
	}

	JSONO_ALWAYS_INLINE uint64_t NumAt(size_t num_index) const {
		if (num_index >= NumCount()) {
			ThrowMalformed("malformed JSONO: nums stream index out of bounds");
		}
		uint64_t value;
		std::memcpy(&value, nums_ + num_index * sizeof(uint64_t), sizeof(value));
		return value;
	}

	size_t LengthCount() const {
		return lengths_size_ / sizeof(uint32_t);
	}

	size_t NumCount() const {
		return nums_size_ / sizeof(uint64_t);
	}

	// Raw byte slices over the streams, for bulk copies of contiguous walk-order runs.
	const uint8_t *LengthsBytes(size_t length_index, size_t count) const {
		if (length_index > LengthCount() || count > LengthCount() - length_index) {
			throw InvalidInputException("malformed JSONO: lengths stream slice out of bounds");
		}
		return lengths_ + length_index * sizeof(uint32_t);
	}

	const uint8_t *NumsBytes(size_t num_index, size_t count) const {
		if (num_index > NumCount() || count > NumCount() - num_index) {
			throw InvalidInputException("malformed JSONO: nums stream slice out of bounds");
		}
		return nums_ + num_index * sizeof(uint64_t);
	}

	// Raw byte slices over the span / checkpoint record sections, for bulk copies of a
	// subtree's contiguous metadata ranges (a subtree's containers occupy a contiguous id
	// range, so its spans and checkpoints are contiguous record runs).
	const uint8_t *SpanRecordsBytes(size_t index, size_t count) const {
		if (index > size_t(metadata_header_.span_count) || count > size_t(metadata_header_.span_count) - index) {
			throw InvalidInputException("malformed JSONO: span record slice out of bounds");
		}
		return skips_ + SpansOffset() + index * sizeof(ContainerSpan);
	}

	const uint8_t *CheckpointRecordsBytes(size_t index, size_t count) const {
		if (index > size_t(metadata_header_.checkpoint_count) ||
		    count > size_t(metadata_header_.checkpoint_count) - index) {
			throw InvalidInputException("malformed JSONO: checkpoint record slice out of bounds");
		}
		return skips_ + CheckpointsOffset() + index * sizeof(ObjectCursorCheckpoint);
	}

	JSONO_ALWAYS_INLINE ObjectCursorCheckpoint ObjectCheckpointAt(uint32_t checkpoint_index) const {
		if (checkpoint_index >= metadata_header_.checkpoint_count) {
			ThrowMalformed("malformed JSONO: object cursor checkpoint index out of bounds");
		}
		auto offset = CheckpointsOffset() + size_t(checkpoint_index) * sizeof(ObjectCursorCheckpoint);
		ObjectCursorCheckpoint checkpoint;
		std::memcpy(&checkpoint, skips_ + offset, sizeof(checkpoint));
		return checkpoint;
	}

	ObjectCheckpointIndex ObjectCheckpointIndexAt(uint32_t checkpoint_index) const {
		if (checkpoint_index >= metadata_header_.checkpoint_index_count) {
			throw InvalidInputException("malformed JSONO: object checkpoint index out of bounds");
		}
		auto offset = CheckpointIndexOffset() + size_t(checkpoint_index) * sizeof(ObjectCheckpointIndex);
		ObjectCheckpointIndex index;
		std::memcpy(&index, skips_ + offset, sizeof(index));
		return index;
	}

	ObjectCheckpointIndex ObjectCheckpointIndexForContainer(uint32_t container_id) const {
		size_t lo = 0;
		size_t hi = metadata_header_.checkpoint_index_count;
		auto index_start = skips_ + CheckpointIndexOffset();
		while (lo < hi) {
			auto mid = lo + (hi - lo) / 2;
			ObjectCheckpointIndex index;
			std::memcpy(&index, index_start + mid * sizeof(ObjectCheckpointIndex), sizeof(index));
			if (index.container_id < container_id) {
				lo = mid + 1;
			} else {
				hi = mid;
			}
		}
		if (lo >= metadata_header_.checkpoint_index_count) {
			return ObjectCheckpointIndex {container_id, NO_OBJECT_CHECKPOINTS, 0, 0};
		}
		ObjectCheckpointIndex index;
		std::memcpy(&index, index_start + lo * sizeof(ObjectCheckpointIndex), sizeof(index));
		if (index.container_id != container_id) {
			return ObjectCheckpointIndex {container_id, NO_OBJECT_CHECKPOINTS, 0, 0};
		}
		return index;
	}

	size_t StringHeapSize() const {
		return string_heap_size_;
	}

	size_t SkipsSize() const {
		return skips_size_;
	}

	size_t Slots() const {
		return slot_count_;
	}

private:
	// Out-of-line throw for the always-inlined accessors: the hot path stays a
	// compare-and-load, the exception machinery lives here.
	[[noreturn]] JSONO_COLD static void ThrowMalformed(const char *message) {
		throw InvalidInputException("%s", message);
	}

	size_t SpansOffset() const {
		return sizeof(ContainerMetadataHeader) + size_t(metadata_header_.span_count) * sizeof(uint32_t);
	}

	size_t CheckpointIndexOffset() const {
		return SpansOffset() + size_t(metadata_header_.span_count) * sizeof(ContainerSpan);
	}

	size_t CheckpointsOffset() const {
		return CheckpointIndexOffset() +
		       size_t(metadata_header_.checkpoint_index_count) * sizeof(ObjectCheckpointIndex);
	}

	const uint8_t *slots_ = nullptr;
	size_t slots_size_ = 0;
	const uint8_t *key_heap_ = nullptr;
	size_t key_heap_size_ = 0;
	const uint8_t *string_heap_ = nullptr;
	size_t string_heap_size_ = 0;
	const uint8_t *skips_ = nullptr;
	size_t skips_size_ = 0;
	const uint8_t *lengths_ = nullptr;
	size_t lengths_size_ = 0;
	const uint8_t *nums_ = nullptr;
	size_t nums_size_ = 0;
	JsonoHeader header_ {};
	ContainerMetadataHeader metadata_header_ {};
	size_t slot_count_ = 0;
	size_t manifest_offset_ = 0;
};

// Render a manifest entry's type the way a human reads it: the type name for a scalar lane, the
// element struct for an object-array one. A subfield key is spelled through SQLIdentifier, the
// primitive LogicalType::ToString() spells a STRUCT field with, so this and jsono_layout_lanes answer
// with the same text for the same lane. Spelled
// raw, a key holding a comma or a space rendered as a DIFFERENT valid type — one subfield reported as
// two — which both misnames the lane in the narrowing errors below and breaks the round trip back
// into a shredding spec that jsono_shred_manifest promises.
inline std::string DescribeShredManifestEntry(const ShredManifestEntry &entry) {
	if (entry.subfields.empty()) {
		return std::string(entry.type);
	}
	std::string described = "STRUCT(";
	bool first = true;
	WalkShredManifestSubfields(entry.subfields, [&](nonstd::string_view key, uint8_t code) {
		if (!first) {
			described += ", ";
		}
		first = false;
		described += SQLIdentifier(std::string(key));
		described += ' ';
		described += std::string(ShredManifestCompactTypeName(code));
	});
	described += ")[]";
	return described;
}

inline std::vector<uint32_t> BuildShredSignatureOrder(const std::vector<JsonoShredSignature> &shred_signatures) {
	std::vector<uint32_t> order(shred_signatures.size());
	for (uint32_t i = 0; i < order.size(); i++) {
		order[i] = i;
	}
	std::sort(order.begin(), order.end(), [&](uint32_t left, uint32_t right) {
		auto &left_path = shred_signatures[left].path;
		auto &right_path = shred_signatures[right].path;
		return CompareJsonoKeys(nonstd::string_view(left_path.data(), left_path.size()),
		                        nonstd::string_view(right_path.data(), right_path.size())) < 0;
	});
	return order;
}

// A manifest entry whose lane the reading type carries under another scalar type: DuckDB converted the lane after
// the row was written. `lane` indexes the reading type's signatures; the entry's views point into the manifest bytes
// it was parsed from.
struct JsonoRetypedLane {
	uint32_t lane;
	ShredManifestEntry entry;
};

// Verify a row's parsed shred-manifest entries against the shreds the reading type actually carries, given as (path,
// type-string) pairs. The manifest lists the paths stripped out of this residual at write time, so every entry needs
// a lane of its path. A missing lane, or an object-array lane missing a subfield the row stripped, means a raw struct
// cast narrowed the value: the original cannot be reproduced and the read fails loud. A lane of another kind — a
// scalar lane where the row wrote an array, or the reverse — fails the same way. Extra lanes and extra element
// subfields are fine (a widening cast NULL-fills them; readers fall back to the residual).
//
// A lane of the same kind under another scalar type — the whole lane, a scalar-array element, or an object-array
// subfield — is a conversion the row's value may survive. With `retyped` set, its entry is appended there, and the
// reader restores the written value (jsono_lane_recover.hpp). Without it the read fails loud. Callers go through the
// row-read layer (jsono_row_read.hpp), which parses and memoizes the entries.
[[noreturn]] inline void ThrowShredManifestEntryRetyped(const ShredManifestEntry &entry) {
	throw InvalidInputException(
	    "JSONO: row was shredded with shred '%s %s' but the column carries it as a different type; "
	    "the shred value was converted by a raw struct cast and the original cannot be reproduced",
	    JsonoManifestPathAddress(entry.path).c_str(), DescribeShredManifestEntry(entry).c_str());
}

// Whether a manifest entry names its lane as the shred carries it: true for the same type, false for a conversion
// DuckDB applied after the write (same kind of lane, another type). A lane of another kind fails.
inline bool VerifyShredManifestEntry(const ShredManifestEntry &entry, const JsonoShredSignature &shred) {
	bool same_kind;
	bool same_type;
	if (entry.subfields.empty()) {
		auto carried = nonstd::string_view(shred.type.data(), shred.type.size());
		same_type = entry.type == carried;
		auto is_list = [](nonstd::string_view type) {
			return type.size() > 2 && type.substr(type.size() - 2) == "[]";
		};
		same_kind = shred.subfields.empty() && is_list(entry.type) == is_list(carried);
	} else {
		// An object-array lane matches when every subfield the row STRIPPED is still carried under its name. A
		// subfield the reading type carries beyond them is a widening — `read_parquet(union_by_name := true)`
		// unions the element structs of two files and NULL-fills the difference — and a NULL subfield means
		// exactly "not in the lane", which is where every reader already falls back to the residual skeleton. A
		// subfield MISSING here is the real narrowing the manifest exists to catch; one carried under another
		// type is a conversion.
		same_kind = !shred.subfields.empty();
		same_type = same_kind;
		WalkShredManifestSubfields(entry.subfields, [&](nonstd::string_view key, uint8_t code) {
			if (!same_kind) {
				return;
			}
			auto type_name = ShredManifestCompactTypeName(code);
			const std::pair<std::string, std::string> *carried = nullptr;
			for (auto &subfield : shred.subfields) {
				if (key == nonstd::string_view(subfield.first.data(), subfield.first.size())) {
					carried = &subfield;
					break;
				}
			}
			if (!carried) {
				same_kind = false;
				return;
			}
			same_type = same_type && type_name == nonstd::string_view(carried->second.data(), carried->second.size());
		});
	}
	if (same_kind) {
		return same_type;
	}
	ThrowShredManifestEntryRetyped(entry);
}

inline void VerifyShredManifestEntries(const std::vector<ShredManifestEntry> &manifest,
                                       const std::vector<JsonoShredSignature> &shred_signatures,
                                       const std::vector<uint32_t> &signature_order,
                                       std::vector<JsonoRetypedLane> *retyped = nullptr) {
	for (auto &entry : manifest) {
		auto position = std::lower_bound(
		    signature_order.begin(), signature_order.end(), entry.path, [&](uint32_t index, nonstd::string_view path) {
			    auto &candidate = shred_signatures[index].path;
			    return CompareJsonoKeys(nonstd::string_view(candidate.data(), candidate.size()), path) < 0;
		    });
		const JsonoShredSignature *shred = nullptr;
		if (position != signature_order.end()) {
			auto &candidate = shred_signatures[*position];
			if (entry.path == nonstd::string_view(candidate.path.data(), candidate.path.size())) {
				shred = &candidate;
			}
		}
		if (!shred) {
			throw InvalidInputException(
			    "JSONO: row was shredded with shred '%s %s' but the column no longer carries that shred; the value "
			    "was narrowed by a raw struct cast and cannot be read losslessly. Reshred through "
			    "jsono(value, shredding := '{...}') (the extension optimizer does this automatically)",
			    JsonoManifestPathAddress(entry.path).c_str(), DescribeShredManifestEntry(entry).c_str());
		}
		if (!VerifyShredManifestEntry(entry, *shred)) {
			if (!retyped) {
				ThrowShredManifestEntryRetyped(entry);
			}
			retyped->push_back(JsonoRetypedLane {uint32_t(shred - shred_signatures.data()), entry});
		}
	}
}

} // namespace jsono

} // namespace duckdb
