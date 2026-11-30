#include "jsono.hpp"
#include "jsono_extension.hpp"
#include "jsono_number.hpp"
#include "jsono_reader.hpp"
#include "jsono_reconstruct.hpp"
#include "jsono_render.hpp"
#include "jsono_row_read.hpp"
#include "jsono_yyjson_memory.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/string_vector.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/main/extension/extension_loader.hpp"

#include "string_view.hpp"

#include <string>

namespace duckdb {

namespace {

using namespace jsono;

//===--------------------------------------------------------------------===//
// Reader: slots blob → JSON text (round-trip) via the shared render engine
// (jsono_render.hpp). Spec-driven extraction (jsono_transform) walks JsonoView
// directly without the intermediate string.
//===--------------------------------------------------------------------===//

void WriteJsonoAsJson(const Vector &input, idx_t count, Vector &result, ConvertedJSONHolder &holder) {
	// `input` is plain JSONO, which never writes a shred manifest: any manifest entry here is
	// the trace of a raw struct cast that dropped the shreds, and the serialization would
	// silently omit the stripped values — the reader fails loud instead.
	JsonoRowReader row_reader;
	row_reader.Init(input);

	result.SetVectorType(VectorType::FLAT_VECTOR);
	auto result_data = FlatVector::GetDataMutable<string_t>(result);

	std::string buf;

	JsonoView reader;
	for (idx_t i = 0; i < count; i++) {
		JsonoBlobRow blob;
		if (row_reader.Read(i, blob, reader) != JsonoRowState::Value) {
			FlatVector::SetNull(result, i, true);
			continue;
		}
		buf.clear();
		JsonoCursor cursor;
		AppendJsonValueText(reader, cursor, holder, buf, 0);

		result_data[i] = StringVector::AddString(result, buf.data(), buf.size());
	}

	if (input.GetVectorType() == VectorType::CONSTANT_VECTOR && count > 0) {
		result.SetVectorType(VectorType::CONSTANT_VECTOR);
	}
}

void JsonoToJsonExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	ConvertedJSONHolder holder(JsonoYyjsonAllocator(state));
	WriteJsonoAsJson(args.data[0], args.size(), result, holder);
}

// A cast has no context of its own: its holder lives in the cast's local state, from the context when
// there is one and from the default allocator otherwise, as DuckDB's JSON casts keep their allocator
// (JSONFunctionLocalState::InitCastLocalState).
struct JsonoToJsonCastLocalState : public FunctionLocalState {
	explicit JsonoToJsonCastLocalState(Allocator &allocator) : holder(allocator) {
	}

	ConvertedJSONHolder holder;

	static unique_ptr<FunctionLocalState> Init(CastLocalStateParameters &parameters) {
		return make_uniq<JsonoToJsonCastLocalState>(JsonoYyjsonAllocator(parameters.context));
	}
};

bool JsonoCastToJson(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	auto &lstate = parameters.local_state->Cast<JsonoToJsonCastLocalState>();
	WriteJsonoAsJson(source, count, result, lstate.holder);
	return true;
}

// Cast a shredded JSONO value to its JSON text: reconstruct the plain document first, then serialize
// (same output as the optimizer's jsono_overlay + JsonoCastToJson path). Without this, a shredded
// struct->VARCHAR would fall to the default struct text and leak the physical field names.
bool JsonoShreddedToVarcharCast(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	auto &lstate = parameters.local_state->Cast<JsonoToJsonCastLocalState>();
	JsonoWriteReconstructed(source, count, result, [&](const Vector &plain, idx_t plain_count, Vector &text) {
		WriteJsonoAsJson(plain, plain_count, text, lstate.holder);
	});
	return true;
}

// Wildcard STRUCT(any)->VARCHAR bind: any JSONO value serializes to JSON text — shredded values
// reconstruct first, plain values serialize the six BLOBs directly. Both branches are handled here,
// so correctness no longer depends on the exact plain-JSONO->VARCHAR entry resolving before this
// wildcard. A genuinely non-JSONO struct declines (a null-function BoundCastInfo) and falls through
// to the default struct->VARCHAR text cast — byte-identical to stock DuckDB. IsJsonoType is true for
// shredded too, so the shredded branch must be checked first. There is no equivalent for ->JSON:
// core json owns STRUCT(any)->JSON and the cast registry keeps the first registration, so shredded
// ::JSON / to_json stay the optimizer's job.
//
// A foreign revision is refused HERE, not only in the plan walk: the CSV writer (and through it
// EXPORT DATABASE, whose default format is CSV) resolves this cast from the registry at execution
// time, with no expression in the plan for the walk to see. Without the refusal, `COPY … TO … (FORMAT
// CSV)` fell through to the default struct text and wrote an unrecoverable dump of the raw blobs
// without an error — a "backup" of exactly the data being refused elsewhere — while
// `value::VARCHAR` on the same value threw.
BoundCastInfo JsonoStructToVarcharCastBind(BindCastInput &input, const LogicalType &source, const LogicalType &target) {
	(void)input;
	(void)target;
	JsonoRejectForeignLayout(source, "cast to VARCHAR");
	if (IsShreddedJsonoType(source)) {
		return BoundCastInfo(JsonoShreddedToVarcharCast, nullptr, JsonoToJsonCastLocalState::Init);
	}
	if (IsJsonoType(source)) {
		return BoundCastInfo(JsonoCastToJson, nullptr, JsonoToJsonCastLocalState::Init);
	}
	return BoundCastInfo(nullptr);
}

} // namespace

void RegisterJsonoToJson(ExtensionLoader &loader) {
	auto jsono_type = JsonoType();
	{
		ScalarFunction f("to_json", {jsono_type}, LogicalType::JSON(), JsonoToJsonExecute);
		f.SetFallible();
		loader.RegisterFunction(f);
	}
	// json_quote is a core json alias of to_json, so a plain JSONO value must serialize to the logical
	// document, not fall to core json's json_quote(ANY) which would dump the raw six-BLOB layout struct.
	// (Shredded json_quote stays the optimizer's job — its type is not jsono_type, so this never matches.)
	{
		ScalarFunction f("json_quote", {jsono_type}, LogicalType::JSON(), JsonoToJsonExecute);
		f.SetFallible();
		loader.RegisterFunction(f);
	}
	for (auto &target : {LogicalType::JSON(), LogicalType(LogicalType::VARCHAR)}) {
		loader.RegisterCastFunction(jsono_type, target,
		                            BoundCastInfo(JsonoCastToJson, nullptr, JsonoToJsonCastLocalState::Init), -1);
	}
	// Bind-correct shredded->VARCHAR (declines for non-jsono structs). Explicit-only (-1): struct is
	// not implicitly castable to VARCHAR, and this entry must not make it so.
	loader.RegisterCastFunction(LogicalType::STRUCT({{"any", LogicalType::ANY}}), LogicalType::VARCHAR,
	                            JsonoStructToVarcharCastBind, -1);
}

} // namespace duckdb
