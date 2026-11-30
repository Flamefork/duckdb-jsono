#include "jsono.hpp"
#include "jsono_dom.hpp"
#include "jsono_extension.hpp"
#include "jsono_from_variant.hpp"
#include "jsono_writer.hpp"

#include "duckdb/common/operator/cast_operators.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/types/variant_iterator.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

namespace duckdb {

namespace jsono {

static void HandleJsonoInputError(const string &message, JsonoBodyWriter &writer, idx_t row, bool null_on_error,
                                  CastParameters *parameters) {
	if (!null_on_error) {
		if (parameters) {
			HandleCastError::AssignError(message, *parameters);
		} else {
			throw InvalidInputException(message);
		}
	}
	writer.SetRowNull(row);
}

bool JsonoRowErrorBecomesNull(bool null_on_error, CastParameters *parameters) {
	return null_on_error || (parameters && parameters->error_message);
}

void HandleJsonoEmitError(const InvalidInputException &ex, JsonoBodyWriter &writer, idx_t row, bool null_on_error,
                          CastParameters *parameters) {
	if (!JsonoRowErrorBecomesNull(null_on_error, parameters)) {
		throw;
	}
	HandleJsonoInputError(ex.what(), writer, row, null_on_error, parameters);
}

} // namespace jsono

namespace {

using namespace jsono;
using namespace jsono_dom;

// Per-thread state for jsono. Lifting the parser arena, direct-writer
// state, and shape cache out of the per-chunk stack means heap capacities
// stabilise after one chunk and the shape cache survives across chunks for
// the duration of the query — the whole point of the cache. The arena takes
// its memory from the buffer pool, as DuckDB's JSON functions do
// (JSONFunctionLocalState); a cast without a context takes the default
// allocator, as theirs does.
struct JsonoParseLocalState : public FunctionLocalState {
	explicit JsonoParseLocalState(Allocator &allocator) : parser(allocator) {
	}

	JSONAllocator parser;
	DomDirectState dom;

	static unique_ptr<FunctionLocalState> Init(ExpressionState &state, const BoundFunctionExpression &expr,
	                                           FunctionData *bind_data) {
		(void)expr;
		(void)bind_data;
		return make_uniq<JsonoParseLocalState>(JsonoYyjsonAllocator(state));
	}

	static unique_ptr<FunctionLocalState> InitCast(CastLocalStateParameters &parameters) {
		return make_uniq<JsonoParseLocalState>(JsonoYyjsonAllocator(parameters.context));
	}
};

bool ParseJsonoVector(Vector &input, idx_t count, Vector &result, JsonoParseLocalState &lstate, bool null_on_error,
                      CastParameters *parameters = nullptr) {
	UnifiedVectorFormat input_fmt;
	input.ToUnifiedFormat(input_fmt);
	auto inputs = UnifiedVectorFormat::GetData<string_t>(input_fmt);

	JsonoBodyWriter writer;
	writer.Init(result);

	auto &dom = lstate.dom;
	auto &parser = lstate.parser;
	bool all_converted = true;

	for (idx_t i = 0; i < count; i++) {
		auto idx = input_fmt.sel->get_index(i);
		if (!input_fmt.validity.RowIsValid(idx)) {
			writer.SetRowNull(i);
			continue;
		}
		auto input = inputs[idx];
		if (input.GetSize() == 0) {
			all_converted = false;
			HandleJsonoInputError("jsono: input is empty", writer, i, null_on_error, parameters);
			continue;
		}

		yyjson_read_err err;
		auto doc = ReadJsonoDoc(input, parser, err);
		if (!doc) {
			all_converted = false;
			auto message = StringUtil::Format("jsono: invalid JSON - %s", err.msg);
			HandleJsonoInputError(message, writer, i, null_on_error, parameters);
			continue;
		}

		try {
			EmitDomRowDirect(yyjson_doc_get_root(doc), dom, writer, i);
		} catch (const InvalidInputException &ex) {
			HandleJsonoEmitError(ex, writer, i, null_on_error, parameters);
			all_converted = false;
		}
	}

	if (input.GetVectorType() == VectorType::CONSTANT_VECTOR && count > 0) {
		result.SetVectorType(VectorType::CONSTANT_VECTOR);
	}
	return all_converted;
}

void JsonoParseExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<JsonoParseLocalState>();
	ParseJsonoVector(args.data[0], args.size(), result, lstate, false);
}

void JsonoTryParseExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<JsonoParseLocalState>();
	ParseJsonoVector(args.data[0], args.size(), result, lstate, true);
}

bool JsonoCastToJsono(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	if (!parameters.local_state) {
		throw InternalException("JSONO cast missing local state");
	}
	auto &lstate = parameters.local_state->Cast<JsonoParseLocalState>();
	return ParseJsonoVector(source, count, result, lstate, false, &parameters);
}

// The VARIANT entry of jsono(), try_jsono() and the cast to JSONO: each VARIANT becomes the document its JSON
// (`v::json`) holds, built straight from the VARIANT (ADR 0007). A SQL NULL VARIANT is SQL NULL, as its JSON is; a
// present row whose root is VARIANT_NULL is the document `null`, as its JSON is.
bool BuildJsonoFromVariantVector(const Vector &input, idx_t count, Vector &result, bool null_on_error,
                                 CastParameters *parameters = nullptr) {
	VectorIterator<VectorVariantType> variants(input);
	JsonoBodyWriter writer;
	writer.Init(result);
	JsonoBuilder builder;
	bool all_converted = true;
	for (idx_t i = 0; i < count; i++) {
		auto root = variants[i];
		if (root.IsNull()) {
			writer.SetRowNull(i);
			continue;
		}
		builder.Reset();
		try {
			EmitVariantValue(root, builder);
			writer.WriteRow(i, builder);
		} catch (const InvalidInputException &ex) {
			HandleJsonoEmitError(ex, writer, i, null_on_error, parameters);
			all_converted = false;
		}
	}
	return all_converted;
}

void JsonoFromVariantExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	(void)state;
	BuildJsonoFromVariantVector(args.data[0], args.size(), result, false);
}

void JsonoTryFromVariantExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	(void)state;
	BuildJsonoFromVariantVector(args.data[0], args.size(), result, true);
}

bool JsonoCastVariantToJsono(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	return BuildJsonoFromVariantVector(source, count, result, false, &parameters);
}

} // namespace

void JsonoParseTextVector(Vector &source, idx_t count, Vector &result, Allocator &allocator) {
	JsonoParseLocalState lstate(allocator);
	ParseJsonoVector(source, count, result, lstate, false);
}

void RegisterJsonoParse(ExtensionLoader &loader) {
	auto jsono_type = JsonoType();
	{
		ScalarFunctionSet set("jsono");
		ScalarFunction text_parse({LogicalType::VARCHAR}, jsono_type, JsonoParseExecute, nullptr, nullptr,
		                          JsonoParseLocalState::Init);
		text_parse.SetFallible();
		set.AddFunction(text_parse);
		ScalarFunction from_variant({LogicalType::VARIANT()}, jsono_type, JsonoFromVariantExecute);
		from_variant.SetFallible();
		set.AddFunction(from_variant);
		loader.RegisterFunction(set);
	}
	{
		ScalarFunctionSet set("try_jsono");
		ScalarFunction text_parse({LogicalType::VARCHAR}, jsono_type, JsonoTryParseExecute, nullptr, nullptr,
		                          JsonoParseLocalState::Init);
		set.AddFunction(text_parse);
		set.AddFunction(ScalarFunction({LogicalType::VARIANT()}, jsono_type, JsonoTryFromVariantExecute));
		loader.RegisterFunction(set);
	}
	{
		BoundCastInfo to_jsono(JsonoCastToJsono, nullptr, JsonoParseLocalState::InitCast);
		loader.RegisterCastFunction(LogicalType::VARCHAR, jsono_type, to_jsono.Copy(), -1);
		loader.RegisterCastFunction(LogicalType::JSON(), jsono_type, std::move(to_jsono), -1);
		// Ahead of DuckDB's own VARIANT -> STRUCT, which would read the document as a record of the JSONO layout. A
		// container cast takes its children's casts from this registry, so a VARIANT at a JSONO place at any depth of a
		// container cast goes here too.
		loader.RegisterCastFunction(LogicalType::VARIANT(), jsono_type, BoundCastInfo(JsonoCastVariantToJsono), -1);
	}
}

} // namespace duckdb
