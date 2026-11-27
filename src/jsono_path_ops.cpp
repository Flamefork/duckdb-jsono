#include "jsono.hpp"
#include "jsono_extension.hpp"
#include "jsono_extract.hpp"
#include "jsono_locate.hpp"
#include "jsono_path.hpp"
#include "jsono_path_function.hpp"
#include "jsono_reader.hpp"
#include "jsono_row_read.hpp"
#include "jsono_scalar_write.hpp"
#include "jsono_writer.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/list_vector.hpp"
#include "duckdb/common/vector/string_vector.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/function.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include "string_view.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace duckdb {

namespace {

using namespace jsono;

void AppendListString(Vector &result, idx_t &length, const char *data, size_t size) {
	auto child_row = ListVector::GetListSize(result) + length;
	EnsureListCapacity(result, child_row + 1);
	auto &child = ListVector::GetEntry(result);
	FlatVector::GetDataMutable<string_t>(child)[child_row] = StringVector::AddString(child, data, size);
	length++;
}

unique_ptr<FunctionData> JsonoPathBind(ClientContext &context, vector<unique_ptr<Expression>> &arguments,
                                       const char *function_name) {
	return BindJsonoSinglePath(context, *arguments[1], function_name, JsonoPathDialect::StrictJsonPath);
}

unique_ptr<FunctionData> JsonoPathOnlyBind(BindScalarFunctionInput &input) {
	auto &context = input.GetClientContext();
	auto &bound_function = input.GetBoundFunction();
	auto &arguments = input.GetArguments();
	return JsonoPathBind(context, arguments, bound_function.GetName().c_str());
}

const vector<PathStep> *PathStepsFromState(ExpressionState &state, idx_t column_count) {
	if (column_count < 2) {
		return nullptr;
	}
	auto &func_expr = state.expr.Cast<BoundFunctionExpression>();
	return &func_expr.BindInfo()->Cast<JsonoSinglePathBindData>().path.steps;
}

// The type name of the value at `cursor`; an empty name when there is no value there.
nonstd::string_view JsonoTypeName(const JsonoView &view, JsonoCursor cursor) {
	if (cursor.pos >= view.Slots()) {
		return {};
	}
	auto slot_tag = SlotTag(view.SlotAt(cursor.pos));
	if (slot_tag == tag::OBJ_START) {
		return JSONO_OBJECT_TYPE_NAME;
	}
	if (slot_tag == tag::ARR_START) {
		return JSONO_ARRAY_TYPE_NAME;
	}
	auto scalar = DecodeScalarAt(view, cursor);
	return JsonoScalarTypeName(scalar.kind);
}

struct JsonoTypePolicy {
	Vector &result;
	string_t *result_data;

	void Null(idx_t row) {
		FlatVector::SetNull(result, row, true);
	}

	void Found(JsonoRowReader &reader, const JsonoView &view, const vector<PathStep> *steps, const JsonoCursor &cursor,
	           idx_t row) {
		(void)reader;
		(void)steps;
		auto type_name = JsonoTypeName(view, cursor);
		if (type_name.empty()) {
			FlatVector::SetNull(result, row, true);
		} else {
			result_data[row] = StringVector::AddString(result, type_name.data(), type_name.size());
		}
	}
};

struct JsonoLaneTypePolicy : JsonoTypePolicy {
	JsonoScalarPrimitive primitive;

	JsonoLaneTypePolicy(Vector &result, string_t *result_data, JsonoScalarPrimitive primitive)
	    : JsonoTypePolicy {result, result_data}, primitive(primitive) {
	}

	void Lane(const UnifiedVectorFormat &lane_values, idx_t idx, idx_t row, JsonoScalarPrimitive written,
	          const JsonoLaneValuePlace &place) {
		auto type_name = WrittenLaneTypeName(written, primitive, lane_values, idx, place);
		result_data[row] = StringVector::AddString(result, type_name.data(), type_name.size());
	}
};

struct JsonoArrayLengthPolicy {
	Vector &result;
	int64_t *result_data;
	const vector<PathStep> &root_steps;

	void Null(idx_t row) {
		FlatVector::SetNull(result, row, true);
	}

	void Found(JsonoRowReader &reader, const JsonoView &view, const vector<PathStep> *steps, const JsonoCursor &cursor,
	           idx_t row) {
		if (SlotTag(view.SlotAt(cursor.pos)) != tag::ARR_START) {
			FlatVector::SetNull(result, row, true);
			return;
		}
		reader.CheckContainerRead(view, steps ? *steps : root_steps);
		result_data[row] = CountArrayElements(view, cursor);
	}
};

struct JsonoKeysPolicy {
	Vector &result;
	const vector<PathStep> &root_steps;

	void Null(idx_t row) {
		SetListRowNull(result, row);
	}

	void Found(JsonoRowReader &reader, const JsonoView &view, const vector<PathStep> *steps, const JsonoCursor &cursor,
	           idx_t row) {
		if (SlotTag(view.SlotAt(cursor.pos)) != tag::OBJ_START) {
			SetListRowNull(result, row);
			return;
		}
		reader.CheckContainerRead(view, steps ? *steps : root_steps);
		auto layout = ReadObjectLayout(view, cursor.pos);
		auto start = ListVector::GetListSize(result);
		idx_t length = 0;
		for (size_t i = 0; i < layout.key_count; i++) {
			auto key_slot = view.SlotAt(layout.key_start + i);
			if (SlotTag(key_slot) != tag::KEY) {
				throw InvalidInputException("malformed JSONO: object key slot expected");
			}
			auto key = view.KeyAt(SlotPayload(key_slot));
			AppendListString(result, length, key.data(), key.size());
		}
		FinishListRow(result, row, start, length);
	}
};

// jsono_type applies no found-value check: the type tag is invariant under stripping (shred paths
// are object-key chains, so containers stay containers and a found scalar was never stripped), and
// the optimizer's whole-document rewrite legitimately reads a manifested residual's root. A path
// miss covered by the manifest still fails loud (the silent NULL would be the data loss).
void JsonoTypeExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto count = args.size();
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<JsonoSinglePathLocalState>();
	JsonoRowReader reader;
	reader.InitPointRead(args.data[0], count);
	auto steps = PathStepsFromState(state, args.ColumnCount());
	result.SetVectorType(VectorType::FLAT_VECTOR);
	auto result_data = FlatVector::GetDataMutable<string_t>(result);
	JsonoTypePolicy policy {result, result_data};
	JsonoPointReadRows(reader, count, steps, lstate.locate_state, policy);
}

void JsonoInternalLaneTypeExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &expr = state.expr.Cast<BoundFunctionExpression>();
	auto &bind_data = expr.BindInfo()->Cast<JsonoLaneReadBindData>();
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<JsonoSinglePathLocalState>();
	auto count = args.size();
	JsonoRowReader reader;
	reader.InitPointRead(args.data[0], count);
	UnifiedVectorFormat lane_values;
	args.data[1].ToUnifiedFormat(count, lane_values);
	UnifiedVectorFormat markers;
	args.data[2].ToUnifiedFormat(count, markers);
	result.SetVectorType(VectorType::FLAT_VECTOR);
	auto result_data = FlatVector::GetDataMutable<string_t>(result);
	JsonoLaneTypePolicy policy(result, result_data,
	                           JsonoScalarPrimitiveFromType(args.data[1].GetType(), "jsono lane type"));
	JsonoLanePointReadRows(reader, count, bind_data.path.steps, bind_data.lane, bind_data.layout_hash, lane_values,
	                       markers, lstate.locate_state, policy);
}

// jsono_keys lists a whole found object, so a manifest leaf strictly inside it (or a covered
// path miss) fails loud — the key list would silently omit the stripped key. The optimizer's
// introspect rewrite only feeds the residual a path that holds no shred beneath it, so a hit
// here is always a narrowed row.
void JsonoKeysExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto count = args.size();
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<JsonoSinglePathLocalState>();
	JsonoRowReader reader;
	reader.InitPointRead(args.data[0], count);
	auto steps = PathStepsFromState(state, args.ColumnCount());
	result.SetVectorType(VectorType::FLAT_VECTOR);
	ListVector::SetListSize(result, 0);

	const vector<PathStep> root_steps;
	JsonoKeysPolicy policy {result, root_steps};
	JsonoPointReadRows(reader, count, steps, lstate.locate_state, policy);
}

// jsono_array_length reports the element count of a found array. Like jsono_keys it reads a whole
// container, so a manifest leaf strictly inside the array (or a covered path miss) fails loud via
// CheckContainerRead — the count would silently drop the stripped element. A non-array found value
// (object, scalar, JSON null) yields SQL NULL, matching jsono_type/jsono_keys' path-miss convention
// rather than core json_array_length, which returns 0 for non-arrays.
void JsonoArrayLengthExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto count = args.size();
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<JsonoSinglePathLocalState>();
	JsonoRowReader reader;
	reader.InitPointRead(args.data[0], count);
	auto steps = PathStepsFromState(state, args.ColumnCount());
	result.SetVectorType(VectorType::FLAT_VECTOR);
	auto result_data = FlatVector::GetDataMutable<int64_t>(result);

	const vector<PathStep> root_steps;
	JsonoArrayLengthPolicy policy {result, result_data, root_steps};
	JsonoPointReadRows(reader, count, steps, lstate.locate_state, policy);
}

} // namespace

ScalarFunction JsonoInternalLaneTypeFunction(const LogicalType &lane_type) {
	ScalarFunction fun("__jsono_internal_lane_type", {JsonoType(), lane_type, LogicalType::BIGINT},
	                   LogicalType::VARCHAR, JsonoInternalLaneTypeExecute, nullptr, nullptr,
	                   JsonoSinglePathLocalState::Init);
	fun.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	fun.SetFallible();
	return fun;
}

// jsono_type/jsono_keys carry a per-expression RankCache in their local state, so the constructed
// ScalarFunction must register JsonoSinglePathLocalState::Init in its init_local_state slot.
ScalarFunction MakePathOpFunction(vector<LogicalType> arguments, LogicalType return_type, scalar_function_t function,
                                  bind_scalar_function_t bind) {
	ScalarFunction fun(std::move(arguments), std::move(return_type), std::move(function), bind, nullptr,
	                   JsonoSinglePathLocalState::Init);
	// arg0 is ANY: a shredded value resolves to plain JSONO (the binder inserts the lossless
	// reconstruct cast) and a non-JSONO argument is rejected loudly.
	fun.SetResolveTypesCallback(JsonoResolveJsonoArg0Types<true>);
	fun.SetFallible();
	return fun;
}

void RegisterJsonoPathOps(ExtensionLoader &loader) {
	{
		ScalarFunctionSet set("jsono_type");
		set.AddFunction(MakePathOpFunction({LogicalType::ANY}, LogicalType::VARCHAR, JsonoTypeExecute, nullptr));
		set.AddFunction(MakePathOpFunction({LogicalType::ANY, LogicalType::VARCHAR}, LogicalType::VARCHAR,
		                                   JsonoTypeExecute, JsonoPathOnlyBind));
		loader.RegisterFunction(set);
	}
	{
		ScalarFunctionSet set("jsono_keys");
		set.AddFunction(
		    MakePathOpFunction({LogicalType::ANY}, LogicalType::LIST(LogicalType::VARCHAR), JsonoKeysExecute, nullptr));
		set.AddFunction(MakePathOpFunction({LogicalType::ANY, LogicalType::VARCHAR},
		                                   LogicalType::LIST(LogicalType::VARCHAR), JsonoKeysExecute,
		                                   JsonoPathOnlyBind));
		loader.RegisterFunction(set);
	}
	{
		ScalarFunctionSet set("jsono_array_length");
		set.AddFunction(MakePathOpFunction({LogicalType::ANY}, LogicalType::BIGINT, JsonoArrayLengthExecute, nullptr));
		set.AddFunction(MakePathOpFunction({LogicalType::ANY, LogicalType::VARCHAR}, LogicalType::BIGINT,
		                                   JsonoArrayLengthExecute, JsonoPathOnlyBind));
		loader.RegisterFunction(set);
	}
}

} // namespace duckdb
