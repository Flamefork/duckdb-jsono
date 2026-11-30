#include "jsono.hpp"
#include "jsono_extension.hpp"
#include "jsono_locate.hpp"
#include "jsono_number.hpp"
#include "jsono_reader.hpp"
#include "jsono_reconstruct.hpp"
#include "jsono_render.hpp"
#include "jsono_row_read.hpp"

#include "duckdb/common/operator/cast_operators.hpp"
#include "duckdb/common/type_visitor.hpp"
#include "duckdb/common/types/variant/variant_builder.hpp"
#include "duckdb/function/cast/bound_cast_data.hpp"
#include "duckdb/function/cast/cast_function_set.hpp"
#include "duckdb/main/extension/extension_loader.hpp"

#include <cstring>

namespace duckdb {

namespace {

using namespace jsono;

// A scalar of the document in the shape of the node VariantBuilder::EmitPrimitiveNode reads, so a string goes
// into the blob straight from the jsono heap. Only BOOL_TRUE, BOOL_FALSE, VARCHAR, UINT64, INT64 and DOUBLE are
// emitted through it.
struct JsonoVariantPrimitive {
	uint8_t bytes[16] = {};
	string_t text;

	template <class T>
	static JsonoVariantPrimitive Of(T value) {
		static_assert(sizeof(T) <= sizeof(bytes), "fixed-width VARIANT payload");
		JsonoVariantPrimitive primitive;
		std::memcpy(primitive.bytes, &value, sizeof(T));
		return primitive;
	}

	template <class T>
	T GetData() const {
		static_assert(sizeof(T) <= sizeof(bytes), "fixed-width VARIANT payload");
		T value;
		std::memcpy(&value, bytes, sizeof(T));
		return value;
	}
	string_t GetString() const {
		return text;
	}
	VariantDecimalProperties GetDecimalProperties() const {
		throw InternalException("jsono emits no DECIMAL into a VARIANT");
	}
};

// A number becomes what core json's JSON -> VARIANT makes of the text to_json writes for it
// (duckdb/function/cast/variant/json_to_variant.hpp): yyjson reads a non-negative integer as UINT64, a negative one
// as INT64 and everything else as DOUBLE; an integer beyond 64 bits and a real beyond double come back raw and go
// through TryCast to DOUBLE (1e400 -> inf). jsono stores an integer by value, so its text `-0` is written `0`.
// Number text outside the JSON grammar and a non-finite binary double come only from a damaged blob; to_json would
// write them as text core json refuses, so they are refused here as jsono_validate refuses them.
void EmitJsonoScalar(const JsonoScalar &scalar, VariantBuilder &builder) {
	switch (scalar.kind) {
	case JsonoScalarKind::Null:
		builder.EmitNull();
		return;
	case JsonoScalarKind::Bool:
		builder.EmitPrimitiveNode(JsonoVariantPrimitive(),
		                          scalar.bool_value ? VariantLogicalType::BOOL_TRUE : VariantLogicalType::BOOL_FALSE);
		return;
	case JsonoScalarKind::String: {
		JsonoVariantPrimitive primitive;
		primitive.text = string_t(scalar.text.data(), uint32_t(scalar.text.size()));
		builder.EmitPrimitiveNode(primitive, VariantLogicalType::VARCHAR);
		return;
	}
	case JsonoScalarKind::Int64:
		if (scalar.int_value < 0) {
			builder.EmitPrimitiveNode(JsonoVariantPrimitive::Of(scalar.int_value), VariantLogicalType::INT64);
		} else {
			builder.EmitPrimitiveNode(JsonoVariantPrimitive::Of(uint64_t(scalar.int_value)),
			                          VariantLogicalType::UINT64);
		}
		return;
	case JsonoScalarKind::UInt64:
		builder.EmitPrimitiveNode(JsonoVariantPrimitive::Of(scalar.uint_value), VariantLogicalType::UINT64);
		return;
	case JsonoScalarKind::Dec60:
		builder.EmitPrimitiveNode(
		    JsonoVariantPrimitive::Of(Dec60ToDouble(scalar.dec_negative, scalar.dec_mantissa, scalar.dec_scale)),
		    VariantLogicalType::DOUBLE);
		return;
	case JsonoScalarKind::NumberText: {
		RequireValidNumberText(scalar.text);
		double value;
		if (!TryCast::Operation<string_t, double>(string_t(scalar.text.data(), uint32_t(scalar.text.size())), value,
		                                          true)) {
			throw InternalException("JSON number text does not cast to DOUBLE");
		}
		builder.EmitPrimitiveNode(JsonoVariantPrimitive::Of(value), VariantLogicalType::DOUBLE);
		return;
	}
	case JsonoScalarKind::Double:
		RequireFiniteDouble(scalar.double_value);
		builder.EmitPrimitiveNode(JsonoVariantPrimitive::Of(scalar.double_value), VariantLogicalType::DOUBLE);
		return;
	}
	throw InternalException("unknown JSONO scalar kind");
}

// Not a WalkJsonoValue sink: VariantBuilder reserves a container's block of children before the first child, so it
// needs the child count up front, and a jsono array stores none — CountArrayElements counts them by skipping.
void EmitJsonoValue(const JsonoView &view, JsonoCursor &cursor, VariantBuilder &builder, size_t depth) {
	if (depth > JSONO_MAX_NESTING_DEPTH) {
		throw InvalidInputException("JSONO nesting depth exceeds maximum of %llu",
		                            (unsigned long long)JSONO_MAX_NESTING_DEPTH);
	}
	switch (SlotTag(view.SlotAt(cursor.pos))) {
	case tag::OBJ_START: {
		optional_idx block;
		WalkJsonoObjectMembers(
		    view, cursor,
		    [&](size_t key_count) { block = builder.BeginContainer(VariantLogicalType::OBJECT, key_count); },
		    [&](nonstd::string_view key, size_t index) {
			    // jsono keeps an object's keys sorted and unique, the order VariantBuilder expects.
			    builder.AssignObjectChild(block.GetIndex(), index, string_t(key.data(), uint32_t(key.size())));
			    EmitJsonoValue(view, cursor, builder, depth + 1);
		    });
		return;
	}
	case tag::ARR_START: {
		auto element_count = CountArrayElements(view, cursor, depth + 1);
		auto end_pos = ReadArrayEndPos(view, cursor.pos);
		cursor.pos++;
		builder.EmitArray(idx_t(element_count), [&](idx_t) { EmitJsonoValue(view, cursor, builder, depth + 1); });
		cursor.pos = end_pos + 1;
		return;
	}
	default:
		EmitJsonoScalar(DecodeScalarAt(view, cursor), builder);
		return;
	}
}

// Where the VARIANT of a document lands. DuckDB's casts to VARIANT, core json's included, make a null at the root
// SQL NULL, and a null below it VARIANT_NULL.
enum class JsonoVariantPlace { Root, Nested };

template <JsonoVariantPlace PLACE>
struct JsonoVariantSource {
	JsonoRowReader row_reader;
	JsonoView view;

	bool Emit(idx_t row, VariantBuilder &builder) {
		JsonoBlobRow blob;
		if (row_reader.Read(row, blob, view) != JsonoRowState::Value) {
			return true;
		}
		JsonoCursor cursor;
		if (PLACE == JsonoVariantPlace::Root && SlotTag(view.SlotAt(cursor.pos)) == tag::VAL_NULL) {
			return true;
		}
		EmitJsonoValue(view, cursor, builder, 0);
		return false;
	}
};

template <JsonoVariantPlace PLACE>
void WriteJsonoAsVariant(const Vector &plain, idx_t count, Vector &result) {
	JsonoVariantSource<PLACE> source;
	source.row_reader.Init(plain);
	BuildVariant(source, count, result);
	if (plain.GetVectorType() == VectorType::CONSTANT_VECTOR && count > 0) {
		result.SetVectorType(VectorType::CONSTANT_VECTOR);
	}
}

template <JsonoVariantPlace PLACE>
bool JsonoCastToVariant(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	(void)parameters;
	WriteJsonoAsVariant<PLACE>(source, count, result);
	return true;
}

template <JsonoVariantPlace PLACE>
bool JsonoShreddedToVariantCast(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	(void)parameters;
	JsonoWriteReconstructed(source, count, result, WriteJsonoAsVariant<PLACE>);
	return true;
}

// The cast of a JSONO value itself, or a null-function BoundCastInfo for any other type.
template <JsonoVariantPlace PLACE>
BoundCastInfo JsonoValueToVariantCast(const LogicalType &source) {
	if (IsShreddedJsonoType(source)) {
		return BoundCastInfo(JsonoShreddedToVariantCast<PLACE>);
	}
	if (IsJsonoType(source)) {
		return BoundCastInfo(JsonoCastToVariant<PLACE>);
	}
	return BoundCastInfo(nullptr);
}

BoundCastInfo JsonoNestedToVariantCastBind(BindCastInput &input, const LogicalType &source, const LogicalType &target) {
	(void)input;
	(void)target;
	return JsonoValueToVariantCast<JsonoVariantPlace::Nested>(source);
}

// A MAP to the list of its entries, STRUCT(key, value), each cast on its own: the list cast over the same layout.
BoundCastInfo JsonoMapToEntriesCastBind(BindCastInput &input, const LogicalType &source, const LogicalType &target) {
	return BoundCastInfo(ListCast::ListToListCast, ListBoundCastData::BindListToListCast(input, source, target),
	                     ListBoundCastData::InitListLocalState);
}

// A value holding JSONO below its root goes in two casts. DuckDB's container -> VARIANT cast converts the children
// itself and never asks the registry, so a JSONO child would be written as its physical layout. First the value
// goes to its own type with VARIANT at each JSONO place: DuckDB's container casts take each child's cast from the
// cast set they are bound against, here one that holds only the cast of a JSONO value below the root, where a JSON
// null is VARIANT_NULL, and the cast of a MAP to its entries. Then DuckDB casts that to VARIANT and copies each
// VARIANT child. A MAP goes as the list of its entries, which DuckDB writes to VARIANT just as the MAP itself: two
// JSONO keys can become equal VARIANTs (`1.50` and `1.5` both DOUBLE 1.5) and would break a MAP of VARIANT keys,
// while JSON keys with the same documents stay distinct text.
struct JsonoContainerToVariantData : public BoundCastData {
	JsonoContainerToVariantData(LogicalType documents_type_p, BoundCastInfo to_documents_p, BoundCastInfo to_variant_p)
	    : documents_type(std::move(documents_type_p)), to_documents(std::move(to_documents_p)),
	      to_variant(std::move(to_variant_p)) {
	}

	LogicalType documents_type;
	BoundCastInfo to_documents;
	BoundCastInfo to_variant;

	unique_ptr<BoundCastData> Copy() const override {
		return make_uniq<JsonoContainerToVariantData>(documents_type, to_documents.Copy(), to_variant.Copy());
	}
};

struct JsonoContainerToVariantState : public FunctionLocalState {
	unique_ptr<FunctionLocalState> to_documents;
	unique_ptr<FunctionLocalState> to_variant;

	static unique_ptr<FunctionLocalState> Init(CastLocalStateParameters &parameters) {
		auto &data = parameters.cast_data->Cast<JsonoContainerToVariantData>();
		auto state = make_uniq<JsonoContainerToVariantState>();
		if (data.to_documents.HasInitLocalState()) {
			CastLocalStateParameters child(parameters, data.to_documents.GetCastData());
			state->to_documents = data.to_documents.InitLocalState(child);
		}
		if (data.to_variant.HasInitLocalState()) {
			CastLocalStateParameters child(parameters, data.to_variant.GetCastData());
			state->to_variant = data.to_variant.InitLocalState(child);
		}
		return std::move(state);
	}
};

bool JsonoContainerToVariantCast(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	auto &data = parameters.cast_data->Cast<JsonoContainerToVariantData>();
	auto &state = parameters.local_state->Cast<JsonoContainerToVariantState>();
	Vector documents(data.documents_type, count);
	FlatVector::SetSize(documents, count);
	CastParameters to_documents(parameters, data.to_documents.GetCastData(), state.to_documents);
	// Under TRY_CAST a value the first cast fails on is NULL in `documents`; the second cast still writes every row.
	auto all_converted = data.to_documents.Cast(source, documents, count, to_documents);
	CastParameters to_variant(parameters, data.to_variant.GetCastData(), state.to_variant);
	return data.to_variant.Cast(documents, result, count, to_variant) && all_converted;
}

// Any JSONO value, plain or shredded, becomes the VARIANT of its document, at the root or anywhere below it. A value
// without JSONO declines (a null-function BoundCastInfo) and falls through to DuckDB's own cast. A foreign revision
// is refused as the VARCHAR cast refuses it (JsonoStructToVarcharCastBind), at any depth: below the root DuckDB
// would write its raw layout.
BoundCastInfo JsonoToVariantCastBind(BindCastInput &input, const LogicalType &source, const LogicalType &target) {
	JsonoRejectForeignLayout(source, "cast to VARIANT");
	auto value_cast = JsonoValueToVariantCast<JsonoVariantPlace::Root>(source);
	if (value_cast.HasFunction()) {
		return value_cast;
	}
	bool holds_jsono = false;
	auto documents_type = TypeVisitor::VisitReplace(source, [&](const LogicalType &place) {
		JsonoRejectForeignLayout(place, "cast to VARIANT");
		JsonoLayoutType layout;
		if (TryParseJsonoLayoutType(place, layout)) {
			holds_jsono = true;
			return LogicalType::VARIANT();
		}
		return place.id() == LogicalTypeId::MAP ? LogicalType::LIST(ListType::GetChildType(place)) : place;
	});
	if (!holds_jsono) {
		return BoundCastInfo(nullptr);
	}
	CastFunctionSet nested_casts;
	nested_casts.RegisterCastFunction(JsonoType(), LogicalType::VARIANT(), JsonoNestedToVariantCastBind, -1);
	nested_casts.RegisterCastFunction(LogicalType::STRUCT({{"any", LogicalType::ANY}}), LogicalType::VARIANT(),
	                                  JsonoNestedToVariantCastBind, -1);
	nested_casts.RegisterCastFunction(LogicalType::MAP(LogicalType::ANY, LogicalType::ANY),
	                                  LogicalType::LIST(LogicalType::ANY), JsonoMapToEntriesCastBind, -1);
	BindCastInput nested_input(nested_casts, nullptr, input.context);
	nested_input.query_location = input.query_location;
	auto to_documents = nested_input.GetCastFunction(source, documents_type);
	auto to_variant = input.GetCastFunction(documents_type, target);
	BoundCastInfo result(
	    JsonoContainerToVariantCast,
	    make_uniq<JsonoContainerToVariantData>(documents_type, std::move(to_documents), std::move(to_variant)),
	    JsonoContainerToVariantState::Init);
	result.SetStability(nested_input.stability);
	return result;
}

} // namespace

void RegisterJsonoToVariant(ExtensionLoader &loader) {
	// The plain type needs its own entry: the cast map matches an exact source type before the STRUCT(any) wildcard,
	// and the plain type's entries for JSON and VARCHAR would hide it. Explicit-only (-1): no container has an
	// implicit cast to VARIANT, and these entries must not give one.
	for (auto &source :
	     {JsonoType(), LogicalType::STRUCT({{"any", LogicalType::ANY}}), LogicalType::TUPLE({LogicalType::ANY}),
	      LogicalType::UNION({{"any", LogicalType::ANY}}), LogicalType::LIST(LogicalType::ANY),
	      LogicalType::ARRAY(LogicalType::ANY, optional_idx()), LogicalType::MAP(LogicalType::ANY, LogicalType::ANY)}) {
		loader.RegisterCastFunction(source, LogicalType::VARIANT(), JsonoToVariantCastBind, -1);
	}
}

} // namespace duckdb
