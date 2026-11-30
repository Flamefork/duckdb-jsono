#include "jsono.hpp"
#include "jsono_copy.hpp"
#include "jsono_dom.hpp"
#include "jsono_extension.hpp"
#include "jsono_from_variant.hpp"
#include "jsono_number.hpp"
#include "jsono_reader.hpp"
#include "jsono_reconstruct.hpp"
#include "jsono_row_read.hpp"
#include "jsono_shred.hpp"
#include "jsono_struct_constructor.hpp"
#include "jsono_writer.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/types/variant_iterator.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/list_vector.hpp"
#include "duckdb/common/vector/map_vector.hpp"
#include "duckdb/common/vector/string_vector.hpp"
#include "duckdb/common/vector/struct_vector.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/function/cast/cast_function_set.hpp"
#include "duckdb/function/function.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include "string_view.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {

namespace {

using namespace jsono;
using namespace jsono_dom;

enum class StructValueStrategy : uint8_t {
	Null,
	Int,
	Double,
	String,
	// A string the emit renders itself through DefaultCast, because the cast set's own cast is
	// session-dependent (TIMESTAMP_TZ under ICU) and a document is storage, not a render.
	StringDefaultCast,
	RawJson,
	Bool,
	Jsono,
	List,
	Struct,
	Map,
	NumberText,
	Decimal,
	// A subtree: the document of the VARIANT, as a JSON field is the document of its text (ADR 0007).
	Variant
};

// A strategy that emits a single scalar slot — true for the leaf scalars, false for the composite
// and deferred-render strategies. Shared by the list-child primitive check and the flat-scalar
// object gate.
bool IsPrimitiveConstructorStrategy(StructValueStrategy strategy) {
	switch (strategy) {
	case StructValueStrategy::Null:
	case StructValueStrategy::Int:
	case StructValueStrategy::Double:
	case StructValueStrategy::String:
	case StructValueStrategy::StringDefaultCast:
	case StructValueStrategy::Bool:
		return true;
	case StructValueStrategy::RawJson:
	case StructValueStrategy::Jsono:
	case StructValueStrategy::List:
	case StructValueStrategy::Struct:
	case StructValueStrategy::Map:
	case StructValueStrategy::NumberText:
	case StructValueStrategy::Decimal:
	case StructValueStrategy::Variant:
		return false;
	}
	return false;
}

struct JsonoStructPlan {
	StructValueStrategy strategy = StructValueStrategy::Null;
	LogicalType bound_type = LogicalType::SQLNULL;
	vector<string> field_names;
	vector<uint32_t> field_perm;
	vector<char> key_heap;
	vector<uint64_t> key_slots;
	uint64_t shape_hash = 0; // fingerprint of the sorted key set, constant per plan
	vector<uint64_t> string_object_slot_template;
	vector<JsonoStructPlan> children;
	idx_t key_cache_index = DConstants::INVALID_INDEX;
	// A MAP's scratch slot in JsonoStructLocalState::map_key_pool: the number of MAPs above it.
	idx_t map_level = 0;
	// Whether a value of this plan can hold an embedded JSONO value.
	bool holds_jsono = false;
	// Set when a field name exceeds the key limits: no row can store this object, so emitting one rejects it.
	string key_rejection;
	bool flat_scalar_object = false;
	bool string_object = false;
	bool primitive_list = false;
	bool one_list_flat_scalar_object = false;
};

struct JsonoStructShredPlan {
	idx_t shred = DConstants::INVALID_INDEX;
	vector<JsonoStructShredPlan> children;
};

struct JsonoStructBindData : public FunctionData {
	JsonoStructPlan plan;
	// When non-empty, the constructor shreds these typed fields into shred columns
	// (result is a shredded JSONO struct).
	vector<std::pair<string, LogicalType>> shreds;
	// One-pass shredded write (ExecuteStructConstructorShredded): shred values copy straight
	// from the typed input children and the residual emits non-shred fields plus array
	// skeletons, so the full plain value is never materialized. Eligible when every shred
	// name is a literal top-level key or an auto-generated nested path. `shred_fields`
	// maps each shred to its input child route. The recursive plan is populated only for
	// nested routes; top-level-only inputs retain the flat residual plan and writer.
	bool one_pass_shred = false;
	bool nested_shreds = false;
	vector<vector<idx_t>> shred_fields;
	JsonoStructShredPlan shred_plan;
	JsonoStructPlan nested_residual_plan;
	vector<idx_t> residual_fields;
	JsonoStructPlan residual_plan;
	// Derived from `shreds` (not part of Equals): the compiled write set — the one-pass writers emit
	// each row's manifest from its model, and the non-one-pass path shreds whole plain values through
	// it — plus the all-lanes-stripped manifest the hot row shares. Building it decodes every lane
	// name, so it is a bind fact.
	ShredWriteSet write;
	string hot_manifest;

	explicit JsonoStructBindData(JsonoStructPlan plan_p) : plan(std::move(plan_p)) {
	}

	unique_ptr<FunctionData> Copy() const override {
		// Copy every member, by copy-construction rather than by listing them: a copy that lost its
		// shreds would take the plain path yet still allocate the shredded return type, leaving the
		// shred children uninitialized, and a copy that lost the derived write tables would emit an
		// empty manifest. A hand-written list makes a new member's absence silent; this makes it
		// impossible.
		return make_uniq<JsonoStructBindData>(*this);
	}

	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<JsonoStructBindData>();
		return plan.bound_type == other.plan.bound_type && shreds == other.shreds;
	}
};

struct JsonoStructCastData : public BoundCastData {
	JsonoStructPlan plan;
	unique_ptr<BoundCastInfo> source_cast;

	JsonoStructCastData(JsonoStructPlan plan_p, unique_ptr<BoundCastInfo> source_cast_p)
	    : plan(std::move(plan_p)), source_cast(std::move(source_cast_p)) {
	}

	unique_ptr<BoundCastData> Copy() const override {
		return make_uniq<JsonoStructCastData>(plan,
		                                      source_cast ? make_uniq<BoundCastInfo>(source_cast->Copy()) : nullptr);
	}
};

struct JsonoShredPatchNode {
	idx_t shred = DConstants::INVALID_INDEX;
	vector<pair<string, JsonoShredPatchNode>> children;

	JsonoShredPatchNode &Child(const string &key) {
		for (auto &child : children) {
			if (child.first == key) {
				return child.second;
			}
		}
		children.emplace_back(key, JsonoShredPatchNode {});
		return children.back().second;
	}
};

struct JsonoShredPatchBindData : public FunctionData {
	LogicalType input_type;
	LogicalType patch_type;
	JsonoShredPatchNode root;
	JsonoStructPlan plan;
	unique_ptr<BoundCastInfo> patch_cast;

	JsonoShredPatchBindData(LogicalType input_type_p, LogicalType patch_type_p, JsonoShredPatchNode root_p,
	                        JsonoStructPlan plan_p, unique_ptr<BoundCastInfo> patch_cast_p)
	    : input_type(std::move(input_type_p)), patch_type(std::move(patch_type_p)), root(std::move(root_p)),
	      plan(std::move(plan_p)), patch_cast(std::move(patch_cast_p)) {
	}

	unique_ptr<FunctionData> Copy() const override {
		return make_uniq<JsonoShredPatchBindData>(input_type, patch_type, root, plan,
		                                          patch_cast ? make_uniq<BoundCastInfo>(patch_cast->Copy()) : nullptr);
	}

	bool Equals(const FunctionData &other_p) const override {
		return input_type == other_p.Cast<JsonoShredPatchBindData>().input_type;
	}
};

struct JsonoStructLocalState : public FunctionLocalState {
	// Parses a JSON-typed field; memory as in JsonoParseLocalState.
	explicit JsonoStructLocalState(Allocator &allocator) : parser(allocator) {
	}

	JSONAllocator parser;
	DomJsonoBuilder builder;
	unique_ptr<FunctionLocalState> source_cast_state;
	// Verifies the shred manifest of embedded plain JSONO values (StructValueStrategy::Jsono):
	// the subtree re-emit drops the manifest, so a narrowed value must fail loud here instead
	// of laundering the loss. Plain values carry no shreds, so the signature set is empty.
	jsono::ShredManifestVerifier embedded_jsono_verifier;
	// Key-sort scratch for MAP emit, one entry per nesting level (a map value may be a map), so
	// the sort allocates only on the first row that reaches each level. Reached strictly by index,
	// never by a reference held across the recursive emit: growing the pool moves its elements.
	vector<vector<std::pair<nonstd::string_view, idx_t>>> map_key_pool;

	static unique_ptr<FunctionLocalState> Init(ExpressionState &state, const BoundFunctionExpression &expr,
	                                           FunctionData *bind_data) {
		(void)expr;
		(void)bind_data;
		return make_uniq<JsonoStructLocalState>(JsonoYyjsonAllocator(state));
	}

	static unique_ptr<FunctionLocalState> InitCast(CastLocalStateParameters &parameters) {
		auto state = make_uniq<JsonoStructLocalState>(JsonoYyjsonAllocator(parameters.context));
		if (parameters.cast_data) {
			auto &cast_data = parameters.cast_data->Cast<JsonoStructCastData>();
			if (cast_data.source_cast && cast_data.source_cast->HasInitLocalState()) {
				CastLocalStateParameters child_parameters(parameters, cast_data.source_cast->GetCastData());
				state->source_cast_state = cast_data.source_cast->InitLocalState(child_parameters);
			}
		}
		return std::move(state);
	}

	static unique_ptr<FunctionLocalState> InitShredPatch(ExpressionState &state, const BoundFunctionExpression &expr,
	                                                     FunctionData *bind_data) {
		(void)expr;
		auto result = make_uniq<JsonoStructLocalState>(JsonoYyjsonAllocator(state));
		auto &patch_data = bind_data->Cast<JsonoShredPatchBindData>();
		if (patch_data.patch_cast && patch_data.patch_cast->HasInitLocalState()) {
			CastLocalStateParameters parameters(state.GetContext(), patch_data.patch_cast->GetCastData());
			result->source_cast_state = patch_data.patch_cast->InitLocalState(parameters);
		}
		return std::move(result);
	}
};

struct JsonoStructVectorData {
	const JsonoStructPlan *plan = nullptr;
	UnifiedVectorFormat fmt;
	const int64_t *int_data = nullptr;
	const double *double_data = nullptr;
	const string_t *string_data = nullptr;
	const bool *bool_data = nullptr;
	const list_entry_t *list_entries = nullptr;
	JsonoVectorData jsono_data;
	// Reads a Variant child as it comes, a SHREDDED_VECTOR included. Held indirectly: its row cursors point into it,
	// and `children` moves its elements.
	unique_ptr<VectorIterator<VectorVariantType>> variants;
	// The DefaultCast render of a StringDefaultCast child (string_data points into it, so it must
	// outlive the emit). Held indirectly: `children` moves its elements, and fmt/string_data keep
	// pointing at the Vector's own buffers only if the Vector itself does not move.
	unique_ptr<Vector> rendered;
	vector<JsonoStructVectorData> children;
};

bool IsJsonType(const LogicalType &type) {
	return type.id() == LogicalTypeId::VARCHAR && type.HasAlias() && type.GetAlias() == LogicalType::JSON_TYPE_NAME;
}

JsonoStructPlan BuildStructConstructorPlan(const LogicalType &source_type, const char *function_name,
                                           idx_t map_level = 0) {
	JsonoStructPlan plan;

	switch (source_type.id()) {
	case LogicalTypeId::UNKNOWN:
		throw ParameterNotResolvedException();
	case LogicalTypeId::SQLNULL:
		plan.strategy = StructValueStrategy::Null;
		plan.bound_type = LogicalType::SQLNULL;
		return plan;
	case LogicalTypeId::BOOLEAN:
		plan.strategy = StructValueStrategy::Bool;
		plan.bound_type = LogicalType::BOOLEAN;
		return plan;
	case LogicalTypeId::TINYINT:
	case LogicalTypeId::SMALLINT:
	case LogicalTypeId::INTEGER:
	case LogicalTypeId::BIGINT:
	case LogicalTypeId::UTINYINT:
	case LogicalTypeId::USMALLINT:
	case LogicalTypeId::UINTEGER:
		// These all fit INT64 losslessly; UBIGINT does not and takes the NumberText path.
		plan.strategy = StructValueStrategy::Int;
		plan.bound_type = LogicalType::BIGINT;
		return plan;
	case LogicalTypeId::FLOAT:
	case LogicalTypeId::DOUBLE:
		plan.strategy = StructValueStrategy::Double;
		plan.bound_type = LogicalType::DOUBLE;
		return plan;
	case LogicalTypeId::HUGEINT:
	case LogicalTypeId::UHUGEINT:
	case LogicalTypeId::UBIGINT:
	case LogicalTypeId::BIGNUM:
		// Integers past INT64 don't round-trip through BIGINT. Cast to text and reuse the
		// parse-path classifier (INT60/INT64/UINT64/NUMBER) so construction matches jsono('...').
		plan.strategy = StructValueStrategy::NumberText;
		plan.bound_type = LogicalType::VARCHAR;
		return plan;
	case LogicalTypeId::DATE:
	case LogicalTypeId::TIME:
	case LogicalTypeId::TIME_NS:
	case LogicalTypeId::TIME_TZ:
	case LogicalTypeId::TIMESTAMP:
	case LogicalTypeId::TIMESTAMP_SEC:
	case LogicalTypeId::TIMESTAMP_MS:
	case LogicalTypeId::TIMESTAMP_NS:
	case LogicalTypeId::UUID:
	case LogicalTypeId::ENUM:
	case LogicalTypeId::INTERVAL:
	case LogicalTypeId::BLOB:
	case LogicalTypeId::BIT:
		// Types JSON has no native representation for render as strings, through the same VARCHAR
		// cast core to_json renders through, so the emitted JSON string is byte-identical to core's.
		// TIMESTAMP_TZ is not in this list: its cast is session-dependent, see below.
		plan.strategy = StructValueStrategy::String;
		plan.bound_type = LogicalType::VARCHAR;
		return plan;
	case LogicalTypeId::TIMESTAMP_TZ:
		// The document is storage, not a render: the same instant must produce the same bytes in every
		// session. ICU overrides TIMESTAMP_TZ -> VARCHAR in the cast set with a session-TimeZone render,
		// so the plan keeps the native type and the emit renders through DefaultCast — the cast set core
		// to_json renders through (json_create.cpp), which is UTC-fixed. Hence parity with core holds
		// under any session TimeZone, and the lane text (and its Parquet min/max) stays deterministic.
		plan.strategy = StructValueStrategy::StringDefaultCast;
		plan.bound_type = LogicalType::TIMESTAMP_TZ;
		return plan;
	case LogicalTypeId::DECIMAL:
		// Keep the native (mantissa, scale) and emit VAL_DEC60 straight from it (no VARCHAR
		// round-trip); the rare out-of-range value falls back to the same exact text.
		plan.strategy = StructValueStrategy::Decimal;
		plan.bound_type = source_type;
		return plan;
	case LogicalTypeId::VARIANT:
		plan.strategy = StructValueStrategy::Variant;
		plan.bound_type = LogicalType::VARIANT();
		return plan;
	case LogicalTypeId::VARCHAR:
		plan.strategy = IsJsonType(source_type) ? StructValueStrategy::RawJson : StructValueStrategy::String;
		plan.bound_type = IsJsonType(source_type) ? LogicalType::JSON() : LogicalType::VARCHAR;
		return plan;
	case LogicalTypeId::STRUCT: {
		// A shredded value is the same document with some paths lifted into lanes, so it embeds as a
		// document too: bind it to the plain layout and let the argument cast (JsonoShreddedReconstructCast)
		// overlay the lanes back. Without this it falls through to the generic struct walk, which reads the
		// layout as data and emits the six body blobs as the document.
		if (IsJsonoType(source_type) || IsShreddedJsonoType(source_type)) {
			plan.strategy = StructValueStrategy::Jsono;
			plan.holds_jsono = true;
			plan.bound_type = JsonoType();
			return plan;
		}
		plan.strategy = StructValueStrategy::Struct;
		// The format requires unique sorted object keys (readers binary-search, rank-cache and
		// shape_hash on that invariant). An unnamed struct would emit every field under the
		// duplicate key "", so reject it here, where both the constructor and the cast bind.
		if (StructType::IsUnnamed(source_type)) {
			throw BinderException("%s: unnamed STRUCT (row(...)) has no field names to use as object keys; "
			                      "use named fields like {'k': ...}",
			                      function_name);
		}
		auto &children = StructType::GetChildTypes(source_type);
		child_list_t<LogicalType> bound_children;
		plan.children.reserve(children.size());
		plan.field_names.reserve(children.size());
		plan.field_perm.reserve(children.size());
		plan.flat_scalar_object = true;
		plan.string_object = true;
		plan.one_list_flat_scalar_object = children.size() <= OBJECT_CHECKPOINT_STRIDE;
		idx_t list_flat_scalar_object_count = 0;
		for (idx_t i = 0; i < children.size(); i++) {
			auto child_plan = BuildStructConstructorPlan(children[i].second, function_name, map_level);
			plan.holds_jsono |= child_plan.holds_jsono;
			switch (child_plan.strategy) {
			case StructValueStrategy::Null:
			case StructValueStrategy::Int:
			case StructValueStrategy::Double:
			case StructValueStrategy::String:
			case StructValueStrategy::StringDefaultCast:
			case StructValueStrategy::Bool:
				break;
			default:
				plan.flat_scalar_object = false;
				break;
			}
			if (child_plan.strategy != StructValueStrategy::String) {
				plan.string_object = false;
			}
			if (child_plan.strategy == StructValueStrategy::List &&
			    child_plan.children[0].strategy == StructValueStrategy::Struct &&
			    child_plan.children[0].flat_scalar_object &&
			    child_plan.children[0].field_perm.size() <= OBJECT_CHECKPOINT_STRIDE) {
				list_flat_scalar_object_count++;
			} else if (!IsPrimitiveConstructorStrategy(child_plan.strategy)) {
				plan.one_list_flat_scalar_object = false;
			}
			bound_children.emplace_back(children[i].first, child_plan.bound_type);
			plan.field_names.push_back(children[i].first.GetIdentifierName());
			plan.field_perm.push_back(uint32_t(i));
			plan.children.push_back(std::move(child_plan));
		}
		if (list_flat_scalar_object_count != 1) {
			plan.one_list_flat_scalar_object = false;
		}
		std::sort(plan.field_perm.begin(), plan.field_perm.end(),
		          [&](uint32_t left, uint32_t right) { return plan.field_names[left] < plan.field_names[right]; });
		// Duplicate names are unreachable from SQL (DuckDB's binder rejects them in every struct
		// constructor), but type-level duplicates would corrupt the unique-key invariant, so fail
		// loud rather than silently dropping a field the caller passed.
		for (idx_t i = 1; i < plan.field_perm.size(); i++) {
			if (plan.field_names[plan.field_perm[i - 1]] == plan.field_names[plan.field_perm[i]]) {
				throw BinderException("%s: duplicate STRUCT field name '%s'", function_name,
				                      plan.field_names[plan.field_perm[i]]);
			}
		}
		for (auto field_idx : plan.field_perm) {
			auto &field_name = plan.field_names[field_idx];
			auto offset = plan.key_heap.size();
			try {
				plan.key_slots.push_back(MakeCheckedKeySlot(uint64_t(offset), uint64_t(field_name.size())));
			} catch (const JsonoRejectedValueException &ex) {
				plan.key_rejection = ex.what();
				// Only the generic object emitter checks the rejection.
				plan.flat_scalar_object = false;
				plan.string_object = false;
				plan.one_list_flat_scalar_object = false;
				break;
			}
			plan.key_heap.insert(plan.key_heap.end(), field_name.begin(), field_name.end());
		}
		plan.shape_hash = HashObjectKeySlots(plan.key_slots.data(), 0, plan.key_slots.size(), plan.key_heap.data());
		if (plan.string_object) {
			plan.string_object_slot_template.reserve(2 + plan.field_perm.size() * 2);
			plan.string_object_slot_template.push_back(
			    MakeSlot(tag::OBJ_START, MakeContainerPayload(0, plan.field_perm.size())));
			for (auto slot : plan.key_slots) {
				plan.string_object_slot_template.push_back(slot);
			}
			for (idx_t i = 0; i < plan.field_perm.size(); i++) {
				plan.string_object_slot_template.push_back(MakeSlot(tag::VAL_NULL, 0));
			}
			plan.string_object_slot_template.push_back(MakeSlot(tag::OBJ_END, 0));
		}
		plan.bound_type = LogicalType::STRUCT(std::move(bound_children));
		return plan;
	}
	case LogicalTypeId::LIST: {
		plan.strategy = StructValueStrategy::List;
		plan.children.push_back(
		    BuildStructConstructorPlan(ListType::GetChildType(source_type), function_name, map_level));
		plan.holds_jsono = plan.children[0].holds_jsono;
		plan.primitive_list = IsPrimitiveConstructorStrategy(plan.children[0].strategy);
		plan.bound_type = LogicalType::LIST(plan.children[0].bound_type);
		return plan;
	}
	case LogicalTypeId::ARRAY: {
		plan.strategy = StructValueStrategy::List;
		plan.children.push_back(
		    BuildStructConstructorPlan(ArrayType::GetChildType(source_type), function_name, map_level));
		plan.holds_jsono = plan.children[0].holds_jsono;
		plan.primitive_list = IsPrimitiveConstructorStrategy(plan.children[0].strategy);
		plan.bound_type = LogicalType::LIST(plan.children[0].bound_type);
		return plan;
	}
	case LogicalTypeId::MAP: {
		plan.strategy = StructValueStrategy::Map;
		// Keys are object names, not subtrees: whatever the key type, it renders to text through the
		// engine cast (as core to_json does), so the key child is a plain string regardless of type —
		// except TIMESTAMP_TZ, which renders through DefaultCast for the same reason it does as a value.
		JsonoStructPlan key_plan;
		if (MapType::KeyType(source_type).id() == LogicalTypeId::TIMESTAMP_TZ) {
			key_plan.strategy = StructValueStrategy::StringDefaultCast;
			key_plan.bound_type = LogicalType::TIMESTAMP_TZ;
		} else {
			key_plan.strategy = StructValueStrategy::String;
			key_plan.bound_type = LogicalType::VARCHAR;
		}
		plan.children.push_back(std::move(key_plan));
		plan.map_level = map_level;
		plan.children.push_back(
		    BuildStructConstructorPlan(MapType::ValueType(source_type), function_name, map_level + 1));
		plan.holds_jsono = plan.children[1].holds_jsono;
		plan.bound_type = LogicalType::MAP(plan.children[0].bound_type, plan.children[1].bound_type);
		return plan;
	}
	default:
		throw BinderException("%s: unsupported value type '%s'", function_name, source_type.ToString());
	}
}

void AssignStructConstructorKeyCacheIndexes(JsonoStructPlan &plan, idx_t &next_key_cache_index) {
	if (plan.strategy == StructValueStrategy::Struct) {
		plan.key_cache_index = next_key_cache_index++;
	}
	for (auto &child : plan.children) {
		AssignStructConstructorKeyCacheIndexes(child, next_key_cache_index);
	}
}

void InitStructConstructorVectorData(Vector &input, idx_t count, const JsonoStructPlan &plan,
                                     JsonoStructVectorData &data) {
	data.plan = &plan;
	if (plan.strategy == StructValueStrategy::Null) {
		return;
	}
	if (plan.strategy == StructValueStrategy::Jsono) {
		InitJsonoVectorData(input, data.jsono_data);
		return;
	}
	if (plan.strategy == StructValueStrategy::Variant) {
		data.variants = make_uniq<VectorIterator<VectorVariantType>>(input);
		return;
	}
	if (plan.strategy == StructValueStrategy::StringDefaultCast) {
		// Render here rather than through the plan's bound type: the argument cast goes through the
		// cast set, which ICU overrides for TIMESTAMP_TZ with a session-TimeZone render.
		data.rendered = make_uniq<Vector>(LogicalType::VARCHAR, count);
		FlatVector::SetSize(*data.rendered, count);
		VectorOperations::DefaultCast(input, *data.rendered, count);
		data.rendered->ToUnifiedFormat(data.fmt);
		data.string_data = UnifiedVectorFormat::GetData<string_t>(data.fmt);
		return;
	}
	input.ToUnifiedFormat(data.fmt);
	switch (plan.strategy) {
	case StructValueStrategy::Int:
		data.int_data = UnifiedVectorFormat::GetData<int64_t>(data.fmt);
		break;
	case StructValueStrategy::Double:
		data.double_data = UnifiedVectorFormat::GetData<double>(data.fmt);
		break;
	case StructValueStrategy::String:
	case StructValueStrategy::RawJson:
	case StructValueStrategy::NumberText:
		data.string_data = UnifiedVectorFormat::GetData<string_t>(data.fmt);
		break;
	case StructValueStrategy::Bool:
		data.bool_data = UnifiedVectorFormat::GetData<bool>(data.fmt);
		break;
	case StructValueStrategy::List: {
		data.list_entries = UnifiedVectorFormat::GetData<list_entry_t>(data.fmt);
		data.children.emplace_back();
		auto &child = ListVector::GetChildMutable(input);
		InitStructConstructorVectorData(child, ListVector::GetListSize(input), plan.children[0], data.children.back());
		break;
	}
	case StructValueStrategy::Struct: {
		auto &struct_children = StructVector::GetEntries(input);
		data.children.reserve(plan.children.size());
		for (idx_t i = 0; i < plan.children.size(); i++) {
			data.children.emplace_back();
			InitStructConstructorVectorData(struct_children[i], count, plan.children[i], data.children.back());
		}
		break;
	}
	case StructValueStrategy::Map: {
		// MAP is physically LIST(STRUCT(key, value)): the entries index into the key/value children.
		data.list_entries = UnifiedVectorFormat::GetData<list_entry_t>(data.fmt);
		auto entry_count = ListVector::GetListSize(input);
		data.children.resize(2);
		InitStructConstructorVectorData(MapVector::GetKeys(input), entry_count, plan.children[0], data.children[0]);
		InitStructConstructorVectorData(MapVector::GetValues(input), entry_count, plan.children[1], data.children[1]);
		break;
	}
	case StructValueStrategy::Null:
	case StructValueStrategy::Jsono:
	case StructValueStrategy::Variant:
	case StructValueStrategy::StringDefaultCast:
		// Returned above: these bind their data before the unified format is taken.
		break;
	case StructValueStrategy::Decimal:
		// fmt (set above) carries the native mantissa; EmitConstructorDecimal reads it per row.
		break;
	}
}

bool ConstructorValueRowIsNull(const JsonoStructVectorData &data, idx_t row) {
	switch (data.plan->strategy) {
	case StructValueStrategy::Null:
		return true;
	case StructValueStrategy::Jsono: {
		JsonoBlobRow ignored;
		return !ReadJsonoRowStrict(data.jsono_data, row, ignored);
	}
	case StructValueStrategy::Variant:
		return !data.variants->RowIsValid(row);
	default:
		return !RowIsValid(data.fmt, row);
	}
}

void EmitConstructorValue(const JsonoStructVectorData &data, idx_t row, JsonoStructLocalState &lstate,
                          DomJsonoBuilder &builder);

hugeint_t ReadDecimalMantissa(const UnifiedVectorFormat &fmt, idx_t idx, PhysicalType physical_type) {
	switch (physical_type) {
	case PhysicalType::INT16:
		return hugeint_t(int64_t(UnifiedVectorFormat::GetData<int16_t>(fmt)[idx]));
	case PhysicalType::INT32:
		return hugeint_t(int64_t(UnifiedVectorFormat::GetData<int32_t>(fmt)[idx]));
	case PhysicalType::INT64:
		return hugeint_t(UnifiedVectorFormat::GetData<int64_t>(fmt)[idx]);
	case PhysicalType::INT128:
		return UnifiedVectorFormat::GetData<hugeint_t>(fmt)[idx];
	default:
		throw InternalException("jsono constructor: unexpected DECIMAL physical type");
	}
}

void EmitConstructorDecimal(const JsonoStructVectorData &data, idx_t idx, DomJsonoBuilder &builder) {
	auto &type = data.plan->bound_type;
	EmitDecimalNumber(ReadDecimalMantissa(data.fmt, idx, type.InternalType()), DecimalType::GetWidth(type),
	                  DecimalType::GetScale(type), builder);
}

void EmitConstructorPrimitiveList(const JsonoStructVectorData &child, idx_t offset, idx_t length,
                                  DomJsonoBuilder &builder) {
	auto child_all_valid = child.plan->strategy == StructValueStrategy::Null || child.fmt.validity.CannotHaveNull();
	switch (child.plan->strategy) {
	case StructValueStrategy::Null:
		for (idx_t child_i = offset; child_i < offset + length; child_i++) {
			builder.EmitNull();
		}
		return;
	case StructValueStrategy::Int:
		for (idx_t child_i = offset; child_i < offset + length; child_i++) {
			auto child_idx = RowIndex(child.fmt, child_i);
			if (!child_all_valid && !child.fmt.validity.RowIsValid(child_idx)) {
				builder.EmitNull();
			} else {
				builder.EmitInt(child.int_data[child_idx]);
			}
		}
		return;
	case StructValueStrategy::Double:
		for (idx_t child_i = offset; child_i < offset + length; child_i++) {
			auto child_idx = RowIndex(child.fmt, child_i);
			if (!child_all_valid && !child.fmt.validity.RowIsValid(child_idx)) {
				builder.EmitNull();
			} else {
				builder.EmitDouble(child.double_data[child_idx]);
			}
		}
		return;
	case StructValueStrategy::String:
	case StructValueStrategy::StringDefaultCast:
		for (idx_t child_i = offset; child_i < offset + length; child_i++) {
			auto child_idx = RowIndex(child.fmt, child_i);
			if (!child_all_valid && !child.fmt.validity.RowIsValid(child_idx)) {
				builder.EmitNull();
			} else {
				auto value = child.string_data[child_idx];
				builder.EmitString(nonstd::string_view(value.GetData(), value.GetSize()));
			}
		}
		return;
	case StructValueStrategy::Bool:
		for (idx_t child_i = offset; child_i < offset + length; child_i++) {
			auto child_idx = RowIndex(child.fmt, child_i);
			if (!child_all_valid && !child.fmt.validity.RowIsValid(child_idx)) {
				builder.EmitNull();
			} else {
				builder.EmitBool(child.bool_data[child_idx]);
			}
		}
		return;
	case StructValueStrategy::RawJson:
	case StructValueStrategy::Jsono:
	case StructValueStrategy::List:
	case StructValueStrategy::Struct:
	case StructValueStrategy::Map:
	case StructValueStrategy::NumberText:
	case StructValueStrategy::Decimal:
	case StructValueStrategy::Variant:
		throw InternalException("jsono constructor: non-primitive child in primitive list emitter");
	}
}

bool EmitConstructorScalarValue(const JsonoStructVectorData &data, idx_t row, DomJsonoBuilder &builder) {
	if (data.plan->strategy == StructValueStrategy::Null) {
		builder.EmitNull();
		return true;
	}
	auto idx = RowIndex(data.fmt, row);
	if (!data.fmt.validity.RowIsValid(idx)) {
		builder.EmitNull();
		return true;
	}
	switch (data.plan->strategy) {
	case StructValueStrategy::Int:
		builder.EmitInt(data.int_data[idx]);
		return true;
	case StructValueStrategy::Double:
		builder.EmitDouble(data.double_data[idx]);
		return true;
	case StructValueStrategy::String:
	case StructValueStrategy::StringDefaultCast: {
		auto value = data.string_data[idx];
		builder.EmitString(nonstd::string_view(value.GetData(), value.GetSize()));
		return true;
	}
	case StructValueStrategy::Bool:
		builder.EmitBool(data.bool_data[idx]);
		return true;
	case StructValueStrategy::Null:
		return true;
	case StructValueStrategy::RawJson:
	case StructValueStrategy::Jsono:
	case StructValueStrategy::List:
	case StructValueStrategy::Struct:
	case StructValueStrategy::Map:
	case StructValueStrategy::NumberText:
	case StructValueStrategy::Decimal:
	case StructValueStrategy::Variant:
		return false;
	}
	return false;
}

// The direct emitters' cursor snapshot at container start, paired with the sparse span
// slot the container reserved (JsonoBuilder::NO_SPAN for a small object).
struct DirectContainerStart {
	uint64_t id;
	uint64_t tag;
	size_t span_index;
	size_t start_slot;
	size_t start_string;
	size_t start_length;
	size_t start_num;
};

DirectContainerStart BeginConstructorDirectContainer(DomJsonoBuilder &builder, uint64_t container_tag,
                                                     uint32_t child_count) {
	if (child_count > CONTAINER_CHILD_COUNT_MASK) {
		throw JsonoRejectedValueException("jsono: object has too many keys for storage");
	}
	if (builder.container_count > std::numeric_limits<uint32_t>::max() || builder.container_count > CONTAINER_ID_MAX) {
		throw JsonoRejectedValueException("jsono: too many containers for storage");
	}
	auto id = builder.container_count++;
	auto span_index = JsonoBuilder::NO_SPAN;
	if (JsonoBuilder::ContainerStoresSpan(container_tag, child_count)) {
		builder.PushContainerSpanPlaceholder(id, span_index);
	}
	DirectContainerStart start {id,
	                            container_tag,
	                            span_index,
	                            builder.slots.size(),
	                            builder.string_heap.size(),
	                            builder.lengths.size(),
	                            builder.nums.size()};
	builder.slots.push_back(MakeSlot(container_tag, MakeContainerPayload(id, child_count)));
	return start;
}

// shape_hash is supplied by the caller from the (constant-per-plan) plan.shape_hash
// rather than recomputed from builder slots: the external_root_keys fast path writes
// KEY slots whose offsets point into an external key_heap, so builder.key_heap may be
// empty here. Arrays pass 0.
void FinishConstructorDirectContainer(DomJsonoBuilder &builder, const DirectContainerStart &start,
                                      uint64_t shape_hash) {
	if (start.span_index == JsonoBuilder::NO_SPAN) {
		return;
	}
	auto slot_span = builder.slots.size() - start.start_slot;
	auto string_byte_span = builder.string_heap.size() - start.start_string;
	auto length_count = builder.lengths.size() - start.start_length;
	auto num_count = builder.nums.size() - start.start_num;
	if (start.tag == tag::ARR_START && slot_span == 2) {
		if (start.span_index + 1 != builder.skips.size() || builder.span_ids[start.span_index] != start.id) {
			throw InternalException("jsono writer: empty array span is not the last sparse span");
		}
		builder.span_ids.pop_back();
		builder.skips.pop_back();
		return;
	}
	if (slot_span > std::numeric_limits<uint32_t>::max() || string_byte_span > std::numeric_limits<uint32_t>::max() ||
	    length_count > std::numeric_limits<uint32_t>::max() || num_count > std::numeric_limits<uint32_t>::max()) {
		throw JsonoRejectedValueException("jsono: container span exceeds storage limits");
	}
	builder.skips[start.span_index] = ContainerSpan {uint32_t(slot_span), uint32_t(string_byte_span), shape_hash,
	                                                 uint32_t(length_count), uint32_t(num_count)};
}

void EmitConstructorObjectKeys(const JsonoStructPlan &plan, DomJsonoBuilder &builder) {
	if (!plan.key_rejection.empty()) {
		throw JsonoRejectedValueException(plan.key_rejection);
	}
	if (builder.external_root_keys) {
		builder.external_root_keys = false;
		builder.slots.insert(builder.slots.end(), plan.key_slots.begin(), plan.key_slots.end());
		return;
	}
	size_t key_offset;
	if (plan.key_cache_index != DConstants::INVALID_INDEX) {
		auto cache_index = plan.key_cache_index;
		if (builder.static_key_offsets.size() <= cache_index) {
			builder.static_key_offsets.resize(cache_index + 1);
			builder.static_key_offset_valid.resize(cache_index + 1, 0);
		}
		if (builder.static_key_offset_valid[cache_index]) {
			key_offset = builder.static_key_offsets[cache_index];
		} else {
			key_offset = builder.key_heap.size();
			builder.key_heap.insert(builder.key_heap.end(), plan.key_heap.begin(), plan.key_heap.end());
			builder.static_key_offsets[cache_index] = key_offset;
			builder.static_key_offset_valid[cache_index] = 1;
		}
	} else {
		key_offset = builder.key_heap.size();
		builder.key_heap.insert(builder.key_heap.end(), plan.key_heap.begin(), plan.key_heap.end());
	}
	if (key_offset == 0) {
		builder.slots.insert(builder.slots.end(), plan.key_slots.begin(), plan.key_slots.end());
	} else {
		for (auto slot : plan.key_slots) {
			auto payload = SlotPayload(slot);
			auto rebased_slot = MakeSlot(tag::KEY, MakeKeyPayload(KeyOffset(payload) + key_offset, KeyLen(payload)));
			builder.slots.push_back(rebased_slot);
		}
	}
}

void EmitConstructorStringObject(const JsonoStructVectorData &data, idx_t row, DomJsonoBuilder &builder) {
	auto &plan = *data.plan;
	builder.EmitObjectStart(plan.field_perm.size());
	EmitConstructorObjectKeys(plan, builder);
	for (auto field_idx : plan.field_perm) {
		auto &child = data.children[field_idx];
		auto idx = RowIndex(child.fmt, row);
		builder.EmitObjectChildStart();
		if (!child.fmt.validity.RowIsValid(idx)) {
			builder.EmitNull();
		} else {
			auto value = child.string_data[idx];
			builder.EmitString(nonstd::string_view(value.GetData(), value.GetSize()));
		}
	}
	builder.EmitObjectEnd();
}

void EmitConstructorFlatScalarObject(const JsonoStructVectorData &data, idx_t row, DomJsonoBuilder &builder) {
	auto &plan = *data.plan;
	builder.EmitObjectStart(plan.field_perm.size());
	EmitConstructorObjectKeys(plan, builder);
	for (auto field_idx : plan.field_perm) {
		auto &child = data.children[field_idx];
		builder.EmitObjectChildStart();
		if (child.plan->strategy == StructValueStrategy::Null) {
			builder.EmitNull();
			continue;
		}
		auto idx = RowIndex(child.fmt, row);
		if (!child.fmt.validity.RowIsValid(idx)) {
			builder.EmitNull();
			continue;
		}
		switch (child.plan->strategy) {
		case StructValueStrategy::Int:
			builder.EmitInt(child.int_data[idx]);
			break;
		case StructValueStrategy::Double:
			builder.EmitDouble(child.double_data[idx]);
			break;
		case StructValueStrategy::String:
		case StructValueStrategy::StringDefaultCast: {
			auto value = child.string_data[idx];
			builder.EmitString(nonstd::string_view(value.GetData(), value.GetSize()));
			break;
		}
		case StructValueStrategy::Bool:
			builder.EmitBool(child.bool_data[idx]);
			break;
		case StructValueStrategy::Null:
		case StructValueStrategy::RawJson:
		case StructValueStrategy::Jsono:
		case StructValueStrategy::List:
		case StructValueStrategy::Struct:
		case StructValueStrategy::Map:
		case StructValueStrategy::NumberText:
		case StructValueStrategy::Decimal:
		case StructValueStrategy::Variant:
			break;
		}
	}
	builder.EmitObjectEnd();
}

void EmitConstructorDirectFlatScalarObject(const JsonoStructVectorData &data, idx_t row, DomJsonoBuilder &builder) {
	auto &plan = *data.plan;
	auto start = BeginConstructorDirectContainer(builder, tag::OBJ_START, uint32_t(plan.field_perm.size()));
	EmitConstructorObjectKeys(plan, builder);
	for (auto field_idx : plan.field_perm) {
		if (!EmitConstructorScalarValue(data.children[field_idx], row, builder)) {
			throw InternalException("jsono constructor: non-scalar child in direct flat scalar object emitter");
		}
	}
	builder.slots.push_back(MakeSlot(tag::OBJ_END, 0));
	FinishConstructorDirectContainer(builder, start, plan.shape_hash);
}

void EmitConstructorDirectListOfFlatScalarObjects(const JsonoStructVectorData &data, idx_t row,
                                                  DomJsonoBuilder &builder) {
	auto idx = RowIndex(data.fmt, row);
	if (!data.fmt.validity.RowIsValid(idx)) {
		builder.EmitNull();
		return;
	}
	auto entry = data.list_entries[idx];
	auto &child = data.children[0];
	auto start = BeginConstructorDirectContainer(builder, tag::ARR_START, 0);
	auto child_all_valid = child.fmt.validity.CannotHaveNull();
	for (idx_t child_i = entry.offset; child_i < entry.offset + entry.length; child_i++) {
		if (!child_all_valid && ConstructorValueRowIsNull(child, child_i)) {
			builder.EmitNull();
		} else {
			EmitConstructorDirectFlatScalarObject(child, child_i, builder);
		}
	}
	builder.slots.push_back(MakeSlot(tag::ARR_END, 0));
	FinishConstructorDirectContainer(builder, start, 0);
}

void EmitConstructorOneListFlatScalarObject(const JsonoStructVectorData &data, idx_t row, DomJsonoBuilder &builder) {
	auto &plan = *data.plan;
	auto start = BeginConstructorDirectContainer(builder, tag::OBJ_START, uint32_t(plan.field_perm.size()));
	EmitConstructorObjectKeys(plan, builder);
	for (auto field_idx : plan.field_perm) {
		auto &child = data.children[field_idx];
		if (child.plan->strategy == StructValueStrategy::List && child.plan->children[0].flat_scalar_object) {
			EmitConstructorDirectListOfFlatScalarObjects(child, row, builder);
		} else if (!EmitConstructorScalarValue(child, row, builder)) {
			throw InternalException("jsono constructor: non-products-like child in direct object emitter");
		}
	}
	builder.slots.push_back(MakeSlot(tag::OBJ_END, 0));
	FinishConstructorDirectContainer(builder, start, plan.shape_hash);
}

void EmitConstructorObject(const JsonoStructVectorData &data, idx_t row, JsonoStructLocalState &lstate,
                           DomJsonoBuilder &builder) {
	auto &plan = *data.plan;
	if (plan.string_object) {
		EmitConstructorStringObject(data, row, builder);
		return;
	}
	if (plan.flat_scalar_object) {
		EmitConstructorFlatScalarObject(data, row, builder);
		return;
	}
	if (plan.one_list_flat_scalar_object) {
		EmitConstructorOneListFlatScalarObject(data, row, builder);
		return;
	}

	builder.EmitObjectStart(plan.field_perm.size());
	EmitConstructorObjectKeys(plan, builder);
	for (auto field_idx : plan.field_perm) {
		builder.EmitObjectChildStart();
		EmitConstructorValue(data.children[field_idx], row, lstate, builder);
	}
	builder.EmitObjectEnd();
}

// A MAP is an object whose keys are data, not schema: they are sorted per row (the format's
// unique-sorted-key invariant) with the same byte-wise comparator the parse path uses, so the keys
// land in the same order the same pairs would land in when parsed from text. Map keys are unique and
// non-NULL by DuckDB's own construction check, but that check ran on the TYPED keys: two distinct
// typed keys that render to the same text would collapse two entries into one, so this boundary —
// where the text keys come into being — fails loud rather than dropping a value.
void EmitConstructorMap(const JsonoStructVectorData &data, idx_t row, JsonoStructLocalState &lstate,
                        DomJsonoBuilder &builder) {
	auto entry = data.list_entries[RowIndex(data.fmt, row)];
	auto &keys = data.children[0];
	auto &values = data.children[1];

	auto depth = data.plan->map_level;
	if (lstate.map_key_pool.size() <= depth) {
		lstate.map_key_pool.resize(depth + 1);
	}
	{
		// The pool entry may be held by reference only here: nothing below recurses, and a nested
		// map (further down) grows the pool, which moves its elements.
		auto &order = lstate.map_key_pool[depth];
		order.clear();
		for (idx_t child_i = entry.offset; child_i < entry.offset + entry.length; child_i++) {
			// By reference: an inlined string_t stores its bytes inside itself, so a copy's
			// GetData() would leave the sorted string_view pointing at dead stack.
			auto &key = keys.string_data[RowIndex(keys.fmt, child_i)];
			order.emplace_back(nonstd::string_view(key.GetData(), key.GetSize()), child_i);
		}
		std::sort(
		    order.begin(), order.end(),
		    [](const std::pair<nonstd::string_view, idx_t> &left, const std::pair<nonstd::string_view, idx_t> &right) {
			    return CompareJsonoKeys(left.first, right.first) < 0;
		    });
	}

	auto key_count = lstate.map_key_pool[depth].size();
	builder.EmitObjectStart(key_count);
	for (idx_t i = 0; i < key_count; i++) {
		builder.EmitKeySlot(lstate.map_key_pool[depth][i].first);
	}
	for (idx_t i = 0; i < key_count; i++) {
		builder.EmitObjectChildStart();
		EmitConstructorValue(values, lstate.map_key_pool[depth][i].second, lstate, builder);
	}
	builder.EmitObjectEnd();
}

void EmitConstructorValue(const JsonoStructVectorData &data, idx_t row, JsonoStructLocalState &lstate,
                          DomJsonoBuilder &builder) {
	if (data.plan->strategy == StructValueStrategy::Null) {
		builder.EmitNull();
		return;
	}
	if (data.plan->strategy == StructValueStrategy::Jsono) {
		JsonoBlobRow blob;
		if (!ReadJsonoRowStrict(data.jsono_data, row, blob)) {
			builder.EmitNull();
			return;
		}
		JsonoView view = MakeJsonoView(blob);
		if (!view.ParseHeader() || view.Slots() == 0) {
			builder.EmitNull();
			return;
		}
		lstate.embedded_jsono_verifier.Verify(view);
		JsonoCursor cursor;
		EmitValueVerbatim(view, cursor, builder, 0);
		return;
	}
	if (data.plan->strategy == StructValueStrategy::Variant) {
		// A field, not a root: a SQL NULL or a root VARIANT_NULL is JSON null, as a SQL NULL field is.
		EmitVariantValue((*data.variants)[row], builder);
		return;
	}

	auto idx = RowIndex(data.fmt, row);
	if (!data.fmt.validity.RowIsValid(idx)) {
		builder.EmitNull();
		return;
	}
	switch (data.plan->strategy) {
	case StructValueStrategy::Int:
		builder.EmitInt(data.int_data[idx]);
		return;
	case StructValueStrategy::Double:
		builder.EmitDouble(data.double_data[idx]);
		return;
	case StructValueStrategy::String:
	case StructValueStrategy::StringDefaultCast: {
		auto value = data.string_data[idx];
		builder.EmitString(nonstd::string_view(value.GetData(), value.GetSize()));
		return;
	}
	case StructValueStrategy::NumberText: {
		// UBIGINT and 128-bit integers arrive as their exact text; the parse-path
		// classifier picks the lossless slot encoding (INT60/INT64/UINT64/NUMBER).
		auto value = data.string_data[idx];
		EmitNumberFromText(nonstd::string_view(value.GetData(), value.GetSize()), builder);
		return;
	}
	case StructValueStrategy::Decimal:
		EmitConstructorDecimal(data, idx, builder);
		return;
	case StructValueStrategy::RawJson: {
		auto value = data.string_data[idx];
		yyjson_read_err err;
		auto doc = ReadJsonoDoc(value, lstate.parser, err);
		if (!doc) {
			throw JsonoRejectedValueException("jsono: invalid JSON - %s", err.msg);
		}
		bool ok = EmitDomElement(yyjson_doc_get_root(doc), builder);
		if (!ok) {
			throw JsonoRejectedValueException("jsono: unsupported JSON value");
		}
		return;
	}
	case StructValueStrategy::Bool:
		builder.EmitBool(data.bool_data[idx]);
		return;
	case StructValueStrategy::List: {
		auto entry = data.list_entries[idx];
		auto &child = data.children[0];
		builder.EmitArrayStart();
		if (data.plan->primitive_list &&
		    (child.plan->strategy == StructValueStrategy::Null || child.fmt.validity.CannotHaveNull())) {
			EmitConstructorPrimitiveList(child, entry.offset, entry.length, builder);
		} else {
			for (idx_t child_i = entry.offset; child_i < entry.offset + entry.length; child_i++) {
				EmitConstructorValue(child, child_i, lstate, builder);
			}
		}
		builder.EmitArrayEnd();
		return;
	}
	case StructValueStrategy::Struct:
		EmitConstructorObject(data, row, lstate, builder);
		return;
	case StructValueStrategy::Map:
		EmitConstructorMap(data, row, lstate, builder);
		return;
	case StructValueStrategy::Null:
	case StructValueStrategy::Jsono:
	case StructValueStrategy::Variant:
		return;
	}
}

void WriteSlotInto(char *slots_dst, idx_t slot_idx, uint64_t slot) {
	std::memcpy(slots_dst + JSONO_HEADER_SIZE + slot_idx * sizeof(uint64_t), &slot, sizeof(slot));
}

// Skips blob of a single root container: header only when the container stores no span
// (a small object), header + one sparse id + one span otherwise. No checkpoints — the
// direct string-object path never writes them (readers treat checkpoints as optional).
string_t WriteSingleContainerSkipsBlobInto(Vector &vec, bool spanned, const ContainerSpan &span) {
	auto total = sizeof(ContainerMetadataHeader) + (spanned ? sizeof(uint32_t) + sizeof(ContainerSpan) : 0);
	auto skips_str = EmptyJsonoBlob(vec, total);
	auto skips_dst = skips_str.GetDataWriteable();

	ContainerMetadataHeader header;
	header.span_count = spanned ? 1 : 0;
	header.checkpoint_index_count = 0;
	header.checkpoint_count = 0;
	std::memcpy(skips_dst, &header, sizeof(header));
	if (spanned) {
		uint32_t id = 0;
		std::memcpy(skips_dst + sizeof(header), &id, sizeof(id));
		std::memcpy(skips_dst + sizeof(header) + sizeof(id), &span, sizeof(span));
	}

	skips_str.Finalize();
	return skips_str;
}

void WriteConstructorStringObjectDirect(const JsonoStructVectorData &data, idx_t row, JsonoBodyWriter &writer) {
	auto &plan = *data.plan;
	auto field_count = plan.field_perm.size();
	auto slot_count = uint32_t(2 + field_count * 2);
	auto slots_total = JSONO_HEADER_SIZE + size_t(slot_count) * sizeof(uint64_t);
	auto slots_str = EmptyJsonoBlob(writer.Slots(), slots_total);
	auto slots_dst = slots_str.GetDataWriteable();

	WriteJsonoHeaderInto(reinterpret_cast<uint8_t *>(slots_dst), flags::SORTED_KEYS);
	std::memcpy(slots_dst + JSONO_HEADER_SIZE, plan.string_object_slot_template.data(),
	            plan.string_object_slot_template.size() * sizeof(uint64_t));

	std::array<string_t, 64> values;
	std::array<uint8_t, 64> value_valid;
	size_t values_size = 0;
	size_t non_null_count = 0;
	if (field_count <= values.size()) {
		for (idx_t value_idx = 0; value_idx < field_count; value_idx++) {
			auto &child = data.children[plan.field_perm[value_idx]];
			auto child_idx = RowIndex(child.fmt, row);
			if (child.fmt.validity.RowIsValid(child_idx)) {
				value_valid[value_idx] = 1;
				values[value_idx] = child.string_data[child_idx];
				values_size += values[value_idx].GetSize();
				non_null_count++;
			} else {
				value_valid[value_idx] = 0;
			}
		}
	} else {
		for (idx_t value_idx = 0; value_idx < field_count; value_idx++) {
			auto &child = data.children[plan.field_perm[value_idx]];
			auto child_idx = RowIndex(child.fmt, row);
			if (child.fmt.validity.RowIsValid(child_idx)) {
				values_size += child.string_data[child_idx].GetSize();
				non_null_count++;
			}
		}
	}
	if (values_size > std::numeric_limits<uint32_t>::max()) {
		throw JsonoRejectedValueException("jsono: container string span exceeds storage limits");
	}
	auto values_str = EmptyJsonoBlob(writer.StringHeap(), values_size);
	auto values_dst = values_str.GetDataWriteable();
	// One u32 length per non-null string value, in value order (walk order).
	auto lengths_str = EmptyJsonoBlob(writer.Lengths(), non_null_count * sizeof(uint32_t));
	auto lengths_dst = lengths_str.GetDataWriteable();
	size_t value_offset = 0;
	size_t length_idx = 0;
	auto value_start = field_count + 1;
	for (idx_t value_idx = 0; value_idx < field_count; value_idx++) {
		string_t value;
		if (field_count <= values.size()) {
			if (!value_valid[value_idx]) {
				WriteSlotInto(slots_dst, value_start + value_idx, MakeSlot(tag::VAL_NULL, 0));
				continue;
			}
			value = values[value_idx];
		} else {
			auto &child = data.children[plan.field_perm[value_idx]];
			auto child_idx = RowIndex(child.fmt, row);
			if (!child.fmt.validity.RowIsValid(child_idx)) {
				WriteSlotInto(slots_dst, value_start + value_idx, MakeSlot(tag::VAL_NULL, 0));
				continue;
			}
			value = child.string_data[child_idx];
		}
		if (value.GetSize() > 0) {
			std::memcpy(values_dst + value_offset, value.GetData(), value.GetSize());
		}
		value_offset += value.GetSize();
		uint32_t value_length = uint32_t(value.GetSize());
		std::memcpy(lengths_dst + length_idx * sizeof(uint32_t), &value_length, sizeof(value_length));
		length_idx++;
		WriteSlotInto(slots_dst, value_start + value_idx, MakeSlot(tag::VAL_STR_HEAP, 0));
	}
	values_str.Finalize();
	lengths_str.Finalize();
	slots_str.Finalize();

	writer.data[BODY_STRING_HEAP][row] = values_str;
	writer.data[BODY_LENGTHS][row] = lengths_str;
	writer.data[BODY_NUMS][row] = WriteBlobInto(writer.Nums(), nullptr, 0);
	writer.data[BODY_SLOTS][row] = slots_str;
	auto spanned = JsonoBuilder::ContainerStoresSpan(tag::OBJ_START, uint32_t(field_count));
	ContainerSpan span {slot_count, uint32_t(values_size), plan.shape_hash, uint32_t(non_null_count), 0};
	writer.data[BODY_SKIPS][row] = WriteSingleContainerSkipsBlobInto(writer.Skips(), spanned, span);
}

// A rejected value stops the emit of its row part-way, so an embedded JSONO value after it is never read. Corrupt
// storage there is not a value jsono cannot store and stays an error under TRY_CAST: read every embedded value of the
// row as the emit does.
void VerifyConstructorEmbeddedJsono(const JsonoStructVectorData &data, idx_t row, JsonoStructLocalState &lstate) {
	if (!data.plan->holds_jsono) {
		return;
	}
	switch (data.plan->strategy) {
	case StructValueStrategy::Jsono:
		lstate.builder.Reset();
		try {
			EmitConstructorValue(data, row, lstate, lstate.builder);
		} catch (const JsonoRejectedValueException &) {
			// A sound value this build cannot write again (a build with a higher nesting limit wrote it): only
			// corruption is looked for here.
		}
		return;
	case StructValueStrategy::Struct:
		if (RowIsValid(data.fmt, row)) {
			for (auto &child : data.children) {
				VerifyConstructorEmbeddedJsono(child, row, lstate);
			}
		}
		return;
	case StructValueStrategy::List:
	case StructValueStrategy::Map: {
		if (!RowIsValid(data.fmt, row)) {
			return;
		}
		auto entry = data.list_entries[RowIndex(data.fmt, row)];
		// A LIST's elements are its only child; a MAP's values follow its keys.
		auto &values = data.children.back();
		for (idx_t child_i = entry.offset; child_i < entry.offset + entry.length; child_i++) {
			VerifyConstructorEmbeddedJsono(values, child_i, lstate);
		}
		return;
	}
	default:
		return;
	}
}

// Builds one plain JSONO row per input row. A cast passes its parameters: under TRY_CAST a row whose value jsono
// cannot store becomes NULL and the result is false; every other caller gets the error.
bool ExecuteStructConstructor(Vector &input, idx_t count, Vector &result, const JsonoStructPlan &plan,
                              JsonoStructLocalState &lstate, CastParameters *parameters = nullptr) {
	JsonoStructVectorData input_data;
	InitStructConstructorVectorData(input, count, plan, input_data);

	JsonoBodyWriter writer;
	writer.Init(result);

	if (plan.strategy == StructValueStrategy::Jsono) {
		for (idx_t row = 0; row < count; row++) {
			JsonoBlobRow blob;
			if (!ReadJsonoRowStrict(input_data.jsono_data, row, blob)) {
				writer.SetRowNull(row);
				continue;
			}
			writer.data[BODY_SLOTS][row] = StringVector::AddStringOrBlob(writer.Slots(), blob.slots);
			writer.data[BODY_KEY_HEAP][row] = StringVector::AddStringOrBlob(writer.KeyHeap(), blob.key_heap);
			writer.data[BODY_STRING_HEAP][row] = StringVector::AddStringOrBlob(writer.StringHeap(), blob.string_heap);
			writer.data[BODY_SKIPS][row] = StringVector::AddStringOrBlob(writer.Skips(), blob.skips);
			writer.data[BODY_LENGTHS][row] = StringVector::AddStringOrBlob(writer.Lengths(), blob.lengths);
			writer.data[BODY_NUMS][row] = StringVector::AddStringOrBlob(writer.Nums(), blob.nums);
		}
		if (input.GetVectorType() == VectorType::CONSTANT_VECTOR && count > 0) {
			result.SetVectorType(VectorType::CONSTANT_VECTOR);
		}
		return true;
	}

	string_t static_keys;
	auto use_static_keys = plan.strategy == StructValueStrategy::Struct && plan.flat_scalar_object;
	auto use_direct_string_object = use_static_keys && plan.string_object;
	if (use_static_keys) {
		static_keys = WriteBlobInto(writer.KeyHeap(), plan.key_heap.data(), plan.key_heap.size());
	}

	auto &builder = lstate.builder;
	bool all_converted = true;
	for (idx_t row = 0; row < count; row++) {
		if (ConstructorValueRowIsNull(input_data, row)) {
			writer.SetRowNull(row);
			continue;
		}
		builder.Reset();
		if (use_static_keys) {
			builder.external_root_keys = true;
		}
		try {
			if (use_direct_string_object) {
				writer.data[BODY_KEY_HEAP][row] = static_keys;
				WriteConstructorStringObjectDirect(input_data, row, writer);
				continue;
			}
			if (plan.strategy == StructValueStrategy::Struct) {
				EmitConstructorObject(input_data, row, lstate, builder);
			} else {
				EmitConstructorValue(input_data, row, lstate, builder);
			}
			if (!use_static_keys) {
				writer.WriteRow(row, builder);
				continue;
			}
			// The root object's keys are external (external_root_keys), so FinishContainer
			// could not fingerprint them; set the root span's shape_hash from the plan.
			// The root (container id 0) stores a span only when it has > stride keys.
			if (!builder.span_ids.empty() && builder.span_ids[0] == 0) {
				builder.skips[0].shape_hash = plan.shape_hash;
			}
			writer.WriteRowWithKeyHeap(row, builder, static_keys);
		} catch (const JsonoRejectedValueException &ex) {
			if (JsonoRowErrorBecomesNull(false, parameters)) {
				VerifyConstructorEmbeddedJsono(input_data, row, lstate);
			}
			HandleJsonoEmitError(ex, writer, row, false, parameters);
			all_converted = false;
		}
	}

	if (input.GetVectorType() == VectorType::CONSTANT_VECTOR && count > 0) {
		result.SetVectorType(VectorType::CONSTANT_VECTOR);
	}
	return all_converted;
}

LogicalType ShredPatchType(const JsonoShredPatchNode &node, const JsonoLayoutType &layout) {
	child_list_t<LogicalType> children;
	children.reserve(node.children.size());
	for (auto &child : node.children) {
		if (child.second.children.empty()) {
			children.emplace_back(child.first, layout.shreds[child.second.shred].second);
		} else {
			children.emplace_back(child.first, ShredPatchType(child.second, layout));
		}
	}
	return LogicalType::STRUCT(std::move(children));
}

void ReferenceShredPatch(Vector &patch, const Vector &input, const JsonoShredPatchNode &node) {
	auto &patch_children = StructVector::GetEntries(patch);
	for (idx_t i = 0; i < node.children.size(); i++) {
		auto &child = node.children[i].second;
		if (child.children.empty()) {
			patch_children[i].Reference(JsonoShredVector(input, child.shred));
		} else {
			ReferenceShredPatch(patch_children[i], input, child);
		}
	}
}

unique_ptr<FunctionData> JsonoShredPatchBind(BindScalarFunctionInput &input) {
	auto &context = input.GetClientContext();
	auto &bound_function = input.GetBoundFunction();
	auto &arguments = input.GetArguments();
	auto input_type = arguments[0]->GetReturnType();
	JsonoLayoutType layout;
	if (!TryParseJsonoLayoutType(input_type, layout) || layout.shreds.empty()) {
		throw InternalException("__jsono_shred_patch requires a shredded JSONO input");
	}
	JsonoShredPatchNode root;
	for (idx_t i = 0; i < layout.shreds.size(); i++) {
		if (IsShredListType(layout.shreds[i].second)) {
			throw InternalException("__jsono_shred_patch does not accept list shreds");
		}
		auto steps = ShredNamePath(layout.shreds[i].first.GetIdentifierName(), "__jsono_shred_patch");
		auto *node = &root;
		for (auto &step : steps) {
			if (step.kind != PathStepKind::Key) {
				throw InternalException("__jsono_shred_patch requires object-key shred paths");
			}
			if (node->shred != DConstants::INVALID_INDEX) {
				throw InternalException("__jsono_shred_patch does not accept prefix-overlapping shreds");
			}
			node = &node->Child(step.key);
		}
		if (!node->children.empty()) {
			throw InternalException("__jsono_shred_patch does not accept prefix-overlapping shreds");
		}
		node->shred = i;
	}
	auto patch_type = ShredPatchType(root, layout);
	auto plan = BuildStructConstructorPlan(patch_type, "__jsono_shred_patch");
	idx_t next_key_cache_index = 0;
	AssignStructConstructorKeyCacheIndexes(plan, next_key_cache_index);
	unique_ptr<BoundCastInfo> patch_cast;
	if (patch_type != plan.bound_type) {
		GetCastFunctionInput cast_input(context);
		patch_cast = make_uniq<BoundCastInfo>(
		    CastFunctionSet::Get(context).GetCastFunction(patch_type, plan.bound_type, cast_input));
	}
	bound_function.GetArguments()[0] = input_type;
	return make_uniq<JsonoShredPatchBindData>(std::move(input_type), std::move(patch_type), std::move(root),
	                                          std::move(plan), std::move(patch_cast));
}

void JsonoShredPatchExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<JsonoStructLocalState>();
	auto &bind_data = state.expr.Cast<BoundFunctionExpression>().BindInfo()->Cast<JsonoShredPatchBindData>();
	auto count = args.size();
	Vector patch(bind_data.patch_type, count);
	FlatVector::SetSize(patch, count);
	ReferenceShredPatch(patch, args.data[0], bind_data.root);
	Vector *constructor_input = &patch;
	unique_ptr<Vector> casted;
	if (bind_data.patch_cast) {
		casted = make_uniq<Vector>(bind_data.plan.bound_type, count);
		FlatVector::SetSize(*casted, count);
		CastParameters parameters(bind_data.patch_cast->GetCastData().get(), false, nullptr,
		                          lstate.source_cast_state.get());
		if (!bind_data.patch_cast->Cast(patch, *casted, count, parameters)) {
			throw InternalException("__jsono_shred_patch cast failed");
		}
		constructor_input = casted.get();
	}
	ExecuteStructConstructor(*constructor_input, count, result, bind_data.plan, lstate);
}

// Auto-shred lanes derive from the constructor plan that defines the residual representation, so
// adding a source type cannot update one representation without the other. The raw type only
// distinguishes UBIGINT from the wider NumberText types and supplies LIST/ARRAY/STRUCT child types.
bool TryBuildAutoShredLaneType(const JsonoStructPlan &plan, const LogicalType &source_type, LogicalType &lane_type) {
	switch (plan.strategy) {
	case StructValueStrategy::Int:
		lane_type = LogicalType::BIGINT;
		return true;
	case StructValueStrategy::Double:
		lane_type = LogicalType::DOUBLE;
		return true;
	case StructValueStrategy::String:
	case StructValueStrategy::StringDefaultCast:
		lane_type = LogicalType::VARCHAR;
		return true;
	case StructValueStrategy::Bool:
		lane_type = LogicalType::BOOLEAN;
		return true;
	case StructValueStrategy::NumberText:
		if (source_type.id() != LogicalTypeId::UBIGINT) {
			return false;
		}
		lane_type = LogicalType::UBIGINT;
		return true;
	case StructValueStrategy::List: {
		LogicalType child_source;
		if (source_type.id() == LogicalTypeId::LIST) {
			child_source = ListType::GetChildType(source_type);
		} else if (source_type.id() == LogicalTypeId::ARRAY) {
			child_source = ArrayType::GetChildType(source_type);
		} else {
			throw InternalException("jsono constructor: list plan source type is not LIST or ARRAY");
		}
		LogicalType child_lane;
		if (!TryBuildAutoShredLaneType(plan.children[0], child_source, child_lane)) {
			return false;
		}
		lane_type = LogicalType::LIST(std::move(child_lane));
		return true;
	}
	case StructValueStrategy::Struct: {
		// Only reachable as the element of a list lane (a bare STRUCT is neither a scalar nor a list
		// shred, so CollectAutoShreds drops it), and an object-array lane names its element subfields
		// by the same codec one level down — a subfield is a one-step path. The source struct is cast
		// into this type positionally, so the rename costs nothing on the write side.
		auto &source_children = StructType::GetChildTypes(source_type);
		child_list_t<LogicalType> lane_children;
		for (idx_t i = 0; i < source_children.size(); i++) {
			LogicalType child_lane;
			if (!TryBuildAutoShredLaneType(plan.children[i], source_children[i].second, child_lane)) {
				return false;
			}
			lane_children.emplace_back(JsonoEncodeLaneSubfieldName(source_children[i].first.GetIdentifierName()),
			                           std::move(child_lane));
		}
		lane_type = LogicalType::STRUCT(std::move(lane_children));
		return true;
	}
	case StructValueStrategy::Null:
	case StructValueStrategy::RawJson:
	case StructValueStrategy::Jsono:
	case StructValueStrategy::Map:
	case StructValueStrategy::Decimal:
	case StructValueStrategy::Variant:
		return false;
	}
	throw InternalException("jsono constructor: unhandled value strategy in auto-shred lane plan");
}

struct AutoShredCandidate {
	vector<PathStep> path;
	string lane_name;
	LogicalType type;
	vector<idx_t> fields;
};

// Type-driven auto-shred: lift shred-eligible scalar fields into typed shreds. `fields` records the
// source STRUCT route alongside the path, so the one-pass writer never has to interpret a path
// string. `depth` is the 1-based key depth of the children being scanned (initial call depth 1).
// The walk descends nested structs while depth < JSONO_AUTO_SHRED_MAX_DEPTH, so leaves at depth 1..N
// are lifted and a leaf strictly deeper stays in the residual. The schema is the only signal
// available at bind (the return type is a pure function of the input type, no per-row inference), so
// depth is a fixed cap — see JSONO_AUTO_SHRED_MAX_DEPTH.
//
// No field name is excluded. A lane is named by the ENCODING of its path (see the lane-name boundary
// in jsono_path.hpp), which is drawn from `0-9a-v` and can therefore collide with neither the
// residual field `body` nor the reserved `$jsono$…` names, and two distinct paths always encode to
// two distinct names — so a struct key spelled like a layout field, and a literal key spelled like a
// nested path (`a.b` beside `a` → `b`), are ordinary lanes rather than cases to drop.
void CollectAutoShreds(const LogicalType &struct_type, const JsonoStructPlan &struct_plan, vector<PathStep> &path,
                       idx_t depth, vector<idx_t> &fields, vector<AutoShredCandidate> &shreds) {
	auto &children = StructType::GetChildTypes(struct_type);
	for (idx_t field = 0; field < children.size(); field++) {
		auto &child = children[field];
		auto &child_plan = struct_plan.children[field];
		// An embedded jsono value is a subtree the constructor copies whole, not an object to walk: its
		// layout fields are storage, not document paths (and the body blobs promote to VARCHAR lanes),
		// so descending would lift `$.<field>.jsono.body.slots` and friends into shreds of paths the
		// document does not have. It stays in the residual.
		if (IsJsonoType(child.second) || IsShreddedJsonoType(child.second)) {
			continue;
		}
		fields.push_back(field);
		path.push_back(PathStep {PathStepKind::Key, child.first.GetIdentifierName(), 0});
		LogicalType shred_type;
		// A scalar leaf, or a regular array shred — fixed-shape objects (LIST<STRUCT<scalars>>) lifting
		// their element subfields, or scalars (LIST<UBIGINT>, LIST<VARCHAR>, …) lifting each whole
		// element — into a parallel typed list shred, leaving a skeleton array in the residual.
		if (TryBuildAutoShredLaneType(child_plan, child.second, shred_type) &&
		    (IsShredValueType(shred_type) || IsShredListType(shred_type))) {
			shreds.push_back({path, JsonoEncodeLaneName(path), shred_type, fields});
		} else if (depth < JSONO_AUTO_SHRED_MAX_DEPTH && child.second.id() == LogicalTypeId::STRUCT) {
			CollectAutoShreds(child.second, child_plan, path, depth + 1, fields, shreds);
		}
		path.pop_back();
		fields.pop_back();
	}
}

void AddStructShredPlanPath(JsonoStructShredPlan &root, const JsonoStructPlan &plan, const vector<idx_t> &fields,
                            idx_t shred) {
	auto node = &root;
	auto plan_node = &plan;
	for (auto field : fields) {
		if (node->children.empty()) {
			node->children.resize(plan_node->children.size());
		}
		node = &node->children[field];
		plan_node = &plan_node->children[field];
	}
	node->shred = shred;
}

void ClearStructConstructorKeyCacheIndexes(JsonoStructPlan &plan) {
	plan.key_cache_index = DConstants::INVALID_INDEX;
	for (auto &child : plan.children) {
		ClearStructConstructorKeyCacheIndexes(child);
	}
}

unique_ptr<FunctionData> JsonoStructBind(BindScalarFunctionInput &input) {
	auto &context = input.GetClientContext();
	auto &bound_function = input.GetBoundFunction();
	auto &arguments = input.GetArguments();
	(void)context;
	auto &input_type = arguments[0]->GetReturnType();
	// A foreign-layout value is a JSONO value we cannot read, not an ordinary struct to wrap into a
	// document — refuse it instead of building a document out of its blob columns. Same for a
	// misnamed-lane value of the current revision: it would fall through to
	// BuildStructConstructorPlan below and be ground into a document of its raw layout fields.
	JsonoRejectForeignLayout(input_type, "jsono()");
	JsonoRejectMalformedAnchoredRead(input_type);
	auto plan = BuildStructConstructorPlan(input_type, "jsono()");
	idx_t next_key_cache_index = 0;
	AssignStructConstructorKeyCacheIndexes(plan, next_key_cache_index);
	// Keep the argument type the RAW input struct, not plan.bound_type. The shred set is selected
	// from the raw field types (below), and DuckDB re-binds this constructor from its serialized
	// argument type during plan verification. A promoted argument (INTEGER->BIGINT, UBIGINT->VARCHAR)
	// would flip shred eligibility on re-bind, producing a different shred manifest than the serialized
	// return type and a fatal STRUCT cast. The promotion the plan's strategies need is applied inside
	// execution instead (JsonoStructExecute), mirroring the cast entry point.
	bound_function.GetArguments()[0] = input_type;
	auto bind_data = make_uniq<JsonoStructBindData>(std::move(plan));
	vector<AutoShredCandidate> auto_shreds;
	// Shredding lifts named top-level object fields, which only a struct root has: a MAP root's keys
	// are per-row data, a LIST root is not an object, and a jsono root is a document the constructor
	// copies through — all three construct plain jsono. The plan's strategy is the authority here,
	// since a jsono value is physically a STRUCT too.
	if (bind_data->plan.strategy == StructValueStrategy::Struct) {
		vector<idx_t> fields;
		vector<PathStep> path;
		CollectAutoShreds(input_type, bind_data->plan, path, 1, fields, auto_shreds);
	}
	if (!auto_shreds.empty()) {
		// Canonical shred order (sorted by lane name) so the shredded type is a pure function of the
		// shred set, not of struct field order: the executor writes shreds by index, so the field write
		// order (bind_data->shreds) and the type's shred order must agree.
		std::sort(auto_shreds.begin(), auto_shreds.end(),
		          [](const AutoShredCandidate &a, const AutoShredCandidate &b) { return a.lane_name < b.lane_name; });
		vector<JsonoLaneSpec> lanes;
		for (auto &shred : auto_shreds) {
			bind_data->shreds.emplace_back(shred.lane_name, shred.type);
			bind_data->shred_fields.push_back(std::move(shred.fields));
			lanes.push_back(JsonoLaneSpec {std::move(shred.path), shred.type});
		}
		bound_function.SetReturnType(JsonoShreddedStructType(lanes));
		bind_data->write = JsonoBuildShredWriteSet(bind_data->shreds);
		JsonoAppendFullShredManifest(bind_data->hot_manifest, bind_data->write.Model());

		bind_data->one_pass_shred = true;
		for (idx_t f = 0; f < bind_data->shreds.size(); f++) {
			auto &shred = bind_data->shreds[f];
			auto &fields = bind_data->shred_fields[f];
			if (fields.size() > 1) {
				bind_data->nested_shreds = true;
				// Nested list skeletons need element-row ancestry, which is a separate access
				// pattern from nested scalar STRUCT children.
				if (IsShredListType(shred.second)) {
					bind_data->one_pass_shred = false;
					break;
				}
			}
		}
		if (bind_data->one_pass_shred) {
			auto &children = StructType::GetChildTypes(input_type);
			if (bind_data->nested_shreds) {
				bind_data->nested_residual_plan = bind_data->plan;
				// The generic strip writer is the physical oracle: when an unshredded nested object
				// repeats inside a list it emits each key set independently. The recursive typed
				// residual must preserve those offsets instead of reusing the constructor's key cache.
				ClearStructConstructorKeyCacheIndexes(bind_data->nested_residual_plan);
				for (idx_t f = 0; f < bind_data->shreds.size(); f++) {
					AddStructShredPlanPath(bind_data->shred_plan, bind_data->plan, bind_data->shred_fields[f], f);
				}
			} else {
				vector<idx_t> shred_pos(children.size(), DConstants::INVALID_INDEX);
				for (idx_t f = 0; f < bind_data->shreds.size(); f++) {
					shred_pos[bind_data->shred_fields[f][0]] = f;
				}
				child_list_t<LogicalType> residual_children;
				for (idx_t i = 0; i < children.size(); i++) {
					if (shred_pos[i] == DConstants::INVALID_INDEX) {
						residual_children.push_back(children[i]);
						bind_data->residual_fields.push_back(i);
					}
				}
				if (!bind_data->residual_fields.empty()) {
					bind_data->residual_plan =
					    BuildStructConstructorPlan(LogicalType::STRUCT(std::move(residual_children)), "jsono()");
					AssignStructConstructorKeyCacheIndexes(bind_data->residual_plan, next_key_cache_index);
				}
			}
		}
		if (!bind_data->one_pass_shred) {
			bind_data->nested_shreds = false;
			bind_data->shred_fields.clear();
			bind_data->residual_fields.clear();
		}
	}
	return std::move(bind_data);
}

// Typed reads for one shred column: the value copies straight from the input child vector
// (no plain materialization, no per-row locate). A UBIGINT shred reads the RAW input child —
// the plan promotes UBIGINT to text for the residual number ladder, but the shred wants the
// native value.
struct ShredColumnSource {
	StructValueStrategy strategy = StructValueStrategy::Null;
	bool raw_uint = false;
	UnifiedVectorFormat fmt;
	// DefaultCast storage for a StringDefaultCast scalar or a promoted LIST lane: each must carry
	// the deterministic text the residual would have carried, not the session-dependent cast.
	unique_ptr<Vector> rendered;
	const string_t *string_data = nullptr;
	const int64_t *int_data = nullptr;
	const double *double_data = nullptr;
	const bool *bool_data = nullptr;
	const uint64_t *uint_data = nullptr;
	unique_ptr<JsonoStructVectorData> list_data;
};

Vector &PrepareListShredLaneSource(Vector &source, const LogicalType &lane_type, idx_t count,
                                   unique_ptr<Vector> &casted_source) {
	if (source.GetType() == lane_type) {
		return source;
	}
	casted_source = make_uniq<Vector>(lane_type, count);
	FlatVector::SetSize(*casted_source, count);
	auto &lane_element = ListType::GetChildType(lane_type);
	if (lane_element.id() == LogicalTypeId::STRUCT) {
		// An object-array lane names its element subfields by the lane-name codec, so they never match
		// the source struct's JSON keys — and DuckDB's STRUCT cast matches BY NAME (a disjoint pair is
		// refused outright). Route through an unnamed element struct, which both halves cast
		// positionally: the first step converts the subfield types, the second only relabels them.
		child_list_t<LogicalType> unnamed;
		for (auto &sub : StructType::GetChildTypes(lane_element)) {
			unnamed.emplace_back(string(), sub.second);
		}
		Vector positional(LogicalType::LIST(LogicalType::STRUCT(std::move(unnamed))), count);
		FlatVector::SetSize(positional, count);
		VectorOperations::DefaultCast(source, positional, count);
		VectorOperations::DefaultCast(positional, *casted_source, count);
		return *casted_source;
	}
	VectorOperations::DefaultCast(source, *casted_source, count);
	return *casted_source;
}

void ValidateCapturedListValue(const JsonoStructVectorData &data, idx_t row) {
	if (data.plan->strategy != StructValueStrategy::Double) {
		return;
	}
	auto idx = RowIndex(data.fmt, row);
	CheckJsonoFiniteDouble(data.double_data[idx]);
}

bool EmitListShredResidual(const JsonoStructVectorData &data, idx_t row, DomJsonoBuilder &builder) {
	auto idx = RowIndex(data.fmt, row);
	if (!data.fmt.validity.RowIsValid(idx)) {
		builder.EmitNull();
		return false;
	}

	auto entry = data.list_entries[idx];
	auto &element = data.children[0];
	bool captured = false;
	builder.EmitArrayStart();
	if (element.plan->strategy != StructValueStrategy::Struct) {
		for (idx_t child = entry.offset; child < entry.offset + entry.length; child++) {
			if (!ConstructorValueRowIsNull(element, child)) {
				ValidateCapturedListValue(element, child);
				captured = true;
			}
			builder.EmitNull();
		}
		builder.EmitArrayEnd();
		return captured;
	}

	for (idx_t child = entry.offset; child < entry.offset + entry.length; child++) {
		if (ConstructorValueRowIsNull(element, child)) {
			builder.EmitNull();
			continue;
		}
		idx_t null_fields = 0;
		for (auto field_idx : element.plan->field_perm) {
			auto &field = element.children[field_idx];
			if (ConstructorValueRowIsNull(field, child)) {
				null_fields++;
			} else {
				ValidateCapturedListValue(field, child);
				captured = true;
			}
		}
		builder.EmitObjectStart(null_fields);
		for (auto field_idx : element.plan->field_perm) {
			if (!ConstructorValueRowIsNull(element.children[field_idx], child)) {
				continue;
			}
			auto &name = element.plan->field_names[field_idx];
			builder.EmitKeySlot(nonstd::string_view(name.data(), name.size()));
		}
		for (auto field_idx : element.plan->field_perm) {
			if (!ConstructorValueRowIsNull(element.children[field_idx], child)) {
				continue;
			}
			builder.EmitObjectChildStart();
			builder.EmitNull();
		}
		builder.EmitObjectEnd();
	}
	builder.EmitArrayEnd();
	return captured;
}

Vector &StructVectorAtPath(Vector &root, const vector<idx_t> &fields) {
	auto input = &root;
	for (auto field : fields) {
		input = &StructVector::GetEntries(*input)[field];
	}
	return *input;
}

struct NestedShredColumnSource {
	vector<const JsonoStructVectorData *> lineage;
	const JsonoStructVectorData *data = nullptr;
	UnifiedVectorFormat raw_fmt;
	const uint64_t *uint_data = nullptr;
	bool raw_uint = false;
	bool list = false;
	unique_ptr<Vector> rendered;
};

NestedShredColumnSource ResolveNestedShredSource(const JsonoStructVectorData &root, const vector<idx_t> &fields) {
	NestedShredColumnSource source;
	auto data = &root;
	source.lineage.reserve(fields.size());
	for (auto field : fields) {
		data = &data->children[field];
		source.lineage.push_back(data);
	}
	source.data = data;
	return source;
}

bool NestedShredSourceIsNull(const NestedShredColumnSource &source, idx_t row) {
	for (auto data : source.lineage) {
		if (ConstructorValueRowIsNull(*data, row)) {
			return true;
		}
	}
	return false;
}

void EmitNestedStructShredResidual(const JsonoStructVectorData &data, idx_t row, const JsonoStructShredPlan &shred_plan,
                                   const vector<NestedShredColumnSource> &sources, vector<uint8_t> &stripped,
                                   JsonoStrippedLanes &stripped_lanes, JsonoStructLocalState &lstate,
                                   DomJsonoBuilder &builder) {
	auto &plan = *data.plan;
	idx_t child_count = 0;
	for (auto field_idx : plan.field_perm) {
		auto &child_shred = shred_plan.children[field_idx];
		if (child_shred.shred == DConstants::INVALID_INDEX || !stripped[child_shred.shred]) {
			child_count++;
		}
	}
	builder.EmitObjectStart(child_count);
	for (auto field_idx : plan.field_perm) {
		auto &child_shred = shred_plan.children[field_idx];
		if (child_shred.shred != DConstants::INVALID_INDEX && stripped[child_shred.shred]) {
			continue;
		}
		auto &name = plan.field_names[field_idx];
		builder.EmitKeySlot(nonstd::string_view(name.data(), name.size()));
	}
	for (auto field_idx : plan.field_perm) {
		auto &child_shred = shred_plan.children[field_idx];
		if (child_shred.shred != DConstants::INVALID_INDEX && stripped[child_shred.shred]) {
			continue;
		}
		builder.EmitObjectChildStart();
		auto &child = data.children[field_idx];
		if (child_shred.shred != DConstants::INVALID_INDEX) {
			auto shred = child_shred.shred;
			if (sources[shred].list) {
				if (EmitListShredResidual(child, row, builder)) {
					stripped_lanes.Mark(shred);
				}
			} else {
				builder.EmitNull();
			}
		} else if (!child_shred.children.empty()) {
			if (ConstructorValueRowIsNull(child, row)) {
				builder.EmitNull();
			} else {
				EmitNestedStructShredResidual(child, row, child_shred, sources, stripped, stripped_lanes, lstate,
				                              builder);
			}
		} else {
			EmitConstructorValue(child, row, lstate, builder);
		}
	}
	builder.EmitObjectEnd();
}

// Nested typed auto-shreds use the source STRUCT route collected at bind: scalar lanes read their
// leaf vectors directly, while the recursive residual writer removes captured leaves from the same
// typed tree. A NULL ancestor blocks every descendant lane and remains JSON null in the residual.
void ExecuteStructConstructorNestedShredded(Vector &raw_input, Vector &casted_input, idx_t count, Vector &result,
                                            const JsonoStructBindData &bind_data, JsonoStructLocalState &lstate) {
	auto &shreds = bind_data.shreds;
	auto shred_count = shreds.size();

	JsonoStructVectorData input_data;
	InitStructConstructorVectorData(casted_input, count, bind_data.nested_residual_plan, input_data);

	vector<NestedShredColumnSource> sources;
	sources.reserve(shred_count);
	vector<Vector *> shred_out(shred_count);
	for (idx_t f = 0; f < shred_count; f++) {
		sources.push_back(ResolveNestedShredSource(input_data, bind_data.shred_fields[f]));
		auto &source = sources.back();
		shred_out[f] = &JsonoShredVectorMutable(result, f);
		shred_out[f]->SetVectorType(VectorType::FLAT_VECTOR);
		auto &child = StructVectorAtPath(casted_input, bind_data.shred_fields[f]);
		if (IsShredListType(shreds[f].second)) {
			auto &lane_source = PrepareListShredLaneSource(child, shreds[f].second, count, source.rendered);
			VectorOperations::Copy(lane_source, *shred_out[f], count, 0, 0);
			source.list = true;
			continue;
		}
		if (shreds[f].second.id() == LogicalTypeId::UBIGINT) {
			auto &raw_child = StructVectorAtPath(raw_input, bind_data.shred_fields[f]);
			raw_child.ToUnifiedFormat(source.raw_fmt);
			source.uint_data = UnifiedVectorFormat::GetData<uint64_t>(source.raw_fmt);
			source.raw_uint = true;
			continue;
		}
		switch (source.data->plan->strategy) {
		case StructValueStrategy::String:
			StringVector::AddHeapReference(*shred_out[f], child);
			break;
		case StructValueStrategy::StringDefaultCast:
			StringVector::AddHeapReference(*shred_out[f], *source.data->rendered);
			break;
		case StructValueStrategy::Int:
		case StructValueStrategy::Double:
		case StructValueStrategy::Bool:
			break;
		default:
			throw InternalException("jsono constructor: unexpected nested shred field strategy");
		}
	}

	JsonoBodyWriter writer;
	writer.Init(result);
	JsonoFillShredMarker(result, count);
	auto &builder = lstate.builder;
	vector<uint8_t> stripped(shred_count);
	JsonoStrippedLanes stripped_lanes(bind_data.write.Model());
	std::string manifest;
	for (idx_t row = 0; row < count; row++) {
		if (ConstructorValueRowIsNull(input_data, row)) {
			writer.SetRowNull(row);
			JsonoSetRowMarkerNull(result, row);
			for (idx_t f = 0; f < shred_count; f++) {
				FlatVector::SetNull(*shred_out[f], row, true);
			}
			continue;
		}

		stripped_lanes.Clear();
		for (idx_t f = 0; f < shred_count; f++) {
			auto &source = sources[f];
			if (source.list) {
				stripped[f] = 0;
				continue;
			}
			if (NestedShredSourceIsNull(source, row)) {
				FlatVector::SetNull(*shred_out[f], row, true);
				stripped[f] = 0;
				continue;
			}
			stripped[f] = 1;
			stripped_lanes.Mark(f);
			if (source.raw_uint) {
				auto idx = source.raw_fmt.sel->get_index(row);
				FlatVector::GetDataMutable<uint64_t>(*shred_out[f])[row] = source.uint_data[idx];
				continue;
			}
			auto idx = RowIndex(source.data->fmt, row);
			switch (source.data->plan->strategy) {
			case StructValueStrategy::String:
			case StructValueStrategy::StringDefaultCast:
				FlatVector::GetDataMutable<string_t>(*shred_out[f])[row] = source.data->string_data[idx];
				break;
			case StructValueStrategy::Int:
				FlatVector::GetDataMutable<int64_t>(*shred_out[f])[row] = source.data->int_data[idx];
				break;
			case StructValueStrategy::Double: {
				auto value = source.data->double_data[idx];
				CheckJsonoFiniteDouble(value);
				FlatVector::GetDataMutable<double>(*shred_out[f])[row] = value;
				break;
			}
			case StructValueStrategy::Bool:
				FlatVector::GetDataMutable<bool>(*shred_out[f])[row] = source.data->bool_data[idx];
				break;
			default:
				throw InternalException("jsono constructor: unexpected nested shred field strategy");
			}
		}

		FlatVector::ValidityMutable(result).SetValid(row);
		builder.Reset();
		EmitNestedStructShredResidual(input_data, row, bind_data.shred_plan, sources, stripped, stripped_lanes, lstate,
		                              builder);
		const std::string *manifest_ptr = nullptr;
		if (!stripped_lanes.Empty()) {
			manifest.clear();
			JsonoAppendStrippedShredManifest(manifest, stripped_lanes);
			manifest_ptr = &manifest;
		}
		writer.WriteRow(row, builder, manifest_ptr);
	}
}

// One-pass shredded constructor: shred values copy from the typed input children, the residual
// emits only the non-shred fields, and the manifest is written along the way — the two-pass path
// (full plain emit, then per-row locate + strip + re-emit in JsonoShredFromLayout) is skipped
// entirely. Per row only the shred fields' NULL mask varies: every non-NULL shred field is
// losslessly captured by construction (a VARCHAR field is a real JSON string, BIGINT/DOUBLE/
// BOOLEAN/UBIGINT match their stored kind exactly) and is stripped from the residual; a NULL
// shred field stays in the residual as an explicit null, since a NULL shred means "value lives
// in the residual" to every reader.
void ExecuteStructConstructorShredded(Vector &raw_input, Vector &casted_input, idx_t count, Vector &result,
                                      const JsonoStructBindData &bind_data, JsonoStructLocalState &lstate) {
	auto &plan = bind_data.plan;
	auto &shreds = bind_data.shreds;
	auto shred_count = shreds.size();

	UnifiedVectorFormat parent_fmt;
	casted_input.ToUnifiedFormat(parent_fmt);
	auto &casted_children = StructVector::GetEntries(casted_input);

	vector<ShredColumnSource> sources(shred_count);
	vector<Vector *> shred_out(shred_count);
	bool has_list_shreds = false;
	for (idx_t f = 0; f < shred_count; f++) {
		auto field_idx = bind_data.shred_fields[f][0];
		auto &src = sources[f];
		shred_out[f] = &JsonoShredVectorMutable(result, f);
		shred_out[f]->SetVectorType(VectorType::FLAT_VECTOR);
		auto &child = casted_children[field_idx];
		if (IsShredListType(shreds[f].second)) {
			auto &lane_source = PrepareListShredLaneSource(child, shreds[f].second, count, src.rendered);
			has_list_shreds = true;
			VectorOperations::Copy(lane_source, *shred_out[f], count, 0, 0);
			src.list_data = make_uniq<JsonoStructVectorData>();
			InitStructConstructorVectorData(child, count, plan.children[field_idx], *src.list_data);
			continue;
		}
		if (shreds[f].second.id() == LogicalTypeId::UBIGINT) {
			auto &raw_child = StructVector::GetEntries(raw_input)[field_idx];
			raw_child.ToUnifiedFormat(src.fmt);
			src.uint_data = UnifiedVectorFormat::GetData<uint64_t>(src.fmt);
			src.raw_uint = true;
			continue;
		}
		src.strategy = plan.children[field_idx].strategy;
		if (src.strategy == StructValueStrategy::StringDefaultCast) {
			src.rendered = make_uniq<Vector>(LogicalType::VARCHAR, count);
			FlatVector::SetSize(*src.rendered, count);
			VectorOperations::DefaultCast(child, *src.rendered, count);
			src.rendered->ToUnifiedFormat(src.fmt);
			src.string_data = UnifiedVectorFormat::GetData<string_t>(src.fmt);
			StringVector::AddHeapReference(*shred_out[f], *src.rendered);
			continue;
		}
		child.ToUnifiedFormat(src.fmt);
		switch (src.strategy) {
		case StructValueStrategy::String:
			src.string_data = UnifiedVectorFormat::GetData<string_t>(src.fmt);
			// The shred output references the input strings; keep their buffer alive.
			StringVector::AddHeapReference(*shred_out[f], child);
			break;
		case StructValueStrategy::Int:
			src.int_data = UnifiedVectorFormat::GetData<int64_t>(src.fmt);
			break;
		case StructValueStrategy::Double:
			src.double_data = UnifiedVectorFormat::GetData<double>(src.fmt);
			break;
		case StructValueStrategy::Bool:
			src.bool_data = UnifiedVectorFormat::GetData<bool>(src.fmt);
			break;
		default:
			throw InternalException("jsono constructor: unexpected shred field strategy");
		}
	}

	// Residual vector data over the non-shred children, addressed by the residual plan.
	JsonoStructVectorData residual_data;
	bool residual_empty = bind_data.residual_fields.empty();
	if (!residual_empty) {
		residual_data.plan = &bind_data.residual_plan;
		casted_input.ToUnifiedFormat(residual_data.fmt);
		residual_data.children.resize(bind_data.residual_fields.size());
		for (idx_t j = 0; j < bind_data.residual_fields.size(); j++) {
			InitStructConstructorVectorData(casted_children[bind_data.residual_fields[j]], count,
			                                bind_data.residual_plan.children[j], residual_data.children[j]);
		}
	}

	// field_perm walk metadata for the partial-null rows: per plan field, its shred position
	// (INVALID for a residual field) and its position among the residual children.
	vector<idx_t> shred_pos(plan.children.size(), DConstants::INVALID_INDEX);
	vector<idx_t> residual_pos(plan.children.size(), DConstants::INVALID_INDEX);
	for (idx_t f = 0; f < shred_count; f++) {
		shred_pos[bind_data.shred_fields[f][0]] = f;
	}
	for (idx_t j = 0; j < bind_data.residual_fields.size(); j++) {
		residual_pos[bind_data.residual_fields[j]] = j;
	}

	// Manifest bytes (per-shred entry, and the full all-stripped manifest of the hot case) come from
	// the bind: they are a function of the shred set alone.
	auto &hot_manifest = bind_data.hot_manifest;

	JsonoBodyWriter writer;
	writer.Init(result);
	// Type-driven auto-shred never diverts: each shred's type is its source field's promoted plan
	// type (narrow numerics widen to the BIGINT/DOUBLE the casted input already carries), so a
	// present value always fits the shred and a NULL shred is only an absent field. The spill
	// bitmap is therefore all-zero — which gives jsono(struct) the COALESCE-free typed read on
	// read-back for struct-ingest workloads.
	JsonoFillShredMarker(result, count);
	auto &builder = lstate.builder;

	// All-stripped rows with an empty residual share constant blobs (header + {} + manifest).
	bool hot_blobs_ready = false;
	string_t hot_blobs[BODY_BLOB_COUNT];

	vector<uint8_t> stripped(shred_count);
	JsonoStrippedLanes stripped_lanes(bind_data.write.Model());
	std::string manifest;
	for (idx_t row = 0; row < count; row++) {
		if (!parent_fmt.validity.RowIsValid(parent_fmt.sel->get_index(row))) {
			writer.SetRowNull(row);
			JsonoSetRowMarkerNull(result, row);
			for (idx_t f = 0; f < shred_count; f++) {
				FlatVector::SetNull(*shred_out[f], row, true);
			}
			continue;
		}
		idx_t stripped_count = 0;
		stripped_lanes.Clear();
		for (idx_t f = 0; f < shred_count; f++) {
			auto &src = sources[f];
			if (src.list_data) {
				stripped[f] = 0;
				continue;
			}
			auto idx = src.fmt.sel->get_index(row);
			if (!src.fmt.validity.RowIsValid(idx)) {
				FlatVector::SetNull(*shred_out[f], row, true);
				stripped[f] = 0;
				continue;
			}
			stripped[f] = 1;
			stripped_count++;
			stripped_lanes.Mark(f);
			if (src.raw_uint) {
				FlatVector::GetDataMutable<uint64_t>(*shred_out[f])[row] = src.uint_data[idx];
				continue;
			}
			switch (src.strategy) {
			case StructValueStrategy::String:
			case StructValueStrategy::StringDefaultCast:
				FlatVector::GetDataMutable<string_t>(*shred_out[f])[row] = src.string_data[idx];
				break;
			case StructValueStrategy::Int:
				FlatVector::GetDataMutable<int64_t>(*shred_out[f])[row] = src.int_data[idx];
				break;
			case StructValueStrategy::Double: {
				auto value = src.double_data[idx];
				// The value no longer passes through EmitDouble, but its gate still holds:
				// a non-finite double must fail loud, not slip into a shred.
				CheckJsonoFiniteDouble(value);
				FlatVector::GetDataMutable<double>(*shred_out[f])[row] = value;
				break;
			}
			case StructValueStrategy::Bool:
				FlatVector::GetDataMutable<bool>(*shred_out[f])[row] = src.bool_data[idx];
				break;
			default:
				throw InternalException("jsono constructor: unexpected shred field strategy");
			}
		}
		FlatVector::ValidityMutable(result).SetValid(row);

		if (has_list_shreds) {
			builder.Reset();
			builder.EmitObjectStart(plan.field_perm.size() - stripped_count);
			for (auto field_idx : plan.field_perm) {
				auto f = shred_pos[field_idx];
				if (f != DConstants::INVALID_INDEX && stripped[f]) {
					continue;
				}
				auto &name = plan.field_names[field_idx];
				builder.EmitKeySlot(nonstd::string_view(name.data(), name.size()));
			}
			for (auto field_idx : plan.field_perm) {
				auto f = shred_pos[field_idx];
				if (f != DConstants::INVALID_INDEX && stripped[f]) {
					continue;
				}
				builder.EmitObjectChildStart();
				if (f == DConstants::INVALID_INDEX) {
					EmitConstructorValue(residual_data.children[residual_pos[field_idx]], row, lstate, builder);
				} else if (sources[f].list_data) {
					if (EmitListShredResidual(*sources[f].list_data, row, builder)) {
						stripped_lanes.Mark(f);
					}
				} else {
					builder.EmitNull();
				}
			}
			builder.EmitObjectEnd();
			const std::string *manifest_ptr = nullptr;
			if (!stripped_lanes.Empty()) {
				manifest.clear();
				JsonoAppendStrippedShredManifest(manifest, stripped_lanes);
				manifest_ptr = &manifest;
			}
			writer.WriteRow(row, builder, manifest_ptr);
			continue;
		}

		if (stripped_count == shred_count) {
			if (residual_empty) {
				if (!hot_blobs_ready) {
					builder.Reset();
					builder.EmitObjectStart(0);
					builder.EmitObjectEnd();
					hot_blobs[BODY_SLOTS] = WriteJsonoBlobInto(writer.Slots(), builder);
					hot_blobs[BODY_KEY_HEAP] = WriteBlobInto(writer.KeyHeap(), nullptr, 0);
					hot_blobs[BODY_STRING_HEAP] = WriteBlobInto(writer.StringHeap(), nullptr, 0);
					hot_blobs[BODY_SKIPS] = WriteSkipsBlobInto(writer.Skips(), builder, &hot_manifest);
					hot_blobs[BODY_LENGTHS] = WriteBlobInto(writer.Lengths(), nullptr, 0);
					hot_blobs[BODY_NUMS] = WriteBlobInto(writer.Nums(), nullptr, 0);
					hot_blobs_ready = true;
				}
				for (idx_t b = 0; b < BODY_BLOB_COUNT; b++) {
					writer.data[b][row] = hot_blobs[b];
				}
				continue;
			}
			builder.Reset();
			EmitConstructorObject(residual_data, row, lstate, builder);
			writer.WriteRow(row, builder, &hot_manifest);
			continue;
		}

		// Some shred fields are NULL this row: they stay in the residual as explicit nulls,
		// interleaved with the residual fields in sorted key order.
		builder.Reset();
		builder.EmitObjectStart(plan.field_perm.size() - stripped_count);
		for (auto field_idx : plan.field_perm) {
			auto f = shred_pos[field_idx];
			if (f != DConstants::INVALID_INDEX && stripped[f]) {
				continue;
			}
			auto &name = plan.field_names[field_idx];
			builder.EmitKeySlot(nonstd::string_view(name.data(), name.size()));
		}
		for (auto field_idx : plan.field_perm) {
			auto f = shred_pos[field_idx];
			if (f != DConstants::INVALID_INDEX && stripped[f]) {
				continue;
			}
			builder.EmitObjectChildStart();
			if (f != DConstants::INVALID_INDEX) {
				builder.EmitNull();
			} else {
				EmitConstructorValue(residual_data.children[residual_pos[field_idx]], row, lstate, builder);
			}
		}
		builder.EmitObjectEnd();
		const std::string *manifest_ptr = nullptr;
		if (stripped_count > 0) {
			manifest.clear();
			JsonoAppendStrippedShredManifest(manifest, stripped_lanes);
			manifest_ptr = &manifest;
		}
		writer.WriteRow(row, builder, manifest_ptr);
	}
}

void JsonoStructExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<JsonoStructLocalState>();
	auto &func_expr = state.expr.Cast<BoundFunctionExpression>();
	auto &bind_data = func_expr.BindInfo()->Cast<JsonoStructBindData>();
	auto count = args.size();

	// The argument keeps the raw input struct type (see JsonoStructBindShared); promote it to the
	// plan's bound type here, where the plan's strategies expect fixed widths.
	Vector *input = &args.data[0];
	Vector casted(bind_data.plan.bound_type, count);
	FlatVector::SetSize(casted, count);
	if (args.data[0].GetType() != bind_data.plan.bound_type) {
		VectorOperations::Cast(state.GetContext(), args.data[0], casted, count);
		input = &casted;
	}

	if (bind_data.shreds.empty()) {
		ExecuteStructConstructor(*input, count, result, bind_data.plan, lstate);
		return;
	}
	if (bind_data.one_pass_shred) {
		if (bind_data.nested_shreds) {
			ExecuteStructConstructorNestedShredded(args.data[0], *input, count, result, bind_data, lstate);
		} else {
			ExecuteStructConstructorShredded(args.data[0], *input, count, result, bind_data, lstate);
		}
	} else {
		Vector plain(JsonoType(), count);
		FlatVector::SetSize(plain, count);
		ExecuteStructConstructor(*input, count, plain, bind_data.plan, lstate);
		JsonoShredFromLayout(plain, count, bind_data.write, result);
	}
}

bool JsonoStructCastToJsono(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	if (!parameters.cast_data || !parameters.local_state) {
		throw InternalException("JSONO STRUCT cast missing state");
	}
	auto &cast_data = parameters.cast_data->Cast<JsonoStructCastData>();
	auto &lstate = parameters.local_state->Cast<JsonoStructLocalState>();
	if (cast_data.source_cast) {
		Vector casted(cast_data.plan.bound_type, count);
		FlatVector::SetSize(casted, count);
		CastParameters child_parameters(parameters, cast_data.source_cast->GetCastData(), lstate.source_cast_state);
		if (!cast_data.source_cast->Cast(source, casted, count, child_parameters)) {
			return false;
		}
		return ExecuteStructConstructor(casted, count, result, cast_data.plan, lstate, &parameters);
	}
	return ExecuteStructConstructor(source, count, result, cast_data.plan, lstate, &parameters);
}

// A plain JSONO value reaching the wildcard STRUCT(any)->JSONO cast: source and target are the
// same nested type, so reference it through. The corrupt check first: a valid top-level row whose
// layout/body/blobs are absent is the trace of a by-name struct cast NULL-filling a layout field
// (a set operation over differently-shredded values). ReadJsonoRowStrict owns that fail-loud:
// ReadJsonoRowImpl<true> raises ThrowCorruptJsonoRow ("body is NULL") on a present row with an
// absent body, so the strict read below throws on such a row rather than reading it as SQL NULL.
// The loop body is empty on purpose — its only job is to trigger that strict-read throw per row
// before the bytes are referenced through (a genuine all-NULL row reads false and is skipped).
bool JsonoPrefixReinterpretCast(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	(void)parameters;
	jsono::JsonoVectorData residual;
	jsono::InitJsonoVectorData(source, residual);
	for (idx_t row = 0; row < count; row++) {
		jsono::JsonoBlobRow blob {};
		if (!jsono::ReadJsonoRowStrict(residual, row, blob)) {
			continue;
		}
	}
	result.Reference(source);
	return true;
}

// Cast a shredded JSONO struct to plain JSONO losslessly: overlay each row's shreds back onto
// its residual. This is what an implicit cast / INSERT into a plain JSONO column needs — the
// reinterpret path would silently drop the shred columns. The optimizer never reaches here for
// its residual extraction; it reinterprets the six-blob prefix directly.
bool JsonoShreddedReconstructCast(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	(void)parameters;
	JsonoReconstructToPlain(source, count, result);
	if (source.GetVectorType() == VectorType::CONSTANT_VECTOR && count > 0) {
		result.SetVectorType(VectorType::CONSTANT_VECTOR);
	}
	return true;
}

BoundCastInfo JsonoStructCastBind(BindCastInput &input, const LogicalType &source, const LogicalType &target) {
	(void)input;
	(void)target;
	JsonoRejectForeignLayout(source, "cast to JSONO");
	// A misnamed-lane value of the current revision matches neither branch below and would be
	// ground into a document by the struct-constructor fallback — the INSERT ... SELECT into a
	// plain JSONO column goes through exactly this cast.
	JsonoRejectMalformedAnchoredRead(source);
	if (IsShreddedJsonoType(source)) {
		// A shredded value reaching a plain-JSONO context (cast or INSERT): reconstruct the
		// full value so the shred data is preserved rather than dropped.
		return BoundCastInfo(JsonoShreddedReconstructCast);
	}
	if (IsJsonoType(source)) {
		// A plain already-stored JSONO value (same nested type as the target): reference it through
		// rather than rebuilding from struct data.
		return BoundCastInfo(JsonoPrefixReinterpretCast);
	}
	auto plan = BuildStructConstructorPlan(source, "JSONO cast");
	idx_t next_key_cache_index = 0;
	AssignStructConstructorKeyCacheIndexes(plan, next_key_cache_index);
	unique_ptr<BoundCastInfo> source_cast;
	if (source != plan.bound_type) {
		source_cast = make_uniq<BoundCastInfo>(input.GetCastFunction(source, plan.bound_type));
	}
	return BoundCastInfo(JsonoStructCastToJsono,
	                     make_uniq<JsonoStructCastData>(std::move(plan), std::move(source_cast)),
	                     JsonoStructLocalState::InitCast);
}

} // namespace

ScalarFunction JsonoShreddedPatchFunction(const LogicalType &input_type) {
	ScalarFunction fun("__jsono_shred_patch", {input_type}, JsonoType(), JsonoShredPatchExecute, JsonoShredPatchBind,
	                   nullptr, JsonoStructLocalState::InitShredPatch);
	fun.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	fun.SetFallible();
	return fun;
}

void RegisterJsonoStructConstructor(ExtensionLoader &loader) {
	auto jsono_type = JsonoType();
	{
		ScalarFunctionSet set("jsono");
		ScalarFunction struct_ctor({LogicalTypeId::STRUCT}, jsono_type, JsonoStructExecute, JsonoStructBind, nullptr,
		                           JsonoStructLocalState::Init);
		struct_ctor.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
		struct_ctor.SetResolveTypesCallback(JsonoResolveTypesThroughBind<JsonoStructBind>);
		struct_ctor.SetFallible();
		set.AddFunction(struct_ctor);

		// A document root need not be an object: a MAP, LIST or ARRAY root builds a plain value.
		// (A VARCHAR root is the text parser by contract, so scalars stay unregistered.)
		for (auto &root_type :
		     {LogicalType::MAP(LogicalType::ANY, LogicalType::ANY), LogicalType::LIST(LogicalType::ANY),
		      LogicalType::ARRAY(LogicalType::ANY, optional_idx())}) {
			ScalarFunction root_ctor({root_type}, jsono_type, JsonoStructExecute, JsonoStructBind, nullptr,
			                         JsonoStructLocalState::Init);
			root_ctor.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
			root_ctor.SetResolveTypesCallback(JsonoResolveTypesThroughBind<JsonoStructBind>);
			root_ctor.SetFallible();
			set.AddFunction(root_ctor);
		}

		loader.RegisterFunction(set);
	}
	loader.RegisterCastFunction(LogicalType::STRUCT({{"any", LogicalType::ANY}}), jsono_type, JsonoStructCastBind, -1);
	loader.RegisterCastFunction(LogicalType::MAP(LogicalType::ANY, LogicalType::ANY), jsono_type, JsonoStructCastBind,
	                            -1);
	loader.RegisterCastFunction(LogicalType::LIST(LogicalType::ANY), jsono_type, JsonoStructCastBind, -1);
	loader.RegisterCastFunction(LogicalType::ARRAY(LogicalType::ANY, optional_idx()), jsono_type, JsonoStructCastBind,
	                            -1);
}

} // namespace duckdb
