#include "jsono.hpp"
#include "jsono_extension.hpp"
#include "jsono_number.hpp"
#include "jsono_reader.hpp"
#include "jsono_reconstruct.hpp"
#include "jsono_render.hpp"
#include "jsono_row_read.hpp"
#include "jsono_shred.hpp"
#include "jsono_shred_read.hpp"
#include "jsono_writer.hpp"
#include "jsono_yyjson_memory.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/list_vector.hpp"
#include "duckdb/common/vector/string_vector.hpp"
#include "duckdb/common/vector/struct_vector.hpp"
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
#include <unordered_set>
#include <vector>

namespace duckdb {

namespace {

using namespace jsono;

// EnsureListCapacity / FinishListRow / SetListRowNull are shared LIST helpers in jsono_writer.hpp.

enum class JsonoEntriesKeyStyle : uint8_t { JsonPath, Dotted };

// Where the leaf-flattening walk stops at an array. IndexedElements (default) recurses into the
// array, indexing each element; WholeJson stops at the array boundary and emits the whole array as
// one JSON-text leaf (§3-§7 of plan 031). Orthogonal to key_style.
enum class JsonoEntriesArrayStyle : uint8_t { IndexedElements, WholeJson };

// A shred of a shredded input: its struct child index, type, and the entry path in both styles
// (precomputed at bind by decoding the lane name back into its path and rendering each segment
// through the walk's own key builders, so a quotable key spells exactly as a plain parse does). A
// scalar shred flattens to one entry at its key; an array shred (LIST<STRUCT>) expands each
// element's lifted subfields into `<key>[i].<subfield>` leaves keyed by `subfield_keys`, the key
// being the array's base path. The runtime value lanes and shred kinds come from InitShredLanes.
struct EntriesShred {
	idx_t child_index;
	LogicalType type;
	string key_jsonpath;
	string key_dotted;
	// The element subfields' JSON keys, decoded from the lane's element field names: they are emitted
	// as key segments, so they are the logical names. The lane is addressed by index.
	vector<string> subfield_keys; // element-struct order; empty for a scalar shred
	// The lane's path: a scalar-array lane finds its array in the residual by it.
	vector<PathStep> steps;
};

struct JsonoEntriesBindData : public FunctionData {
	JsonoEntriesBindData(JsonoEntriesKeyStyle style_p, JsonoEntriesArrayStyle array_style_p,
	                     vector<EntriesShred> shreds_p)
	    : style(style_p), array_style(array_style_p), shreds(std::move(shreds_p)) {
	}
	JsonoEntriesKeyStyle style;
	JsonoEntriesArrayStyle array_style;
	vector<EntriesShred> shreds;

	unique_ptr<FunctionData> Copy() const override {
		return make_uniq<JsonoEntriesBindData>(style, array_style, shreds);
	}
	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<JsonoEntriesBindData>();
		if (style != other.style || array_style != other.array_style || shreds.size() != other.shreds.size()) {
			return false;
		}
		for (idx_t i = 0; i < shreds.size(); i++) {
			if (shreds[i].child_index != other.shreds[i].child_index || shreds[i].type != other.shreds[i].type) {
				return false;
			}
		}
		return true;
	}
};

// Defined below with the walk-side path builders; the bind rebuilds each shred lane's entry keys
// through the same builders so a shredded value keys identically to a plain parse.
void AppendKeySegment(std::string &path, nonstd::string_view key, JsonoEntriesKeyStyle style);

unique_ptr<FunctionData> JsonoEntriesBind(BindScalarFunctionInput &input) {
	auto &context = input.GetClientContext();
	auto &bound_function = input.GetBoundFunction();
	auto &arguments = input.GetArguments();
	auto style = JsonoEntriesKeyStyle::JsonPath;
	auto array_style = JsonoEntriesArrayStyle::IndexedElements;
	// key_style and array_style are declared parameters with defaults, so the binder places each call's
	// value at its own position and rejects any other name before this bind runs.
	static constexpr const char *OPTION_NAMES[] = {"key_style", "array_style"};
	for (idx_t i = 1; i < arguments.size(); i++) {
		auto &arg = arguments[i];
		auto option_name = string(OPTION_NAMES[i - 1]);
		if (arg->HasParameter()) {
			throw ParameterNotResolvedException();
		}
		if (!arg->IsFoldable()) {
			throw BinderException("jsono_entries: %s must be constant", option_name);
		}
		auto value = ExpressionExecutor::EvaluateScalar(context, *arg);
		if (value.IsNull()) {
			throw BinderException("jsono_entries: %s must not be NULL", option_name);
		}
		auto name = StringValue::Get(value);
		StringUtil::Trim(name);
		name = StringUtil::Lower(name);
		if (option_name == "key_style") {
			if (name == "jsonpath") {
				style = JsonoEntriesKeyStyle::JsonPath;
			} else if (name == "dotted") {
				style = JsonoEntriesKeyStyle::Dotted;
			} else {
				throw BinderException("jsono_entries: key_style must be 'jsonpath' or 'dotted'");
			}
		} else {
			if (name == "indexed_elements") {
				array_style = JsonoEntriesArrayStyle::IndexedElements;
			} else if (name == "whole_json") {
				array_style = JsonoEntriesArrayStyle::WholeJson;
			} else {
				throw BinderException("jsono_entries: array_style must be 'indexed_elements' or 'whole_json'");
			}
		}
	}
	auto &input_type = arguments[0]->GetReturnType();
	vector<EntriesShred> shreds;
	if (IsShreddedJsonoType(input_type)) {
		JsonoLayoutType layout;
		TryParseJsonoLayoutType(input_type, layout);
		for (idx_t i = 0; i < layout.shreds.size(); i++) {
			auto &name = layout.shreds[i].first.GetIdentifierName();
			EntriesShred shred {i, layout.shreds[i].second, "", "", {}, ShredNamePath(name, "jsono_entries")};
			// Rebuild both key styles segment-by-segment through the walk's builders (via ShredNamePath),
			// so a quotable object key (containing . [ ] ") keys exactly as a plain parse does — jsonpath
			// quotes/escapes it, dotted joins it raw. A lane name is always a non-empty pure object-key
			// chain (enforced at spec parse and layout recognition), so every step is a Key.
			shred.key_jsonpath = "$";
			for (auto &step : shred.steps) {
				auto key = nonstd::string_view(step.key.data(), step.key.size());
				AppendKeySegment(shred.key_jsonpath, key, JsonoEntriesKeyStyle::JsonPath);
				AppendKeySegment(shred.key_dotted, key, JsonoEntriesKeyStyle::Dotted);
			}
			if (ClassifyShredKind(shred.type) == ShredKind::Array) {
				for (auto &sub : StructType::GetChildTypes(ListType::GetChildType(shred.type))) {
					// An element field name is encoded like a lane name; the entry key is the JSON key.
					shred.subfield_keys.push_back(JsonoLaneSubfieldKey(sub.first.GetIdentifierName(), "jsono_entries"));
				}
			}
			shreds.push_back(std::move(shred));
		}
	}
	return make_uniq<JsonoEntriesBindData>(style, array_style, std::move(shreds));
}

// The jsonpath style is the address every path jsono shows takes (AppendJsonPathKey owns the
// quoting rule, so a key emitted here re-parses to the step it came from). The dotted style is a separate
// public contract — raw keys joined by dots, no quoting — and deliberately does not share it.
//
// A dotted path is built with a separator BEFORE every step, the first one included: an empty object
// key is then a step like any other, wherever it stands. The public key is the steps joined by
// dots — the path without that first separator (DottedKey).
void AppendKeySegment(std::string &path, nonstd::string_view key, JsonoEntriesKeyStyle style) {
	if (style == JsonoEntriesKeyStyle::JsonPath) {
		AppendJsonPathKey(path, key);
		return;
	}
	path.push_back('.');
	path.append(key.data(), key.size());
}

void AppendIndexSegment(std::string &path, idx_t index, JsonoEntriesKeyStyle style) {
	if (style == JsonoEntriesKeyStyle::JsonPath) {
		path.push_back('[');
		AppendUnsignedText(index, path);
		path.push_back(']');
		return;
	}
	path.push_back('.');
	AppendUnsignedText(index, path);
}

// The public dotted key of a dotted path. A path with no step (a root scalar) is the empty key.
nonstd::string_view DottedKey(nonstd::string_view path) {
	if (!path.empty()) {
		path.remove_prefix(1);
	}
	return path;
}

// Output sink for jsono_entries. Resolves the LIST child (key/value) vectors once
// per execute instead of per leaf — the per-leaf GetEntry/GetEntries re-resolution
// dominated the profile. `next_child` is the running write cursor into the shared
// child vectors; data pointers are refreshed only when a capacity grow moves them.
// A single reused `scratch` renders non-text scalars, and text scalars are copied
// straight from the heap (no intermediate std::string per leaf).
struct EntriesSink {
	Vector &list;
	Vector *key_vec;
	Vector *value_vec;
	string_t *key_data;
	string_t *value_data;
	idx_t capacity;
	idx_t next_child;
	JsonoEntriesKeyStyle style;
	// Prints a double's value text, as DuckDB's variant_extract_string does.
	ConvertedJSONHolder holder;
	std::string scratch;

	EntriesSink(Vector &list_p, JsonoEntriesKeyStyle style_p, Allocator &allocator)
	    : list(list_p), next_child(ListVector::GetListSize(list_p)), style(style_p), holder(allocator) {
		auto &struct_entries = StructVector::GetEntries(ListVector::GetChildMutable(list_p));
		key_vec = &struct_entries[0];
		value_vec = &struct_entries[1];
		capacity = ListVector::GetListCapacity(list_p);
		key_data = FlatVector::GetDataMutable<string_t>(*key_vec);
		value_data = FlatVector::GetDataMutable<string_t>(*value_vec);
	}

	// Open the next entry under the key of `path`, a path in the sink's key style.
	idx_t AppendKey(nonstd::string_view path) {
		if (next_child >= capacity) {
			EnsureListCapacity(list, next_child + 1);
			capacity = ListVector::GetListCapacity(list);
			key_data = FlatVector::GetDataMutable<string_t>(*key_vec);
			value_data = FlatVector::GetDataMutable<string_t>(*value_vec);
		}
		auto key = style == JsonoEntriesKeyStyle::Dotted ? DottedKey(path) : path;
		key_data[next_child] = StringVector::AddString(*key_vec, key.data(), key.size());
		return next_child++;
	}

	void Append(nonstd::string_view path, const JsonoScalar &scalar) {
		auto child_row = AppendKey(path);
		switch (scalar.kind) {
		case JsonoScalarKind::Null:
			FlatVector::SetNull(*value_vec, child_row, true);
			break;
		case JsonoScalarKind::String:
		case JsonoScalarKind::NumberText:
			// Already text in the input string_heap — point straight at it (zero-copy); the
			// caller referenced that heap into value_vec so the bytes outlive the result.
			value_data[child_row] = ZeroCopyHeapText(scalar.text);
			break;
		default:
			scratch.clear();
			RenderExtractText(scalar, holder, scratch);
			value_data[child_row] = StringVector::AddString(*value_vec, scratch.data(), scratch.size());
			break;
		}
	}

	// Append a shred entry whose value is already rendered text (or SQL NULL).
	void AppendText(nonstd::string_view path, bool value_null, nonstd::string_view value) {
		auto child_row = AppendKey(path);
		if (value_null) {
			FlatVector::SetNull(*value_vec, child_row, true);
		} else {
			value_data[child_row] = StringVector::AddString(*value_vec, value.data(), value.size());
		}
	}
};

// Walk sink that materializes one (path, value) struct per leaf, growing and
// shrinking the dotted/JSONPath segments of `path` via the walk's member/element
// tokens (the saved path length lives in the recursion frame).
struct EntriesWalkSink {
	EntriesWalkSink(std::string &path_p, EntriesSink &sink_p, const JsonoCursor &cursor_p,
	                const std::unordered_set<size_t> *placeholders_p)
	    : path(path_p), sink(sink_p), cursor(cursor_p), placeholders(placeholders_p) {
	}

	std::string &path;
	EntriesSink &sink;
	// The cursor of the walk: when a scalar arrives it stands one slot behind that scalar.
	const JsonoCursor &cursor;
	// The residual slots of the row's lifted scalar-array elements; NULL when the row has none. Such
	// a slot holds only a VAL_NULL placeholder — the value lives in the shred — so the walk skips it
	// (the scalar-array shred overlay emits the real value). The slot names the element whatever the
	// key style: a dotted path could not, `{"a":{"b":[1]}}` and `{"a.b":[2]}` share the dotted path
	// of their element.
	const std::unordered_set<size_t> *placeholders;

	void BeginObject() {
	}
	void EndObject() {
	}
	void BeginArray() {
	}
	void EndArray() {
	}
	size_t BeginMember(nonstd::string_view key, size_t) {
		auto saved = path.size();
		AppendKeySegment(path, key, sink.style);
		return saved;
	}
	void EndMember(size_t saved) {
		path.resize(saved);
	}
	size_t BeginElement(idx_t index) {
		auto saved = path.size();
		AppendIndexSegment(path, index, sink.style);
		return saved;
	}
	void EndElement(size_t saved) {
		path.resize(saved);
	}
	void Scalar(const JsonoScalar &scalar) {
		if (placeholders && scalar.kind == JsonoScalarKind::Null && placeholders->count(cursor.pos - 1)) {
			return; // a lifted scalar-array placeholder; the shred overlay emits the real value
		}
		sink.Append(path, scalar);
	}
};

// The `->>` text of a valid lane value: a VARCHAR's own bytes, any other value rendered into `scratch`.
nonstd::string_view FormatShredValue(const UnifiedVectorFormat &fmt, idx_t idx, JsonoScalarPrimitive kind,
                                     ConvertedJSONHolder &holder, std::string &scratch) {
	JsonoScalarText text;
	TryGetScalarExtractText(JsonoScalarFromPrimitiveVector(kind, fmt, idx), holder, scratch, text);
	return text.value;
}

// whole_json walk (plan 031 §4): recurse objects key-by-key, emit each scalar leaf as bare text, and
// emit each array node as ONE leaf whose value is the array's whole JSON text (the shared to_json
// render). It stops at the array boundary — unlike WalkJsonoValue / indexed_elements it never enters
// array elements. The input is always a plain JSONO value (a shredded value is reconstructed first), so
// there is no shred overlay. A top-level array (depth 0) has no object-key path and is rejected (§5).
void WalkJsonoWholeJson(const JsonoView &view, JsonoCursor &cursor, std::string &path, JsonoEntriesKeyStyle style,
                        EntriesSink &sink, std::string &scratch, size_t depth) {
	if (depth > JSONO_MAX_NESTING_DEPTH) {
		throw InvalidInputException("JSONO nesting depth exceeds maximum of %llu",
		                            (unsigned long long)JSONO_MAX_NESTING_DEPTH);
	}
	auto slot_tag = SlotTag(view.SlotAt(cursor.pos));
	switch (slot_tag) {
	case tag::OBJ_START:
		WalkJsonoObjectMembers(view, cursor, [&](nonstd::string_view key, size_t) {
			auto saved = path.size();
			AppendKeySegment(path, key, style);
			WalkJsonoWholeJson(view, cursor, path, style, sink, scratch, depth + 1);
			path.resize(saved);
		});
		return;
	case tag::ARR_START:
		if (depth == 0) {
			throw InvalidInputException(
			    "jsono_entries: whole_json requires an object document; the value is a top-level array");
		}
		scratch.clear();
		AppendJsonValueText(view, cursor, sink.holder, scratch, depth); // advances cursor past the whole array
		sink.AppendText(nonstd::string_view(path.data(), path.size()), false, scratch);
		return;
	default:
		sink.Append(path, DecodeScalarAt(view, cursor));
		return;
	}
}

void JsonoEntriesExecuteWholeJson(DataChunk &args, ExpressionState &state, const JsonoEntriesBindData &bind_data,
                                  Vector &result) {
	auto count = args.size();
	auto style = bind_data.style;

	// A shredded value is reconstructed to a plain document via the validated read path (the same path
	// to_json / ::varchar use), so the whole_json walk never reimplements shred-array reconstruction —
	// this satisfies the plan-029 array-shred correctness requirement (plan 031 §8). A plain value is
	// read directly (the capacity-1 holder is unused in that case).
	bool shredded = IsShreddedJsonoType(args.data[0].GetType());
	Vector reconstructed(JsonoType(), shredded ? count : 1);
	if (shredded) {
		FlatVector::SetSize(reconstructed, count);
		JsonoReconstructToPlain(args.data[0], count, reconstructed);
	}
	Vector &source = shredded ? reconstructed : args.data[0];

	JsonoRowReader reader;
	reader.Init(source);

	result.SetVectorType(VectorType::FLAT_VECTOR);
	ListVector::SetListSize(result, 0);
	EntriesSink sink(result, style, JsonoYyjsonAllocator(state));
	// Zero-copy scalar text points into the source string_heap; keep its buffer alive on the value child.
	StringVector::AddHeapReference(*sink.value_vec, reader.StringHeapVector());

	std::string path;
	std::string scratch;
	JsonoView view;
	for (idx_t row = 0; row < count; row++) {
		JsonoBlobRow blob;
		if (reader.Read(row, blob, view) != JsonoRowState::Value) {
			SetListRowNull(result, row);
			continue;
		}
		auto start = sink.next_child;
		path.clear();
		if (style == JsonoEntriesKeyStyle::JsonPath) {
			path.push_back('$');
		}
		JsonoCursor cursor;
		WalkJsonoWholeJson(view, cursor, path, style, sink, scratch, 0);
		FinishListRow(result, row, start, sink.next_child - start);
	}
}

void JsonoEntriesExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &func_expr = state.expr.Cast<BoundFunctionExpression>();
	auto &bind_data = func_expr.BindInfo()->Cast<JsonoEntriesBindData>();
	if (bind_data.array_style == JsonoEntriesArrayStyle::WholeJson) {
		JsonoEntriesExecuteWholeJson(args, state, bind_data, result);
		return;
	}
	auto count = args.size();
	// The row reader verifies each row's shred manifest against the shreds this input type
	// carries, so a row narrowed by a raw struct cast fails loud instead of emitting
	// incomplete entries. The entries render lane values as the column holds them.
	JsonoRestoreWrittenLanes(args.data[0], count);
	JsonoRowReader reader;
	reader.Init(args.data[0]);
	auto style = bind_data.style;
	auto &shreds = bind_data.shreds;

	// Read each shred column's value lanes once (a scalar value lane, or a list_entry lane plus the
	// element-struct subfield lanes for an array shred). InitShredLanes resolves the LIST<STRUCT> walk
	// and the shred kinds in one place; lane f corresponds to shreds[f].
	vector<ShredLane> lanes;
	if (!shreds.empty()) {
		JsonoLayoutType layout;
		TryParseJsonoLayoutType(args.data[0].GetType(), layout);
		InitShredLanes(args.data[0], layout.shreds, lanes);
	}

	// A scalar array leaves a VAL_NULL placeholder per lifted element in the residual skeleton; the
	// generic walk would emit it as a `<base>[i]: null` leaf, duplicating the shred overlay's real
	// value. When any scalar-array shred is present, the residual slots of the lifted elements are
	// collected per row and the walk skips those placeholders (the overlay below emits the real value).
	bool has_scalar_array = false;
	for (auto &lane : lanes) {
		has_scalar_array = has_scalar_array || lane.kind == ShredKind::ScalarArray;
	}

	result.SetVectorType(VectorType::FLAT_VECTOR);
	ListVector::SetListSize(result, 0);
	std::string path;
	std::string shred_scratch;
	std::unordered_set<size_t> placeholders;
	EntriesSink sink(result, style, JsonoYyjsonAllocator(state));
	// Zero-copy text leaves point into the input string_heap; keep its buffer alive on the
	// value child (the reference survives the list child's Reserve/Resize grows).
	StringVector::AddHeapReference(*sink.value_vec, reader.StringHeapVector());

	JsonoView view;
	for (idx_t row = 0; row < count; row++) {
		JsonoBlobRow blob;
		auto row_state = reader.Read(row, blob, view);
		if (row_state == JsonoRowState::Null) {
			SetListRowNull(result, row);
			continue;
		}
		auto start = sink.next_child;
		if (row_state == JsonoRowState::Value) {
			if (has_scalar_array) {
				// Collect the residual slots of this row's lifted scalar-array elements: the array stands
				// in the residual at the lane's path, and its element i is a placeholder when the lane
				// holds a value at i.
				placeholders.clear();
				for (idx_t f = 0; f < shreds.size(); f++) {
					auto &lane = lanes[f];
					if (lane.kind != ShredKind::ScalarArray) {
						continue;
					}
					auto list_idx = lane.fmt.sel->get_index(row);
					if (!lane.fmt.validity.RowIsValid(list_idx)) {
						continue;
					}
					auto array = LocatePath(view, shreds[f].steps);
					if (!array.found) {
						continue;
					}
					auto entry = UnifiedVectorFormat::GetData<list_entry_t>(lane.fmt)[list_idx];
					auto &element_fmt = lane.sub_fmt[0];
					auto element = array.cursor;
					auto end_pos = ReadArrayEndPos(view, element.pos);
					element.pos++; // first element; ARR_START consumes no stream entries
					for (idx_t e = 0; e < entry.length && element.pos < end_pos; e++) {
						if (element_fmt.validity.RowIsValid(element_fmt.sel->get_index(entry.offset + e))) {
							placeholders.insert(element.pos);
						}
						SkipValueFast(view, element);
					}
				}
			}
			path.clear();
			if (style == JsonoEntriesKeyStyle::JsonPath) {
				path.push_back('$');
			}
			JsonoCursor cursor;
			EntriesWalkSink walk(path, sink, cursor, placeholders.empty() ? nullptr : &placeholders);
			WalkJsonoValue(view, cursor, walk, 0);
		} else if (shreds.empty()) {
			SetListRowNull(result, row);
			continue;
		}
		for (idx_t f = 0; f < shreds.size(); f++) {
			auto &lane = lanes[f];
			auto idx = lane.fmt.sel->get_index(row);
			if (!lane.fmt.validity.RowIsValid(idx)) {
				continue; // a NULL scalar shred or a NULL array list emits nothing
			}
			auto &base_key = style == JsonoEntriesKeyStyle::JsonPath ? shreds[f].key_jsonpath : shreds[f].key_dotted;
			switch (lane.kind) {
			case ShredKind::Scalar: {
				auto value = FormatShredValue(lane.fmt, idx, lane.scalar_kind, sink.holder, shred_scratch);
				sink.AppendText(nonstd::string_view(base_key.data(), base_key.size()), false, value);
				break;
			}
			case ShredKind::Array: {
				// Expand each element's lifted subfields into `<base>[i].<subfield>` leaves. A NULL
				// element struct or absent subfield (a non-object element, a missing/explicit-null/
				// type-mismatched value) is skipped here — it stays in the residual skeleton, which the
				// walk above already emitted, so the union matches a plain parse.
				auto entry = UnifiedVectorFormat::GetData<list_entry_t>(lane.fmt)[idx];
				path.assign(base_key.begin(), base_key.end());
				for (idx_t e = 0; e < entry.length; e++) {
					auto saved_index = path.size();
					AppendIndexSegment(path, e, style);
					for (idx_t j = 0; j < lane.sub_fmt.size(); j++) {
						auto &sub_fmt = lane.sub_fmt[j];
						auto sub_idx = sub_fmt.sel->get_index(entry.offset + e);
						if (!sub_fmt.validity.RowIsValid(sub_idx)) {
							continue;
						}
						auto saved_key = path.size();
						auto &sub_key = shreds[f].subfield_keys[j];
						AppendKeySegment(path, nonstd::string_view(sub_key.data(), sub_key.size()), style);
						auto value = FormatShredValue(sub_fmt, sub_idx, lane.sub_kind[j], sink.holder, shred_scratch);
						sink.AppendText(nonstd::string_view(path.data(), path.size()), false, value);
						path.resize(saved_key);
					}
					path.resize(saved_index);
				}
				break;
			}
			case ShredKind::ScalarArray: {
				// Expand each lifted element into a `<base>[i]` leaf (value = the element's text). A NULL
				// slot is a kept element (non-conforming / null / object / array) that stays in the residual
				// skeleton the walk already emitted, so the union matches a plain parse. The single element
				// value lane lives at sub_fmt[0]/sub_kind[0] (see InitShredLanes).
				auto entry = UnifiedVectorFormat::GetData<list_entry_t>(lane.fmt)[idx];
				auto &element_fmt = lane.sub_fmt[0];
				path.assign(base_key.begin(), base_key.end());
				for (idx_t e = 0; e < entry.length; e++) {
					auto element_idx = element_fmt.sel->get_index(entry.offset + e);
					if (!element_fmt.validity.RowIsValid(element_idx)) {
						continue;
					}
					auto saved_index = path.size();
					AppendIndexSegment(path, e, style);
					auto value =
					    FormatShredValue(element_fmt, element_idx, lane.sub_kind[0], sink.holder, shred_scratch);
					sink.AppendText(nonstd::string_view(path.data(), path.size()), false, value);
					path.resize(saved_index);
				}
				break;
			}
			}
		}
		FinishListRow(result, row, start, sink.next_child - start);
	}
}

//===--------------------------------------------------------------------===//
// jsono_members: one record per member of every object reached through objects only
//===--------------------------------------------------------------------===//

// Output sink for jsono_members. Like EntriesSink it resolves the LIST child vectors once per
// execute and refreshes the data pointers only when a capacity grow moves them. It also owns the
// per-row walk state: the member's path in both key styles and `text`, the JSON text of the row.
//
// A member's value is a slice of `text`: the text of an object contains the texts of all its
// members, so the row is rendered once and every record of the row points into that one render.
// `values` holds one slice per record of the row, in record order, as offsets while `text` still
// grows: record i of the row is list child `row_start + i`, where `row_start` is the size of the
// LIST when the row begins. FinishRow copies `text` into the value child's heap once, resolves the
// slices against the copy and closes the LIST row.
struct MembersSink {
	struct ValueSlice {
		size_t offset;
		size_t size;
	};

	Vector &list;
	Vector *path_vec;
	Vector *key_vec;
	Vector *value_vec;
	string_t *path_data;
	string_t *key_data;
	int64_t *depth_data;
	string_t *type_data;
	int64_t *leaves_data;
	string_t *value_data;
	idx_t capacity;
	idx_t row_start;
	std::string path;
	std::string dotted_path;
	// Prints a double's text in a member's JSON text.
	ConvertedJSONHolder holder;
	std::string text;
	std::vector<ValueSlice> values;

	MembersSink(Vector &list_p, Allocator &allocator)
	    : list(list_p), capacity(ListVector::GetListCapacity(list_p)), row_start(0), holder(allocator) {
		auto &struct_entries = StructVector::GetEntries(ListVector::GetChildMutable(list_p));
		path_vec = &struct_entries[0];
		key_vec = &struct_entries[1];
		value_vec = &struct_entries[5];
		ResolveData();
	}

	void ResolveData() {
		auto &struct_entries = StructVector::GetEntries(ListVector::GetChildMutable(list));
		path_data = FlatVector::GetDataMutable<string_t>(*path_vec);
		key_data = FlatVector::GetDataMutable<string_t>(*key_vec);
		depth_data = FlatVector::GetDataMutable<int64_t>(struct_entries[2]);
		type_data = FlatVector::GetDataMutable<string_t>(struct_entries[3]);
		leaves_data = FlatVector::GetDataMutable<int64_t>(struct_entries[4]);
		value_data = FlatVector::GetDataMutable<string_t>(*value_vec);
	}

	void BeginRow() {
		row_start = ListVector::GetListSize(list);
		path.assign("$");
		dotted_path.clear();
		text.clear();
		values.clear();
	}

	// Open the record of the member `path` / `dotted_path` name and return its index in the row; its
	// value text starts at the end of `text`. The record is closed after the member's value is
	// walked, which may open more.
	size_t BeginMember(size_t depth) {
		auto member = values.size();
		auto child_row = row_start + member;
		if (child_row >= capacity) {
			EnsureListCapacity(list, child_row + 1);
			capacity = ListVector::GetListCapacity(list);
			ResolveData();
		}
		auto key = DottedKey(dotted_path);
		path_data[child_row] = StringVector::AddString(*path_vec, path.data(), path.size());
		key_data[child_row] = StringVector::AddString(*key_vec, key.data(), key.size());
		depth_data[child_row] = UnsafeNumericCast<int64_t>(depth);
		values.push_back({text.size(), 0});
		return member;
	}

	// `type_name` is one of jsono_type's names: a constant, so the record's string_t copies its bytes
	// or points at them, and the heap of the type child stays empty.
	void EndMember(size_t member, nonstd::string_view type_name, idx_t leaves) {
		auto child_row = row_start + member;
		type_data[child_row] = string_t(type_name.data(), UnsafeNumericCast<uint32_t>(type_name.size()));
		leaves_data[child_row] = UnsafeNumericCast<int64_t>(leaves);
		values[member].size = text.size() - values[member].offset;
	}

	// Store the values of the row's records and close LIST row `row` over them.
	void FinishRow(idx_t row) {
		// The slices index one stored copy of `text`, which is one string.
		if (text.size() > string_t::MAX_STRING_SIZE) {
			throw InvalidInputException("jsono_members: the JSON text of the members exceeds the maximum string size");
		}
		// A text short enough to live inside a string_t is not copied to the heap: `stored` holds its
		// bytes, and every slice of it is as short and copies them.
		auto stored = StringVector::AddString(*value_vec, text.data(), text.size());
		auto base = stored.GetData();
		for (idx_t i = 0; i < values.size(); i++) {
			value_data[row_start + i] = ZeroCopyHeapText(nonstd::string_view(base + values[i].offset, values[i].size));
		}
		FinishListRow(list, row, row_start, values.size());
	}
};

// Walk the members of the object at `cursor` (advancing it past the object), emit a record for
// each and return the object's leaf count. A member object recurses, an array is rendered whole by
// the shared to_json render and never entered — the same boundary as whole_json. `depth` is the
// number of path steps down to the object, 0 for the document root.
//
// The root object is no member, so nothing reads its own text: its braces and keys are not
// rendered, and `text` holds just the values of the root members back to back.
idx_t WalkJsonoMembers(const JsonoView &view, JsonoCursor &cursor, MembersSink &sink, size_t depth) {
	if (depth > JSONO_MAX_NESTING_DEPTH) {
		throw InvalidInputException("JSONO nesting depth exceeds maximum of %llu",
		                            (unsigned long long)JSONO_MAX_NESTING_DEPTH);
	}
	JsonTextSink object_text(sink.holder, sink.text);
	bool render_object = depth > 0;
	if (render_object) {
		object_text.BeginObject();
	}
	idx_t leaves = 0;
	WalkJsonoObjectMembers(view, cursor, [&](nonstd::string_view key, size_t index) {
		if (render_object) {
			object_text.BeginMember(key, index);
		}
		auto saved_path = sink.path.size();
		auto saved_dotted_path = sink.dotted_path.size();
		AppendKeySegment(sink.path, key, JsonoEntriesKeyStyle::JsonPath);
		AppendKeySegment(sink.dotted_path, key, JsonoEntriesKeyStyle::Dotted);
		auto member = sink.BeginMember(depth + 1);
		nonstd::string_view type_name;
		idx_t member_leaves;
		switch (SlotTag(view.SlotAt(cursor.pos))) {
		case tag::OBJ_START:
			type_name = JSONO_OBJECT_TYPE_NAME;
			member_leaves = WalkJsonoMembers(view, cursor, sink, depth + 1);
			break;
		case tag::ARR_START:
			type_name = JSONO_ARRAY_TYPE_NAME;
			AppendJsonValueText(view, cursor, sink.holder, sink.text, depth + 1);
			member_leaves = 1;
			break;
		default: {
			auto scalar = DecodeScalarAt(view, cursor);
			type_name = JsonoScalarTypeName(scalar.kind);
			AppendScalarJsonText(scalar, sink.holder, sink.text);
			member_leaves = scalar.kind == JsonoScalarKind::Null ? 0 : 1;
			break;
		}
		}
		sink.EndMember(member, type_name, member_leaves);
		leaves += member_leaves;
		sink.path.resize(saved_path);
		sink.dotted_path.resize(saved_dotted_path);
	});
	if (render_object) {
		object_text.EndObject();
	}
	return leaves;
}

void JsonoMembersExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto count = args.size();
	// Whole-document reader: after the bind reconstruct cast the input is plain JSONO, so a manifest
	// entry would be a row narrowed by a raw struct cast and fails loud on read.
	JsonoRowReader reader;
	reader.Init(args.data[0]);

	result.SetVectorType(VectorType::FLAT_VECTOR);
	ListVector::SetListSize(result, 0);
	MembersSink sink(result, JsonoYyjsonAllocator(state));

	JsonoView view;
	for (idx_t row = 0; row < count; row++) {
		JsonoBlobRow blob;
		if (reader.Read(row, blob, view) != JsonoRowState::Value) {
			SetListRowNull(result, row);
			continue;
		}
		JsonoCursor cursor;
		auto root_slot = view.SlotAt(cursor.pos);
		switch (SlotTag(root_slot)) {
		case tag::OBJ_START:
			sink.BeginRow();
			WalkJsonoMembers(view, cursor, sink, 0);
			sink.FinishRow(row);
			break;
		case tag::ARR_START:
			SetListRowNull(result, row); // an array root has no members: SQL NULL, like jsono_keys
			break;
		default:
			// A scalar or JSON null root: SQL NULL too. Skipping it fails loud on a slot that is no value.
			SkipValueFastFromSlot(view, root_slot, cursor);
			SetListRowNull(result, row);
			break;
		}
	}
}

} // namespace

void RegisterJsonoEntries(ExtensionLoader &loader) {
	auto entry_type =
	    LogicalType::LIST(LogicalType::STRUCT({{"key", LogicalType::VARCHAR}, {"value", LogicalType::VARCHAR}}));
	// The input is ANY so a shredded jsono struct (whose type varies by shred set) also
	// binds; JsonoEntriesBind validates it is JSONO or shredded and collects the shreds.
	ScalarFunctionSet set("jsono_entries");
	// SPECIAL_HANDLING so a NULL named-arg constant (key_style/array_style) reaches the bind validator
	// instead of folding the whole call to NULL (DEFAULT_NULL_HANDLING short-circuits any NULL constant
	// argument before bind). Execute already handles NULL input rows per-row, so this changes only the
	// bind-time fold, not the output of any valid call.
	ScalarFunction f({}, entry_type, JsonoEntriesExecute, JsonoEntriesBind);
	f.SetResolveTypesCallback(JsonoResolveJsonoArg0Types<false>);
	f.GetSignature()
	    .AddParameter(LogicalType::ANY)
	    .AddParameter("key_style", LogicalType::VARCHAR, Value("jsonpath"))
	    .AddParameter("array_style", LogicalType::VARCHAR, Value("indexed_elements"));
	f.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	f.SetFallible();
	set.AddFunction(f);
	loader.RegisterFunction(set);

	auto member_type = LogicalType::LIST(LogicalType::STRUCT({{"path", LogicalType::VARCHAR},
	                                                          {"key", LogicalType::VARCHAR},
	                                                          {"depth", LogicalType::BIGINT},
	                                                          {"type", LogicalType::VARCHAR},
	                                                          {"leaves", LogicalType::BIGINT},
	                                                          {"value", LogicalType::JSON()}}));
	ScalarFunction fun("jsono_members", {LogicalType::ANY}, member_type, JsonoMembersExecute);
	// arg0 is ANY so a shredded jsono struct (whose type varies by shred set) also binds. A shredded
	// value resolves to plain JSONO (the binder inserts the lossless reconstruct cast), so the walk
	// reads whole logical values and never touches shred lanes — the route whole_json takes for the
	// same array boundary.
	fun.SetResolveTypesCallback(JsonoResolveJsonoArg0Types<true>);
	fun.SetFallible();
	loader.RegisterFunction(fun);
}

} // namespace duckdb
