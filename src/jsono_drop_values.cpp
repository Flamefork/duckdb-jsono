#include "jsono.hpp"
#include "jsono_copy.hpp"
#include "jsono_dom.hpp"
#include "jsono_equal.hpp"
#include "jsono_extension.hpp"
#include "jsono_locate.hpp"
#include "jsono_merge_core.hpp"
#include "jsono_path.hpp"
#include "jsono_reader.hpp"
#include "jsono_reconstruct.hpp"
#include "jsono_row_read.hpp"
#include "jsono_scalar_write.hpp"
#include "jsono_shred.hpp"
#include "jsono_trie.hpp"
#include "jsono_writer.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/list_vector.hpp"
#include "duckdb/common/vector/struct_vector.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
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
using namespace duckdb_yyjson;

constexpr const char *DROP_VALUES = "jsono_drop_values";
constexpr idx_t NO_NODE = DConstants::INVALID_INDEX;

// The list's scalars as lane values, one bucket per lane type: a lane value equals a list scalar
// exactly when the scalar fits the lane type (the shred writer's lift gate) and the lane holds what
// the writer stores for it, or, in a DOUBLE lane, when the scalar is the text of the lane's double.
// Written by the shred writer, compared by jsono_diff's lane equality.
struct LaneCandidates {
	struct Bucket {
		unique_ptr<Vector> values;
		UnifiedVectorFormat fmt;
	};
	static constexpr idx_t PRIMITIVE_COUNT = idx_t(JsonoScalarPrimitive::Boolean) + 1;
	Bucket buckets[PRIMITIVE_COUNT];

	LaneCandidates(const vector<JsonoScalar> &scalars, ConvertedJSONHolder &holder) {
		for (idx_t p = 0; p < PRIMITIVE_COUNT; p++) {
			auto primitive = JsonoScalarPrimitive(p);
			auto &bucket = buckets[p];
			vector<JsonoScalar> fitting;
			for (auto &scalar : scalars) {
				JsonoScalar as_double;
				if (JsonoScalarFitsPrimitive(scalar, primitive)) {
					fitting.push_back(scalar);
				} else if (primitive == JsonoScalarPrimitive::Double &&
				           DoubleEqualTo(scalar, holder, as_double.double_value)) {
					as_double.kind = JsonoScalarKind::Double;
					fitting.push_back(as_double);
				}
			}
			bucket.values =
			    make_uniq<Vector>(JsonoScalarPrimitiveLogicalType(primitive), MaxValue<idx_t>(fitting.size(), 1));
			FlatVector::SetSize(*bucket.values, fitting.size());
			for (idx_t row = 0; row < fitting.size(); row++) {
				WriteJsonoFittingScalarLane(*bucket.values, row, fitting[row], primitive);
			}
			bucket.values->ToUnifiedFormat(bucket.fmt);
		}
	}

	bool Empty(JsonoScalarPrimitive primitive) const {
		return buckets[idx_t(primitive)].values->size() == 0;
	}

	bool ContainsDouble(double value) const {
		auto &bucket = buckets[idx_t(JsonoScalarPrimitive::Double)];
		auto values = UnifiedVectorFormat::GetData<double>(bucket.fmt);
		for (idx_t j = 0; j < bucket.values->size(); j++) {
			if (SameDoubleBits(values[bucket.fmt.sel->get_index(j)], value)) {
				return true;
			}
		}
		return false;
	}

	bool Contains(JsonoScalarPrimitive primitive, const UnifiedVectorFormat &fmt, idx_t idx) const {
		auto &bucket = buckets[idx_t(primitive)];
		auto size = bucket.values->size();
		for (idx_t j = 0; j < size; j++) {
			if (LaneValueEqual(primitive, fmt, idx, bucket.fmt, j)) {
				return true;
			}
		}
		return false;
	}
};

// The `values` argument, parsed once at bind into one JSONO array so its elements compare with the
// document's values by the same canonical encoding (jsono_diff's equality).
struct DropList {
	OwnedJsonoBlob blob;
	vector<JsonoCursor> scalars;    // element cursors into `blob`, JSON null included
	vector<JsonoCursor> containers; // non-empty objects and arrays
	bool empty_object = false;
	bool empty_array = false;
	shared_ptr<const LaneCandidates> lane_values;

	bool Empty() const {
		return scalars.empty() && containers.empty() && !empty_object && !empty_array;
	}
};

DropList ParseDropList(const string &text, ClientContext &context) {
	JSONAllocator parser(BufferAllocator::Get(context));
	yyjson_read_err err;
	auto doc = jsono_dom::ReadJsonoDoc(string_t(text), parser, err);
	if (!doc) {
		throw BinderException("%s: values is not valid JSON: %s", DROP_VALUES, err.msg);
	}
	auto root = yyjson_doc_get_root(doc);
	if (!yyjson_is_arr(root)) {
		throw BinderException("%s: values must be a JSON array of the values to drop, e.g. '[null, {}, \"\"]'",
		                      DROP_VALUES);
	}
	jsono_dom::DomJsonoBuilder builder;
	jsono_dom::EmitDomElement(root, builder);
	DropList list;
	SerializeBuilderToBlob(builder, list.blob);
	auto view = ViewOfBlob(list.blob);
	if (!view.ParseHeader()) {
		throw InternalException("%s: malformed values blob", DROP_VALUES);
	}
	vector<JsonoScalar> scalars;
	JsonoCursor cursor;
	auto end_pos = ReadArrayEndPos(view, cursor.pos);
	cursor.pos++;
	while (cursor.pos < end_pos) {
		auto value_tag = SlotTag(view.SlotAt(cursor.pos));
		if (value_tag == tag::OBJ_START) {
			if (ReadObjectLayout(view, cursor.pos).key_count == 0) {
				list.empty_object = true;
			} else {
				list.containers.push_back(cursor);
			}
		} else if (value_tag == tag::ARR_START) {
			if (ReadArrayEndPos(view, cursor.pos) == cursor.pos + 1) {
				list.empty_array = true;
			} else {
				list.containers.push_back(cursor);
			}
		} else {
			list.scalars.push_back(cursor);
			JsonoCursor scalar_cursor = cursor;
			scalars.push_back(DecodeScalarAt(view, scalar_cursor));
		}
		SkipValueFast(view, cursor);
	}
	ConvertedJSONHolder holder(BufferAllocator::Get(context));
	list.lane_values = make_shared_ptr<LaneCandidates>(scalars, holder);
	return list;
}

// The scalar lanes of a shredded input arranged by path, so the residual walk knows at each object
// which lanes live below it. A lane is the only content of an object the residual does not show:
// `{"utm":{}}` in the residual with a live `$.utm.source` lane is not an empty object. The trie lanes
// are numbered by `t` (an index into `lanes`), and every node's subtree is one slice of `order`.
struct DropLaneTrie {
	JsonoTrie trie;
	vector<idx_t> lanes;       // t -> lane index f in the shred set
	vector<idx_t> order;       // t in depth-first order
	vector<idx_t> range_begin; // node -> its subtree's slice of `order`
	vector<idx_t> range_end;

	void Build(const vector<ShredField> &fields) {
		trie.Reset();
		lanes.clear();
		for (idx_t f = 0; f < fields.size(); f++) {
			if (fields[f].kind == ShredKind::Scalar) {
				lanes.push_back(f);
			}
		}
		for (idx_t t = 0; t < lanes.size(); t++) {
			auto leaf = trie.WalkToLeaf(fields[lanes[t]].steps);
			trie.nodes[leaf].scalar_leaves.push_back(t);
		}
		trie.SortEdges();
		order.clear();
		range_begin.assign(trie.nodes.size(), 0);
		range_end.assign(trie.nodes.size(), 0);
		Number(0);
	}

	idx_t Child(idx_t node, nonstd::string_view key) const {
		if (node == NO_NODE) {
			return NO_NODE;
		}
		auto &edges = trie.nodes[node].key_edges;
		auto it =
		    std::lower_bound(edges.begin(), edges.end(), key, [](const JsonoTrieEdge &edge, nonstd::string_view k) {
			    return edge.key.compare(0, edge.key.size(), k.data(), k.size()) < 0;
		    });
		if (it == edges.end() || it->key.compare(0, it->key.size(), key.data(), key.size()) != 0) {
			return NO_NODE;
		}
		return it->child;
	}

private:
	void Number(idx_t node) {
		range_begin[node] = order.size();
		for (auto t : trie.nodes[node].scalar_leaves) {
			order.push_back(t);
		}
		for (auto &edge : trie.nodes[node].key_edges) {
			Number(edge.child);
		}
		range_end[node] = order.size();
	}
};

// One row's lane state for the residual walk of a shredded row; absent for a plain document, where
// the walk tracks no trie node at all.
struct DropRowLanes {
	const DropLaneTrie *trie = nullptr;
	const uint8_t *live = nullptr; // per trie lane: the lane holds a value after the drop
	uint8_t *dropped = nullptr;    // per trie lane: the walk dropped the member at or above its path
};

// Scratch the walk reuses across rows.
struct DropWalkScratch {
	explicit DropWalkScratch(Allocator &allocator) : holder(allocator) {
	}

	// Prints a double's text for number equality (ScalarEqual).
	ConvertedJSONHolder holder;
	// Per value position of the row: 0 undecided, 1 the member stays, 2 it is dropped.
	std::vector<uint8_t> survival;
};

// The drop walk over one document: which members survive and the result emit, in one walk of the
// document that also tells whether the row changed (each object decides its members before it writes
// them, as the strip does). Objects go through the object skeleton of the IGNORE NULLS strip of
// jsono_group_merge (EmitObjectFiltered) with the walk's own member filter: a member survives unless
// its value, after the walk processed it, equals a list value. Unlike the strip, the walk descends into
// arrays, without removing elements.
class DropWalker {
public:
	DropWalker(const DropList &list, const JsonoView &list_view, DropWalkScratch &scratch)
	    : list(list), list_view(list_view), scratch(scratch),
	      // With `{}` or a non-empty container in the list, a member's survival depends on its processed
	      // content: the walk asks about a value again from every object above it, so the answer is kept.
	      memoize(list.empty_object || !list.containers.empty()) {
	}

	DropRowLanes lanes;

	idx_t Root() const {
		return lanes.trie ? 0 : NO_NODE;
	}

	// Emit the row's document at `view` with every matching member dropped. Returns whether a member
	// was dropped: a row where nothing matched keeps its stored bytes.
	bool EmitRow(const JsonoView &view, JsonoBuilder &builder) {
		if (memoize) {
			scratch.survival.assign(view.Slots(), 0);
		}
		changed = false;
		builder.Reset();
		JsonoCursor cursor;
		Emit(view, cursor, builder, Root(), 0);
		return changed;
	}

private:
	const DropList &list;
	const JsonoView &list_view;
	DropWalkScratch &scratch;
	bool memoize;
	bool changed = false;

	// Emit the value at `cursor` with every matching member dropped, advancing `cursor` past it.
	void Emit(const JsonoView &view, JsonoCursor &cursor, JsonoBuilder &builder, idx_t node, size_t depth) {
		if (depth > JSONO_MAX_NESTING_DEPTH) {
			throw InvalidInputException("JSONO nesting depth exceeds maximum of %llu",
			                            (unsigned long long)JSONO_MAX_NESTING_DEPTH);
		}
		auto value_tag = SlotTag(view.SlotAt(cursor.pos));
		if (value_tag == tag::OBJ_START) {
			EmitObject(view, cursor, builder, node, depth);
			return;
		}
		if (value_tag == tag::ARR_START) {
			auto end_pos = ReadArrayEndPos(view, cursor.pos);
			builder.EmitArrayStart();
			cursor.pos++;
			while (cursor.pos < end_pos) {
				Emit(view, cursor, builder, NO_NODE, depth + 1);
			}
			builder.EmitArrayEnd();
			cursor.pos = end_pos + 1;
			return;
		}
		EmitScalarVerbatim(view, cursor, builder);
	}

	idx_t Child(idx_t node, const JsonoView &view, const ObjectLayout &layout, size_t i) const {
		if (node == NO_NODE) {
			return NO_NODE;
		}
		return lanes.trie->Child(node, ObjectKeyAtRank(view, layout, i));
	}

	bool LiveLaneBelow(idx_t node) const {
		if (node == NO_NODE) {
			return false;
		}
		auto &trie = *lanes.trie;
		for (idx_t k = trie.range_begin[node]; k < trie.range_end[node]; k++) {
			if (lanes.live[trie.order[k]]) {
				return true;
			}
		}
		return false;
	}

	void MarkDropped(idx_t node) {
		if (node == NO_NODE) {
			return;
		}
		auto &trie = *lanes.trie;
		for (idx_t k = trie.range_begin[node]; k < trie.range_end[node]; k++) {
			lanes.dropped[trie.order[k]] = 1;
		}
	}

	// Whether the member value at `cursor` stays: its value after the walk processed it equals no list
	// value.
	bool Survives(const JsonoView &view, const JsonoCursor &cursor, idx_t node) {
		if (!memoize) {
			return Decide(view, cursor, node);
		}
		// `survival` is sized once per row, so the reference outlives the nested decisions.
		auto &known = scratch.survival[cursor.pos];
		if (known == 0) {
			known = Decide(view, cursor, node) ? 1 : 2;
		}
		return known == 1;
	}

	// A scalar is unchanged by the walk; an object empties when none of its members stay and no live
	// lane is below it; an array keeps its length.
	bool Decide(const JsonoView &view, const JsonoCursor &cursor, idx_t node) {
		auto slot = view.SlotAt(cursor.pos);
		auto value_tag = SlotTag(slot);
		if (value_tag == tag::OBJ_START) {
			if (list.empty_object && !ObjectHasContent(view, cursor, node)) {
				return false;
			}
			return list.containers.empty() || !ProcessedEqualsContainer(view, cursor, node);
		}
		if (value_tag == tag::ARR_START) {
			if (list.empty_array && ReadArrayEndPos(view, cursor.pos) == cursor.pos + 1) {
				return false;
			}
			return list.containers.empty() || !ProcessedEqualsContainer(view, cursor, node);
		}
		if (IsDoubleSlot(slot)) {
			// The list's numbers equal to a double by text are the DOUBLE lane candidates, found once at bind.
			return !list.lane_values->ContainsDouble(DoubleOfBits(view.NumAt(cursor.num_cursor)));
		}
		for (auto &item : list.scalars) {
			if (ScalarEqual(list_view, item, view, cursor, scratch.holder)) {
				return false;
			}
		}
		return true;
	}

	bool ObjectHasContent(const JsonoView &view, const JsonoCursor &cursor, idx_t node) {
		if (LiveLaneBelow(node)) {
			return true;
		}
		auto layout = ReadObjectLayout(view, cursor.pos);
		JsonoCursor value_cursor = cursor;
		value_cursor.pos = layout.value_start;
		for (size_t i = 0; i < layout.key_count; i++) {
			if (Survives(view, value_cursor, Child(node, view, layout, i))) {
				return true;
			}
			SkipValueFast(view, value_cursor);
		}
		return false;
	}

	// A non-empty container in the list compares with the member's processed value. Only a plain
	// document reaches here: a shredded input with such a list takes the reconstruct path, where the
	// lanes are already back in the document.
	bool ProcessedEqualsContainer(const JsonoView &view, const JsonoCursor &cursor, idx_t node) {
		if (node != NO_NODE) {
			throw InternalException("%s: container comparison on the lane walk", DROP_VALUES);
		}
		for (auto &item : list.containers) {
			if (ProcessedEqual(item, view, cursor, 0)) {
				return true;
			}
		}
		return false;
	}

	// Whether the value at `cursor`, as the walk emits it, equals the list value at `item`. It reads the
	// document in place and skips the members the walk drops, deciding each once through Survives, so
	// nothing is built; a mismatch stops the comparison. Equality is ValueEqual's: canonical documents
	// keep keys sorted, so equal objects list equal keys in the same order.
	bool ProcessedEqual(const JsonoCursor &item, const JsonoView &view, const JsonoCursor &cursor, size_t depth) {
		if (depth > JSONO_MAX_NESTING_DEPTH) {
			throw InvalidInputException("JSONO nesting depth exceeds maximum of %llu",
			                            (unsigned long long)JSONO_MAX_NESTING_DEPTH);
		}
		auto item_tag = SlotTag(list_view.SlotAt(item.pos));
		auto value_tag = SlotTag(view.SlotAt(cursor.pos));
		if (item_tag == tag::OBJ_START) {
			if (value_tag != tag::OBJ_START) {
				return false;
			}
			auto item_layout = ReadObjectLayout(list_view, item.pos);
			auto layout = ReadObjectLayout(view, cursor.pos);
			JsonoCursor item_value = item;
			item_value.pos = item_layout.value_start;
			JsonoCursor value = cursor;
			value.pos = layout.value_start;
			size_t matched = 0;
			for (size_t i = 0; i < layout.key_count; i++) {
				if (Survives(view, value, NO_NODE)) {
					if (matched == item_layout.key_count ||
					    ObjectKeyAtRank(view, layout, i) != ObjectKeyAtRank(list_view, item_layout, matched) ||
					    !ProcessedEqual(item_value, view, value, depth + 1)) {
						return false;
					}
					SkipValueFast(list_view, item_value);
					matched++;
				}
				SkipValueFast(view, value);
			}
			return matched == item_layout.key_count;
		}
		if (item_tag == tag::ARR_START) {
			if (value_tag != tag::ARR_START) {
				return false;
			}
			auto item_end = ReadArrayEndPos(list_view, item.pos);
			auto end = ReadArrayEndPos(view, cursor.pos);
			JsonoCursor item_element = item;
			item_element.pos++;
			JsonoCursor element = cursor;
			element.pos++;
			while (item_element.pos < item_end && element.pos < end) {
				if (!ProcessedEqual(item_element, view, element, depth + 1)) {
					return false;
				}
				SkipValueFast(list_view, item_element);
				SkipValueFast(view, element);
			}
			return item_element.pos == item_end && element.pos == end;
		}
		if (value_tag == tag::OBJ_START || value_tag == tag::ARR_START) {
			return false;
		}
		return ScalarEqual(list_view, item, view, cursor, scratch.holder);
	}

	// The walk's member filter for one object at trie `node`: a member stays when Survives says so; a
	// member left out takes the lanes below it along and marks the row changed.
	struct MemberFilter {
		DropWalker &walker;
		idx_t node;

		bool Keep(const JsonoView &view, const ObjectLayout &layout, size_t i, const JsonoCursor &value_cursor) {
			return walker.Survives(view, value_cursor, walker.Child(node, view, layout, i));
		}
		void EmitKept(const JsonoView &view, const ObjectLayout &layout, size_t i, JsonoCursor &value_cursor,
		              JsonoBuilder &builder, size_t depth) {
			walker.Emit(view, value_cursor, builder, walker.Child(node, view, layout, i), depth);
		}
		void OnDropped(const JsonoView &view, const ObjectLayout &layout, size_t i) {
			walker.MarkDropped(walker.Child(node, view, layout, i));
			walker.changed = true;
		}
	};

	void EmitObject(const JsonoView &view, JsonoCursor &cursor, JsonoBuilder &builder, idx_t node, size_t depth) {
		MemberFilter filter {*this, node};
		cursor = EmitObjectFiltered(view, cursor, builder, filter, depth);
	}
};

// An object-array lane of the input and the element subfields whose type some list scalar fits: only
// those can hold a list value.
struct DropObjectArrayLane {
	idx_t field = 0;
	vector<idx_t> subfields;
};

struct DropValuesBindData : public FunctionData {
	string values_text;
	DropList list;
	// Shredded input only. `write` is the input's lanes as a shred set in canonical order: the lane path
	// reads it for the manifest and spill ranks, the reconstruct path shreds again by it into
	// `canonical_type` and casts by name to the input's own type when the two differ in field order.
	bool shredded = false;
	ShredWriteSet write;
	LogicalType canonical_type;
	// The lane path edits the lanes in place, so it needs a list it can decide lane by lane: no
	// non-empty container (its comparison needs the whole processed member, lanes included) and no `[]`
	// beside an array lane (an empty array keeps its skeleton in the residual and its lane, which would
	// both have to go).
	bool lane_path = false;
	vector<idx_t> field_index; // lane f -> its field in the input's `shreds` struct
	DropLaneTrie trie;
	vector<DropObjectArrayLane> object_array_lanes;

	unique_ptr<FunctionData> Copy() const override {
		return make_uniq<DropValuesBindData>(*this);
	}
	bool Equals(const FunctionData &other_p) const override {
		return values_text == other_p.Cast<DropValuesBindData>().values_text;
	}
};

struct DropValuesLocalState : public FunctionLocalState {
	explicit DropValuesLocalState(Allocator &allocator) : walk(allocator) {
	}

	JsonoBuilder builder;
	DropWalkScratch walk;
	// Manifest signatures of the input type and of the plain type the reconstruct path reads, kept
	// apart so neither evicts the other on every chunk.
	JsonoShredSignatures input_signatures;
	JsonoShredSignatures plain_signatures;
	std::vector<uint8_t> live;
	std::vector<uint8_t> nulled;
	std::vector<uint8_t> dropped;
	std::string manifest;

	static unique_ptr<FunctionLocalState> Init(ExpressionState &state, const BoundFunctionExpression &expr,
	                                           FunctionData *bind_data) {
		(void)expr;
		(void)bind_data;
		return make_uniq<DropValuesLocalState>(JsonoYyjsonAllocator(state));
	}
};

// Whether the marker and every spill column of a shredded type can hold a BIGINT.
bool ReservedFieldsHoldBigint(const LogicalType &type) {
	for (auto &field : StructType::GetChildTypes(JsonoShredsStructType(type))) {
		auto &name = field.first.GetIdentifierName();
		if (name != JsonoShredSetName() && !JsonoIsShredSpillName(name)) {
			continue;
		}
		auto id = field.second.id();
		if (id != LogicalTypeId::BIGINT && id != LogicalTypeId::HUGEINT) {
			return false;
		}
	}
	return true;
}

// Whether two STRUCT types have the same fields, names and types, in any order.
bool SameFieldsInAnyOrder(const LogicalType &a, const LogicalType &b) {
	auto sorted = [](const LogicalType &type) {
		auto fields = StructType::GetChildTypes(type);
		std::sort(fields.begin(), fields.end(),
		          [](const std::pair<Identifier, LogicalType> &x, const std::pair<Identifier, LogicalType> &y) {
			          return x.first.GetIdentifierName() < y.first.GetIdentifierName();
		          });
		return fields;
	};
	return sorted(a) == sorted(b);
}

unique_ptr<FunctionData> JsonoDropValuesBind(BindScalarFunctionInput &input) {
	auto &context = input.GetClientContext();
	auto &bound_function = input.GetBoundFunction();
	auto &arguments = input.GetArguments();
	auto &values_arg = *arguments[1];
	if (values_arg.HasParameter()) {
		throw ParameterNotResolvedException();
	}
	if (!values_arg.IsFoldable()) {
		throw BinderException("%s: values must be a constant JSON array, e.g. '[null, {}, \"\"]'", DROP_VALUES);
	}
	auto values = ExpressionExecutor::EvaluateScalar(context, values_arg);
	if (values.IsNull()) {
		throw BinderException("%s: values must be a non-NULL JSON array of the values to drop, e.g. '[null, {}, \"\"]'",
		                      DROP_VALUES);
	}
	auto bind_data = make_uniq<DropValuesBindData>();
	bind_data->values_text = values.ToString();
	bind_data->list = ParseDropList(bind_data->values_text, context);
	bound_function.GetArguments()[1] = LogicalType::VARCHAR;

	auto value_type = JsonoResolveJsonoArgument(context, *arguments[0], DROP_VALUES, false);
	bound_function.GetArguments()[0] = value_type;
	bound_function.SetReturnType(value_type);
	// JsonoResolveJsonoArgument returns a recognized layout: the shredded type it reads or plain JSONO.
	JsonoLayoutType layout;
	TryParseJsonoLayoutType(value_type, layout);
	if (layout.kind != JsonoLayoutKind::Shredded) {
		return std::move(bind_data);
	}
	vector<std::pair<string, LogicalType>> shreds;
	for (auto &shred : JsonoSortedShreds(layout.shreds)) {
		shreds.emplace_back(shred.first.GetIdentifierName(), shred.second);
	}
	bind_data->canonical_type = JsonoCanonicalShreddedType(layout.shreds, DROP_VALUES);
	bind_data->shredded = true;
	bind_data->write = JsonoBuildShredWriteSet(shreds);
	// A reserved field narrower than BIGINT, which only a hand-written cast gives, cannot hold the
	// result's set hash: such an input gets the lanes' canonical type.
	if (!ReservedFieldsHoldBigint(value_type)) {
		bound_function.SetReturnType(bind_data->canonical_type);
	}

	auto &fields = bind_data->write.Fields();
	bool has_array_lane = false;
	for (auto &field : fields) {
		has_array_lane = has_array_lane || field.kind != ShredKind::Scalar;
	}
	auto &list = bind_data->list;
	// The lane path reads and writes the input's own `shreds` fields, so they must be the writer's for
	// these lanes. A set-operation merged type can list them in another order, which the lane path
	// handles by name, but also carry fewer spill columns than the lanes need; a generic value round
	// trip can widen the reserved fields to HUGEINT. Those inputs take the reconstruct path.
	bind_data->lane_path =
	    SameFieldsInAnyOrder(JsonoShredsStructType(value_type), JsonoShredsStructType(bind_data->canonical_type)) &&
	    list.containers.empty() && !(list.empty_array && has_array_lane);
	if (!bind_data->lane_path) {
		return std::move(bind_data);
	}
	auto &shreds_type = JsonoShredsStructType(value_type);
	for (idx_t f = 0; f < fields.size(); f++) {
		auto index = JsonoFindShredsFieldIndex(shreds_type, fields[f].lane_name);
		if (index == DConstants::INVALID_INDEX) {
			throw InternalException("%s: shred lane '%s' is missing from the input type", DROP_VALUES,
			                        fields[f].lane_name);
		}
		bind_data->field_index.push_back(index);
		if (fields[f].kind != ShredKind::Array) {
			continue;
		}
		DropObjectArrayLane lane;
		lane.field = f;
		for (idx_t s = 0; s < fields[f].subfields.size(); s++) {
			if (!list.lane_values->Empty(fields[f].subfields[s].primitive)) {
				lane.subfields.push_back(s);
			}
		}
		if (!lane.subfields.empty()) {
			bind_data->object_array_lanes.push_back(std::move(lane));
		}
	}
	bind_data->trie.Build(fields);
	return std::move(bind_data);
}

// Drop the matching members of every row of a plain JSONO `input` into `result`. A row where nothing
// matches keeps its stored bytes.
void DropPlainRows(Vector &input, idx_t count, const DropValuesBindData &bind_data, DropValuesLocalState &lstate,
                   Vector &result) {
	JsonoRowReader reader;
	reader.Init(input, lstate.plain_signatures);
	JsonoBodyWriter writer;
	writer.Init(result);
	auto list_view = ViewOfBlob(bind_data.list.blob);
	list_view.ParseHeader();
	DropWalker walker(bind_data.list, list_view, lstate.walk);
	JsonoView view;
	for (idx_t row = 0; row < count; row++) {
		JsonoBlobRow blob {};
		auto state = reader.Read(row, blob, view);
		if (state == JsonoRowState::Null) {
			writer.SetRowNull(row);
		} else if (state == JsonoRowState::Value && walker.EmitRow(view, lstate.builder)) {
			writer.WriteRow(row, lstate.builder);
		} else {
			JsonoWriteBlobRow(writer, row, blob);
		}
	}
}

// The reconstruct path for shredded rows: put the lanes back into the document, drop, shred again by
// the input's lanes.
void DropReconstructedRows(Vector &input, idx_t count, const DropValuesBindData &bind_data,
                           DropValuesLocalState &lstate, Vector &result) {
	Vector plain(JsonoType(), count);
	FlatVector::SetSize(plain, count);
	JsonoReconstructToPlain(input, count, plain);
	Vector dropped(JsonoType(), count);
	FlatVector::SetSize(dropped, count);
	DropPlainRows(plain, count, bind_data, lstate, dropped);
	if (result.GetType() == bind_data.canonical_type) {
		JsonoShredFromLayout(dropped, count, bind_data.write, result);
		return;
	}
	// A set-operation merged input lists the same lanes in another order: a reorder-only by-name cast.
	Vector canonical(bind_data.canonical_type, count);
	FlatVector::SetSize(canonical, count);
	JsonoShredFromLayout(dropped, count, bind_data.write, canonical);
	VectorOperations::DefaultCast(canonical, result, count);
}

// An object-array lane of the input, read for the rows of one chunk.
struct ObjectArrayLaneData {
	const DropObjectArrayLane *lane = nullptr;
	const ShredField *field = nullptr;
	UnifiedVectorFormat list_fmt;
	UnifiedVectorFormat element_fmt;
	vector<UnifiedVectorFormat> subfield_fmt; // in the element struct's order, as `field->subfields`
};

// Whether the lane holds a list value in some element subfield of `row`. The lane path leaves such rows
// to the reconstruct path: dropping there means editing the element structs and deciding whether the
// array still strips anything for the manifest.
bool ObjectArrayLaneMatches(const ObjectArrayLaneData &data, const LaneCandidates &values, idx_t row) {
	auto list_idx = data.list_fmt.sel->get_index(row);
	if (!data.list_fmt.validity.RowIsValid(list_idx)) {
		return false;
	}
	auto entry = UnifiedVectorFormat::GetData<list_entry_t>(data.list_fmt)[list_idx];
	for (idx_t e = entry.offset; e < entry.offset + entry.length; e++) {
		if (!data.element_fmt.validity.RowIsValid(data.element_fmt.sel->get_index(e))) {
			continue;
		}
		for (auto s : data.lane->subfields) {
			auto &fmt = data.subfield_fmt[s];
			auto idx = fmt.sel->get_index(e);
			if (fmt.validity.RowIsValid(idx) && values.Contains(data.field->subfields[s].primitive, fmt, idx)) {
				return true;
			}
		}
	}
	return false;
}

// Whether the residual still holds the parent object of a nested lane path. Without `{}` in the list
// the walk keeps every object, so the parent the input residual holds is the parent the result holds.
bool ResidualHoldsParent(const JsonoView &view, const vector<PathStep> &steps) {
	JsonoCursor cursor;
	return LocatePathPrefix(static_cast<RankCache *>(nullptr), 0, steps, steps.size() - 1, view, cursor) &&
	       SlotTag(view.SlotAt(cursor.pos)) == tag::OBJ_START;
}

// The lane path: a lane value equal to a list scalar becomes absent, the residual takes the same drop
// walk with the live lanes in view, and the row's manifest, spill bits and marker follow. Rows it
// cannot finish exactly go to the reconstruct path.
void DropShreddedRows(Vector &input, idx_t count, const DropValuesBindData &bind_data, DropValuesLocalState &lstate,
                      Vector &result) {
	// The lane path compares and carries lane values as the column holds them.
	JsonoRestoreWrittenLanes(input, count);
	// The lanes, marker and spill columns carry over; each row's body is written below.
	VectorOperations::Copy(JsonoShredsStructVector(input), JsonoShredsStructVectorMutable(result), count, 0, 0);
	auto &fields = bind_data.write.Fields();
	auto &model = bind_data.write.Model();
	auto &trie = bind_data.trie;
	auto &candidates = *bind_data.list.lane_values;
	auto lane_count = trie.lanes.size();

	vector<UnifiedVectorFormat> lane_fmt(lane_count);
	for (idx_t t = 0; t < lane_count; t++) {
		JsonoShredFieldVector(input, bind_data.field_index[trie.lanes[t]]).ToUnifiedFormat(lane_fmt[t]);
	}
	vector<ObjectArrayLaneData> object_array_lanes(bind_data.object_array_lanes.size());
	for (idx_t a = 0; a < object_array_lanes.size(); a++) {
		auto &data = object_array_lanes[a];
		data.lane = &bind_data.object_array_lanes[a];
		data.field = &fields[data.lane->field];
		auto &list_vec = JsonoShredFieldVector(input, bind_data.field_index[data.lane->field]);
		list_vec.ToUnifiedFormat(data.list_fmt);
		auto &element_vec = ListVector::GetChild(list_vec);
		element_vec.ToUnifiedFormat(data.element_fmt);
		auto &subfields = StructVector::GetEntries(element_vec);
		data.subfield_fmt.resize(subfields.size());
		for (idx_t s = 0; s < subfields.size(); s++) {
			subfields[s].ToUnifiedFormat(data.subfield_fmt[s]);
		}
	}

	// The input row's spill bits are its own only under per-row set identity (JsonoSpillReader): a
	// marker naming another set (a raw by-name cast, a set-operation branch) numbers its bits for that
	// set, and a word out of the set's domain marks a hand-built row. Such a row, when it changes, goes
	// to the reconstruct path, which recomputes the bits.
	JsonoSpillReader spill;
	spill.Init(input, fields.size());

	JsonoRowReader reader;
	reader.Init(input, lstate.input_signatures);
	JsonoBodyWriter writer;
	writer.Init(result);
	JsonoSpillStamp stamp;
	stamp.Init(result);
	vector<Vector *> lane_out(lane_count);
	for (idx_t t = 0; t < lane_count; t++) {
		lane_out[t] = &JsonoShredFieldVectorMutable(result, bind_data.field_index[trie.lanes[t]]);
	}

	lstate.live.assign(lane_count, 0);
	lstate.nulled.assign(lane_count, 0);
	lstate.dropped.assign(lane_count, 0);
	auto list_view = ViewOfBlob(bind_data.list.blob);
	list_view.ParseHeader();
	DropWalker walker(bind_data.list, list_view, lstate.walk);
	walker.lanes.trie = &trie;
	walker.lanes.live = lstate.live.data();
	walker.lanes.dropped = lstate.dropped.data();
	// Per lane f of the shred set: this row's lane value became absent. The manifest carry-over reads it
	// by f, as the write model indexes its lanes.
	vector<uint8_t> lane_nulled_by_field(fields.size(), 0);
	JsonoStrippedLanes stripped_lanes(model);
	vector<idx_t> reconstruct_rows;
	JsonoView view;
	for (idx_t row = 0; row < count; row++) {
		JsonoBlobRow blob {};
		auto state = reader.Read(row, blob, view);
		if (state == JsonoRowState::Null) {
			writer.SetRowNull(row);
			continue;
		}
		if (state != JsonoRowState::Value) {
			JsonoWriteBlobRow(writer, row, blob);
			continue;
		}
		bool any_nulled = false;
		bool parent_lost = false;
		for (idx_t t = 0; t < lane_count; t++) {
			auto &fmt = lane_fmt[t];
			auto idx = fmt.sel->get_index(row);
			bool valid = fmt.validity.RowIsValid(idx);
			auto &field = fields[trie.lanes[t]];
			bool nulled = valid && candidates.Contains(field.primitive, fmt, idx);
			lstate.nulled[t] = nulled ? 1 : 0;
			lstate.live[t] = valid && !nulled ? 1 : 0;
			any_nulled = any_nulled || nulled;
			// A nested lane that becomes absent leaves its parent object, unless the list drops empty
			// objects. The writer keeps that parent in the residual, but a residual that lacks it (the
			// overlay recreates a missing parent from a live lane) would lose it with the lane.
			parent_lost = parent_lost || (nulled && !bind_data.list.empty_object && field.steps.size() > 1 &&
			                              !ResidualHoldsParent(view, field.steps));
		}
		bool object_array_match = false;
		for (auto &data : object_array_lanes) {
			if (ObjectArrayLaneMatches(data, candidates, row)) {
				object_array_match = true;
				break;
			}
		}
		if (object_array_match || parent_lost) {
			reconstruct_rows.push_back(row);
			continue;
		}

		std::fill(lstate.dropped.begin(), lstate.dropped.end(), uint8_t(0));
		if (!walker.EmitRow(view, lstate.builder) && !any_nulled) {
			JsonoWriteBlobRow(writer, row, blob);
			continue;
		}
		if (!spill.RowBitsTrusted(row)) {
			reconstruct_rows.push_back(row);
			continue;
		}

		stamp.ResetRow();
		std::fill(lane_nulled_by_field.begin(), lane_nulled_by_field.end(), uint8_t(0));
		for (idx_t t = 0; t < lane_count; t++) {
			auto f = trie.lanes[t];
			if (lstate.nulled[t]) {
				FlatVector::SetNull(*lane_out[t], row, true);
				lane_nulled_by_field[f] = 1;
			}
			// A spill bit marks a value the residual holds at the lane path; it goes with that value.
			auto rank = model.spill_ranks[f];
			if (!lstate.dropped[t] && spill.Covers(rank) && spill.Bit(row, rank)) {
				stamp.SetBit(rank);
			}
		}
		stamp.StampRow(row);

		// The manifest keeps the input row's entries except those of the lanes that became absent.
		stripped_lanes.Clear();
		JsonoCarryShredManifest(reader.RowManifest(view), stripped_lanes,
		                        [&](idx_t f) { return !lane_nulled_by_field[f]; });
		const std::string *manifest = nullptr;
		if (!stripped_lanes.Empty()) {
			lstate.manifest.clear();
			JsonoAppendStrippedShredManifest(lstate.manifest, stripped_lanes);
			manifest = &lstate.manifest;
		}
		writer.WriteRow(row, lstate.builder, manifest);
	}

	if (reconstruct_rows.empty()) {
		return;
	}
	auto reconstruct_count = reconstruct_rows.size();
	SelectionVector sel(reconstruct_count);
	for (idx_t i = 0; i < reconstruct_count; i++) {
		sel.set_index(i, reconstruct_rows[i]);
	}
	Vector compact(input.GetType(), reconstruct_count);
	FlatVector::SetSize(compact, reconstruct_count);
	VectorOperations::Copy(input, compact, sel, reconstruct_count, 0, 0, reconstruct_count);
	Vector reconstructed(result.GetType(), reconstruct_count);
	FlatVector::SetSize(reconstructed, reconstruct_count);
	DropReconstructedRows(compact, reconstruct_count, bind_data, lstate, reconstructed);
	auto &identity = *FlatVector::IncrementalSelectionVector();
	for (idx_t i = 0; i < reconstruct_count; i++) {
		VectorOperations::Copy(reconstructed, result, identity, reconstruct_count, i, reconstruct_rows[i], 1);
	}
}

void JsonoDropValuesExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &bind_data = state.expr.Cast<BoundFunctionExpression>().BindInfo()->Cast<DropValuesBindData>();
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<DropValuesLocalState>();
	auto count = args.size();
	auto &input = args.data[0];
	if (bind_data.list.Empty() && result.GetType() == input.GetType()) {
		result.Reference(input);
		return;
	}
	if (!bind_data.shredded) {
		DropPlainRows(input, count, bind_data, lstate, result);
	} else if (bind_data.lane_path) {
		DropShreddedRows(input, count, bind_data, lstate, result);
	} else {
		DropReconstructedRows(input, count, bind_data, lstate, result);
	}
}

ScalarFunction JsonoDropValuesFunction() {
	ScalarFunction fun(DROP_VALUES, {LogicalType::ANY, LogicalType::VARCHAR}, JsonoType(), JsonoDropValuesExecute,
	                   JsonoDropValuesBind, nullptr, DropValuesLocalState::Init);
	fun.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	fun.SetResolveTypesCallback(JsonoResolveTypesThroughBind<JsonoDropValuesBind>);
	fun.SetFallible();
	return fun;
}

} // namespace

void RegisterJsonoDropValues(ExtensionLoader &loader) {
	loader.RegisterFunction(JsonoDropValuesFunction());
}

} // namespace duckdb
