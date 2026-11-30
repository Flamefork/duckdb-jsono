#include "jsono.hpp"
#include "jsono_copy.hpp"
#include "jsono_extension.hpp"
#include "jsono_memory.hpp"
#include "jsono_merge_core.hpp"
#include "jsono_path.hpp"
#include "jsono_reader.hpp"
#include "jsono_reconstruct.hpp"
#include "jsono_row_read.hpp"
#include "jsono_shred.hpp"
#include "jsono_writer.hpp"

#include "duckdb/common/optional_ptr.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/string_vector.hpp"
#include "duckdb/function/aggregate_function.hpp"
#include "duckdb/function/function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/storage/buffer_manager.hpp"

#include "string_view.hpp"

#include <algorithm>
#include <iterator>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {

namespace {

using namespace jsono;

// The erasable scalar lanes under one top-level key: a row's residual that lacks the key erases none of
// them, so one lookup of the key spares a walk per lane.
struct ErasableLaneGroup {
	PathStep root;
	vector<idx_t> lanes;
};

// Per-shred fold metadata for the direct shredded accumulator, derived from the bind shred set
// once: the shred kind, the scalar lane's primitive, the compiled object-key path, and the scalar
// shreds whose path is an ancestor or a descendant of it (a value on one of the two erases the other).
struct GroupMergeShredPlan {
	ShredKind kind = ShredKind::Scalar;
	jsono::JsonoScalarPrimitive prim = jsono::JsonoScalarPrimitive::Varchar;
	vector<PathStep> steps;
	vector<idx_t> overlapping_scalars;
};

// The scalar shred paths as a trie of object keys, each node holding the scalar shred whose path ends
// there: a walk down one path meets every scalar lane on its ancestors once per step.
struct ScalarPathTrie {
	struct Node {
		std::unordered_map<string, idx_t> children;
		idx_t shred = DConstants::INVALID_INDEX;
	};
	vector<Node> nodes {Node()};

	void Insert(const vector<PathStep> &steps, idx_t shred) {
		idx_t node = 0;
		for (auto &step : steps) {
			auto child = nodes[node].children.emplace(step.key, nodes.size());
			if (child.second) {
				nodes.emplace_back();
			}
			node = child.first->second;
		}
		nodes[node].shred = shred;
	}

	// The child of `node` under `key`, or INVALID_INDEX when no scalar shred path runs through it.
	idx_t Child(idx_t node, const string &key) const {
		auto child = nodes[node].children.find(key);
		return child == nodes[node].children.end() ? DConstants::INVALID_INDEX : child->second;
	}

	// The scalar shreds on the strict ancestors of `steps`.
	vector<idx_t> Ancestors(const vector<PathStep> &steps) const {
		vector<idx_t> out;
		idx_t node = 0;
		for (idx_t depth = 0; depth + 1 < steps.size(); depth++) {
			node = nodes[node].children.at(steps[depth].key);
			if (nodes[node].shred != DConstants::INVALID_INDEX) {
				out.push_back(nodes[node].shred);
			}
		}
		return out;
	}
};

struct GroupMergeBindData : public FunctionData {
	MergeMode merge_mode;
	// Empty for a plain input (Finalize writes the plain accumulator verbatim). For a shredded
	// input the captured shreds (clean names, canonical order) are the sticky shredded return
	// type: they drive the direct fold plan and Finalize's native lane/residual write (plus its
	// manifest entries), so the shreds "stick" across the aggregation with no reshred.
	vector<std::pair<string, LogicalType>> shreds;
	// Derived (not part of Equals): fold plan per shred, the array-shred index filter for the
	// per-chunk array composition pass, the scalar shreds a residual write can erase grouped by their
	// top-level key, the trie of the scalar shred paths, and the write-side tables Finalize emits each
	// group's manifest and spill bits from. The erasable shreds are the ones under another object member
	// (a residual value on an ancestor erases them) and, under Patch, the top-level ones too: a residual
	// null on the path erases the lane and leaves no residual value there to out-rank it at finalize.
	vector<GroupMergeShredPlan> shred_plan;
	vector<idx_t> array_shred_filter;
	vector<ErasableLaneGroup> erasable_scalars;
	ScalarPathTrie lane_trie;
	JsonoShredWriteModel write_model;
	// Carried into Update/Combine so the accumulator's residual/lane growth is accounted; re-captured on
	// plan round-trips because this bind_data has no serialize callback (deserialize re-runs the bind).
	BufferManager &buffer_manager;

	GroupMergeBindData(MergeMode merge_mode, BufferManager &buffer_manager)
	    : merge_mode(merge_mode), buffer_manager(buffer_manager) {
	}

	void BuildShredPlan() {
		shred_plan.clear();
		array_shred_filter.clear();
		erasable_scalars.clear();
		lane_trie = ScalarPathTrie();
		shred_plan.resize(shreds.size());
		std::unordered_map<string, idx_t> group_by_root;
		for (idx_t f = 0; f < shreds.size(); f++) {
			auto &plan = shred_plan[f];
			plan.kind = ClassifyShredKind(shreds[f].second);
			plan.steps = ShredNamePath(shreds[f].first, "jsono_group_merge shred");
			if (plan.kind == ShredKind::Scalar) {
				plan.prim = jsono::JsonoScalarPrimitiveFromType(shreds[f].second, "jsono_group_merge shred");
				if (plan.steps.size() > 1 || merge_mode == MergeMode::Patch) {
					auto group = group_by_root.emplace(plan.steps[0].key, erasable_scalars.size());
					if (group.second) {
						erasable_scalars.push_back(ErasableLaneGroup {plan.steps[0], {}});
					}
					erasable_scalars[group.first->second].lanes.push_back(f);
				}
			} else {
				array_shred_filter.push_back(f);
			}
		}
		// Pair each nested scalar lane with the scalar lanes on its strict ancestors: shred paths are
		// object-key chains, so the trie walk down a path meets exactly those.
		for (idx_t f = 0; f < shred_plan.size(); f++) {
			if (shred_plan[f].kind == ShredKind::Scalar) {
				lane_trie.Insert(shred_plan[f].steps, f);
			}
		}
		for (auto &group : erasable_scalars) {
			for (auto f : group.lanes) {
				for (auto ancestor : lane_trie.Ancestors(shred_plan[f].steps)) {
					shred_plan[f].overlapping_scalars.push_back(ancestor);
					shred_plan[ancestor].overlapping_scalars.push_back(f);
				}
			}
		}
		write_model = JsonoBuildShredWriteModel(shreds);
	}

	unique_ptr<FunctionData> Copy() const override {
		// Copy every member, by copy-construction rather than by listing them and rebuilding the derived
		// tables: a hand-written list makes a new member's absence silent, and rebuilding hides it twice
		// over by producing a plausible copy that is missing whatever the list forgot.
		return make_uniq<GroupMergeBindData>(*this);
	}

	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<GroupMergeBindData>();
		return merge_mode == other.merge_mode && shreds == other.shreds;
	}
};

// The paths on which a partial state's rows wrote an object over a non-object, the root among them, and,
// under Patch, the paths they erased with a null member. Such an object started its path over, so folding
// the state into an earlier one erases the earlier content there instead of merging with it, as the rows
// did one by one; the state's value alone cannot tell the two apart, nor show an erased path at all. No path lies under
// another, and none is kept beside the root: the covering replacement erases their content all the same. A later
// non-object on a path drops the paths at and under it, and a non-object root drops them all: the non-object replaces
// that content by itself.
struct ReplacedPaths {
	// Bytewise by key, which is the JSONO key order: an erase patch emits the paths as they come.
	struct KeysLess {
		bool operator()(const vector<PathStep> &a, const vector<PathStep> &b) const {
			return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(),
			                                    [](const PathStep &x, const PathStep &y) { return x.key < y.key; });
		}
	};

	using PathSet = std::set<vector<PathStep>, KeysLess>;

	bool root = false;
	PathSet paths;
	// The owned heap of `paths`, kept current so the per-row footprint does not walk them.
	idx_t bytes = 0;

	void Clear() {
		root = false;
		paths.clear();
		bytes = 0;
	}

	void AddRoot() {
		Clear();
		root = true;
	}

	// True if `steps` is one of the paths or lies under one.
	bool Covers(const vector<PathStep> &steps) const {
		// With no path under another, a path covering `steps` is the greatest one not after it.
		auto after = paths.upper_bound(steps);
		return after != paths.begin() && IsPrefix(*std::prev(after), steps);
	}

	void Add(vector<PathStep> steps) {
		if (root || Covers(steps)) {
			return;
		}
		EraseUnder(steps);
		bytes += PathBytes(steps);
		paths.insert(std::move(steps));
	}

	// Drop the paths equal to `steps` or under it.
	void EraseUnder(const vector<PathStep> &steps) {
		auto under = paths.lower_bound(steps);
		while (under != paths.end() && IsPrefix(steps, *under)) {
			bytes -= PathBytes(*under);
			under = paths.erase(under);
		}
	}

	// `other` replaced no root: a state that did replaces the one it is folded into whole.
	void AddAll(const ReplacedPaths &other) {
		D_ASSERT(!other.root);
		for (auto &steps : other.paths) {
			Add(steps);
		}
	}

	static bool IsPrefix(const vector<PathStep> &prefix, const vector<PathStep> &steps) {
		if (prefix.size() > steps.size()) {
			return false;
		}
		for (idx_t i = 0; i < prefix.size(); i++) {
			if (prefix[i].key != steps[i].key) {
				return false;
			}
		}
		return true;
	}

	// The set node (three links and a color word around the step vector), the steps and their keys.
	static idx_t PathBytes(const vector<PathStep> &steps) {
		idx_t bytes = 4 * sizeof(void *) + sizeof(vector<PathStep>) + steps.capacity() * sizeof(PathStep);
		for (auto &step : steps) {
			bytes += step.key.capacity();
		}
		return bytes;
	}
};

// One scalar shred lane of the direct accumulator: the latest lane value for the path, or
// inactive when the current value (if any) lives in the residual accumulator instead.
struct DirectLaneSlot {
	bool active = false;
	int64_t i = 0;
	uint64_t u = 0;
	double d = 0;
	bool b = false;
	std::string s;
};

// Direct accumulator for a shredded input: the group's value is the residual accumulator overlaid
// (residual-authoritative) with the active scalar lanes. Invariants: `residual` holds arrays fully
// composed to plain (array shreds are folded whole-array, never kept as skeleton+lane state); lane
// ACTIVATION shadow-deletes the path from the residual so a stale diverted value cannot out-rank the
// newer lane at finalize, and deactivates the lanes on its ancestors and descendants; a later residual
// write deactivates every nested lane whose path it fills or cuts off, so the erased value does not come
// back when a still later row turns the ancestor into an object again. A single-key lane needs no such
// pass: a residual value on its path out-ranks it at finalize, and the path leaves the residual only
// with a root replacement, which deactivates every lane, or an activation — of an overlapping lane,
// which deactivates this one, or of this lane, which makes it current. `replaced` sees a non-object in
// both places: on a path the residual leaves free, an active lane is the path's value.
struct DirectShreddedAcc {
	enum class Kind : uint8_t { Empty, NonObject, Object };
	Kind kind = Kind::Empty;
	OwnedJsonoBlob residual;
	// Sized once to the bind shred count at allocation so the fold paths index by shred `f` directly;
	// array/nested-object shred slots simply stay inactive (their values live in the residual).
	vector<DirectLaneSlot> lanes;
	ReplacedPaths replaced;
};

// Accumulator for a plain input: the folded value and the paths its rows replaced.
struct PlainGroupAcc {
	OwnedJsonoBlob value;
	ReplacedPaths replaced;
};

struct GroupMergeState {
	PlainGroupAcc *acc;
	DirectShreddedAcc *direct;
	bool has_input;
	JsonoMemoryReservation mem;
};

// Current owned-heap footprint of a non-keyed group_merge accumulator (plain acc blob and/or the direct
// shredded accumulator's residual + scalar lanes, each with its replaced paths). BlobBytes is O(1) and
// the replaced paths keep their own total, so this is O(shred count) -- cheap enough to re-measure per
// fold on the hot path.
idx_t GroupMergeFootprint(const GroupMergeState &state) {
	idx_t bytes = 0;
	if (state.acc) {
		bytes += sizeof(PlainGroupAcc) + BlobBytes(state.acc->value) + state.acc->replaced.bytes;
	}
	if (state.direct) {
		bytes += sizeof(DirectShreddedAcc) + BlobBytes(state.direct->residual) + state.direct->replaced.bytes;
		bytes += state.direct->lanes.capacity() * sizeof(DirectLaneSlot);
		for (auto &lane : state.direct->lanes) {
			bytes += lane.s.capacity();
		}
	}
	return bytes;
}

struct GroupMergeFunction {
	static void Initialize(GroupMergeState &state) {
		state.acc = nullptr;
		state.direct = nullptr;
		state.has_input = false;
		state.mem.reserved = 0;
		state.mem.buffer_manager = nullptr;
	}

	template <class STATE>
	static void Destroy(STATE &state, AggregateInputData &) {
		state.mem.Release();
		delete state.acc;
		state.acc = nullptr;
		delete state.direct;
		state.direct = nullptr;
		state.has_input = false;
	}
};

// jsono_group_merge folds observations (IgnoreNulls), jsono_group_patch folds patches (Patch): the one
// state and fold serve both, the mode decides what a null member and an emptied member object do.
unique_ptr<FunctionData> JsonoGroupMergeBind(BindAggregateFunctionInput &input, MergeMode merge_mode) {
	auto &context = input.GetClientContext();
	auto &function = input.GetBoundFunction();
	auto &arguments = input.GetArguments();
	auto name = function.GetName().GetIdentifierName();
	if (arguments.size() != 1) {
		throw BinderException("%s() requires a single JSONO argument", name);
	}
	auto &arg = *arguments[0];
	if (arg.HasParameter()) {
		throw ParameterNotResolvedException();
	}
	auto &type = arg.GetReturnType();
	JsonoRequireExtensionOptimizerForShredded(context, type, name);
	auto bind_data = make_uniq<GroupMergeBindData>(merge_mode, BufferManager::GetBufferManager(context));
	if (IsShreddedJsonoType(type)) {
		// Capture the shreds (clean names, the type's canonical order) as the sticky shredded return
		// type — like jsono_merge_patch, the result stays shredded across the aggregation. They also
		// drive the direct fold plan; Finalize writes the native lanes/residual straight out (no
		// reshred). Update folds the shredded rows directly (residual merge + scalar lane state), so
		// no per-row reconstruct cast is involved.
		JsonoLayoutType layout;
		TryParseJsonoLayoutType(type, layout);
		for (auto &shred : layout.shreds) {
			bind_data->shreds.emplace_back(shred.first, shred.second);
		}
		bind_data->BuildShredPlan();
		// Keep the shredded argument type (Update folds it directly; only array shreds are composed to
		// plain per chunk) rather than
		// forcing a plain argument with a binder cast. With a plain argument the bound aggregate's
		// argument type and its sticky shredded return type disagree, so a plan serialize→deserialize
		// re-bind (debug verification) would re-derive a plain return and fail to reconcile it back to
		// the shredded type. Arg type == return type makes the re-bind reproduce the same shredded type.
		function.GetArguments()[0] = type;
		function.SetReturnType(type);
	} else if (type.id() == LogicalTypeId::SQLNULL || IsJsonoType(type)) {
		function.GetArguments()[0] = JsonoType();
	} else {
		JsonoRejectForeignLayout(type, name + "()");
		throw BinderException("%s() input must be JSONO", name);
	}
	return std::move(bind_data);
}

unique_ptr<FunctionData> JsonoGroupMergeIgnoreNullsBind(BindAggregateFunctionInput &input) {
	return JsonoGroupMergeBind(input, MergeMode::IgnoreNulls);
}

unique_ptr<FunctionData> JsonoGroupPatchBind(BindAggregateFunctionInput &input) {
	return JsonoGroupMergeBind(input, MergeMode::Patch);
}

// Finds where folding the object `incoming` (a row, or a later partial state's value or residual) into an
// object accumulator writes an object over a non-object, and records those paths; drops the recorded
// paths at and under a non-object it writes. The accumulator's value on a path is `acc`'s there or, for a
// shredded accumulator whose residual lacks the path, an active scalar lane on it. Under IgnoreNulls a JSON
// null member and a member object that strips to empty write nothing. Under Patch a null member erases its
// path, which is recorded wherever it lies, and a member object, even `{}`, writes an object.
struct ReplacedPathCollector {
	// Null when the fold has no accumulator yet (a first row): the walk then starts with no accumulator path.
	optional_ptr<const JsonoView> acc;
	const JsonoView &incoming;
	// Null for a plain accumulator.
	optional_ptr<const ScalarPathTrie> lane_trie;
	optional_ptr<const vector<DirectLaneSlot>> lanes;
	ReplacedPaths &replaced;
	MergeMode merge_mode;
	vector<PathStep> path;

	// `incoming_pos` holds an object of `incoming` on `path`; `acc_pos` the accumulator's object there, or
	// INVALID_INDEX where `acc` lacks the path; `node` the path's lane-trie node, or INVALID_INDEX.
	void Walk(idx_t acc_pos, idx_t incoming_pos, idx_t node) {
		auto layout = ReadObjectLayout(incoming, incoming_pos);
		// Read on the first object member: rows are mostly scalars, and a wide object's layout costs a
		// span and checkpoint lookup.
		ObjectLayout acc_layout {};
		bool acc_layout_read = false;
		auto mark = replaced.paths.lower_bound(path);
		JsonoCursor member;
		member.pos = layout.value_start;
		for (idx_t rank = 0; rank < layout.key_count; rank++) {
			auto value_pos = member.pos;
			auto value_tag = SlotTag(incoming.SlotAt(value_pos));
			if (value_tag != tag::OBJ_START && value_tag != tag::ARR_START) {
				// A scalar is one slot, and the walk reads no stream, so the position alone advances; the
				// merge that follows walks these members again and rejects a malformed slot.
				member.pos++;
			} else {
				SkipValueFast(incoming, member);
			}
			if (value_tag == tag::VAL_NULL) {
				if (merge_mode == MergeMode::Patch) {
					PushKey(layout, rank);
					replaced.Add(path);
					mark = replaced.paths.lower_bound(path);
					path.pop_back();
				}
				continue;
			}
			if (value_tag != tag::OBJ_START) {
				if (RecordedUnder(mark, layout, rank)) {
					PushKey(layout, rank);
					replaced.EraseUnder(path);
					mark = replaced.paths.lower_bound(path);
					path.pop_back();
				}
				continue;
			}
			if (!MemberSurvivesStrip(incoming, value_pos, merge_mode)) {
				continue;
			}
			PushKey(layout, rank);
			idx_t acc_child = DConstants::INVALID_INDEX;
			size_t acc_rank;
			if (acc_pos != DConstants::INVALID_INDEX && !acc_layout_read) {
				acc_layout = ReadObjectLayout(*acc, acc_pos);
				acc_layout_read = true;
			}
			if (acc_pos != DConstants::INVALID_INDEX &&
			    FindObjectKeyRank(*acc, acc_layout, path.back().key, acc_rank)) {
				JsonoCursor cursor;
				MoveCursorToObjectValueRank(*acc, acc_layout, acc_rank, cursor);
				acc_child = cursor.pos;
			}
			idx_t child_node = node == DConstants::INVALID_INDEX ? node : lane_trie->Child(node, path.back().key);
			bool over_non_object = acc_child != DConstants::INVALID_INDEX
			                           ? SlotTag(acc->SlotAt(acc_child)) != tag::OBJ_START
			                           : LaneActiveAt(child_node);
			if (over_non_object) {
				replaced.Add(path);
			} else if (acc_child != DConstants::INVALID_INDEX || child_node != DConstants::INVALID_INDEX ||
			           merge_mode == MergeMode::Patch) {
				// Under Patch the walk goes on where the accumulator lacks the path: a null below it erases
				// what an earlier state holds there.
				Walk(acc_child, value_pos, child_node);
			}
			mark = replaced.paths.lower_bound(path);
			path.pop_back();
		}
	}

	// True if a recorded path lies at or under the member `rank` of the object on `path`. `mark` walks the
	// recorded paths under `path` in key order alongside the members, so an object of scalars costs one key
	// comparison per member while any path is recorded under it, and none otherwise.
	bool RecordedUnder(ReplacedPaths::PathSet::const_iterator &mark, const ObjectLayout &layout, idx_t rank) const {
		auto depth = path.size();
		if (mark == replaced.paths.end() || !ReplacedPaths::IsPrefix(path, *mark)) {
			return false;
		}
		auto key = ObjectKeyAtRank(incoming, layout, rank);
		for (; mark != replaced.paths.end() && ReplacedPaths::IsPrefix(path, *mark); ++mark) {
			if (mark->size() == depth) {
				continue;
			}
			auto order =
			    CompareJsonoKeys(nonstd::string_view((*mark)[depth].key.data(), (*mark)[depth].key.size()), key);
			if (order >= 0) {
				return order == 0;
			}
		}
		return false;
	}

	void PushKey(const ObjectLayout &layout, idx_t rank) {
		auto key = ObjectKeyAtRank(incoming, layout, rank);
		path.emplace_back(PathStepKind::Key, string(key.data(), key.size()), 0);
	}

	bool LaneActiveAt(idx_t node) const {
		if (node == DConstants::INVALID_INDEX) {
			return false;
		}
		auto shred = lane_trie->nodes[node].shred;
		return shred != DConstants::INVALID_INDEX && (*lanes)[shred].active;
	}
};

// Emit an object that nulls each of `paths[begin, end)`: sorted, none under another, all sharing their
// first `depth` keys.
void EmitErasePatch(const vector<const vector<PathStep> *> &paths, idx_t begin, idx_t end, idx_t depth,
                    JsonoBuilder &builder) {
	vector<idx_t> group_starts;
	for (idx_t i = begin; i < end; i++) {
		if (i == begin || (*paths[i])[depth].key != (*paths[i - 1])[depth].key) {
			group_starts.push_back(i);
		}
	}
	group_starts.push_back(end);
	builder.EmitObjectStart(group_starts.size() - 1);
	for (idx_t group = 0; group + 1 < group_starts.size(); group++) {
		builder.EmitKeySlot((*paths[group_starts[group]])[depth].key);
	}
	for (idx_t group = 0; group + 1 < group_starts.size(); group++) {
		builder.EmitObjectChildStart();
		if (paths[group_starts[group]]->size() == depth + 1) {
			builder.EmitNull();
		} else {
			EmitErasePatch(paths, group_starts[group], group_starts[group + 1], depth + 1, builder);
		}
	}
	builder.EmitObjectEnd();
}

// Delete from the object `value` each replaced path it holds through objects; a path under a non-object
// holds nothing to delete.
void EraseReplacedPaths(OwnedJsonoBlob &value, const ReplacedPaths &replaced) {
	JsonoView view = ViewOfBlob(value);
	// `value` is a self-built fold output, so the parse cannot fail; keep the call unconditional so it
	// still runs in release, where D_ASSERT vanishes.
	bool parsed = view.ParseHeader();
	D_ASSERT(parsed);
	(void)parsed;
	vector<const vector<PathStep> *> held;
	for (auto &steps : replaced.paths) {
		idx_t depth_reached;
		if (ClassifyResidualPath(view, steps, depth_reached) == ResidualPathOutcome::Present) {
			held.push_back(&steps);
		}
	}
	if (held.empty()) {
		return;
	}
	// Never destroyed on purpose — TLS destructors corrupt the mingw heap; see FoldIntoGroupState.
	static thread_local JsonoBuilder &patch_builder = *(new JsonoBuilder());
	static thread_local OwnedJsonoBlob &patch_blob = *(new OwnedJsonoBlob());
	static thread_local JsonoBuilder &erased = *(new JsonoBuilder());
	patch_builder.Reset();
	EmitErasePatch(held, 0, held.size(), 0, patch_builder);
	SerializeBuilderToBlob(patch_builder, patch_blob);
	JsonoView patch_view = ViewOfBlob(patch_blob);
	patch_view.ParseHeader();
	erased.Reset();
	MergeTwoObjects(view, JsonoCursor(), patch_view, JsonoCursor(), erased, MergeMode::Patch, 0);
	SerializeBuilderToBlob(erased, value);
}

// Under Patch the first row's null members erase their paths from whatever an earlier state holds: record
// them, there being no accumulator for the collector to walk beside.
void RecordFirstRowErasures(const JsonoView &incoming, ReplacedPaths &replaced) {
	ReplacedPathCollector collector {nullptr, incoming, nullptr, nullptr, replaced, MergeMode::Patch, {}};
	collector.Walk(DConstants::INVALID_INDEX, 0, DConstants::INVALID_INDEX);
}

// Fold one later value into the plain group state: a row (`incoming_replaced` null), or a later partial
// state's value with the paths its rows replaced. Object+object → cursor merge in `merge_mode`
// (incoming wins per key; under IGNORE NULLS its nulls are ignored, A kept on B-null, keys whose
// object value strips to empty omitted; under Patch a null deletes the key); a fresh object (no prior
// object accumulator) is seeded with nulls stripped (and, under IGNORE NULLS, empty objects); a
// non-object incoming replaces the accumulator wholesale (verbatim, including a top-level null) — the
// same rule jsono_merge_patch applies to a non-object patch. A later state's replaced paths erase the
// accumulator there before the merge, and its replaced root makes its object a fresh one, as its
// rows did one by one. The merged builder is re-serialized so the next fold can view the accumulator.
void FoldIntoGroupState(GroupMergeState &state, const JsonoView &incoming,
                        optional_ptr<const ReplacedPaths> incoming_replaced, MergeMode merge_mode) {
	// Deliberately never destroyed (leaked once per thread). A plain `static thread_local` scratch
	// registers a TLS destructor, and mingw's winpthreads runs those in a multi-pass loop at worker
	// thread exit where the frees corrupted the heap (STATUS_HEAP_CORRUPTION on windows_amd64_mingw,
	// backtrace: _pthread_cleanup_dest → ~JsonoBuilder → free). DuckDB gives aggregates no per-thread
	// state to move this into (scalar functions use FunctionLocalState instead; AggregateInputData is
	// only bind_data + arena), so aggregate scratch stays thread_local but binds a reference to a heap
	// object: a reference has a trivial destructor, nothing is registered, thread exit frees nothing.
	// Every never-destroyed scratch in this extension points at this comment.
	static thread_local JsonoBuilder &scratch = *(new JsonoBuilder());
	scratch.Reset();
	JsonoCursor cursor;
	bool incoming_is_object = SlotTag(incoming.SlotAt(0)) == tag::OBJ_START;
	bool had_value = state.acc != nullptr;
	if (!had_value) {
		state.acc = new PlainGroupAcc();
	}
	auto &acc = *state.acc;
	bool acc_is_object = false;
	if (had_value) {
		JsonoView acc_view = ViewOfBlob(acc.value);
		acc_is_object = acc_view.ParseHeader() && acc_view.Slots() > 0 && SlotTag(acc_view.SlotAt(0)) == tag::OBJ_START;
	}
	if (!incoming_is_object) {
		EmitValueVerbatim(incoming, cursor, scratch, 0);
		acc.replaced.Clear();
	} else if (acc_is_object && !(incoming_replaced && incoming_replaced->root)) {
		if (incoming_replaced) {
			EraseReplacedPaths(acc.value, *incoming_replaced);
		}
		JsonoView acc_view = ViewOfBlob(acc.value);
		acc_view.ParseHeader();
		ReplacedPathCollector collector {&acc_view, incoming, nullptr, nullptr, acc.replaced, merge_mode, {}};
		collector.Walk(0, 0, DConstants::INVALID_INDEX);
		MergeTwoObjects(acc_view, JsonoCursor(), incoming, JsonoCursor(), scratch, merge_mode, 0);
		if (incoming_replaced) {
			acc.replaced.AddAll(*incoming_replaced);
		}
	} else {
		// A fresh object: the first value, an object over a non-object, or a later state that replaced the
		// root — the last two replace the root.
		EmitValueStrip(incoming, cursor, scratch, merge_mode, 0);
		if (had_value) {
			acc.replaced.AddRoot();
		} else if (incoming_replaced) {
			acc.replaced = *incoming_replaced;
		} else if (merge_mode == MergeMode::Patch) {
			RecordFirstRowErasures(incoming, acc.replaced);
		}
	}
	SerializeBuilderToBlob(scratch, acc.value);
	state.has_input = true;
}

// ---- Direct shredded fold ----
// Consumes shredded rows without reconstructing each one to plain (the accumulator contract is
// documented on DirectShreddedAcc above).

// Lazily allocate the group's direct accumulator with its lanes sized to the bind shred count, so
// every fold path indexes lanes by shred `f` directly (array/nested slots stay inactive). Sizing at
// allocation — not in Initialize, which runs before bind data exists — keeps "lanes are bind-sized"
// true by construction at all three fold entry points (SimpleUpdate, Update, Combine).
DirectShreddedAcc &EnsureDirectAcc(GroupMergeState &state, const GroupMergeBindData &bind_data) {
	if (!state.direct) {
		state.direct = new DirectShreddedAcc();
		state.direct->lanes.resize(bind_data.shreds.size());
	}
	return *state.direct;
}

// Chunk-level read handles for the direct fold. A type with array shreds first composes the
// array paths to plain for the whole chunk (skeleton + lockstep lane -> plain array, via the
// filtered reconstruct, which also verifies each row's manifest); scalar lanes are read from
// their typed vectors and folded as lane state.
void DirectFoldPrepare(Vector &input, idx_t count, const GroupMergeBindData &bind_data, Vector &arrays_plain,
                       JsonoRowReader &reader, vector<UnifiedVectorFormat> &lane_fmt) {
	D_ASSERT(bind_data.shred_plan.size() == bind_data.shreds.size());
	// The fold reads scalar lane values as the column holds them.
	JsonoRestoreWrittenLanes(input, count);
	if (!bind_data.array_shred_filter.empty()) {
		JsonoOverlayShredsToPlain(input, count, bind_data.array_shred_filter, arrays_plain);
		reader.Init(arrays_plain);
	} else {
		reader.Init(input);
	}
	lane_fmt.resize(bind_data.shreds.size());
	for (idx_t f = 0; f < bind_data.shreds.size(); f++) {
		if (bind_data.shred_plan[f].kind == ShredKind::Scalar) {
			jsono::JsonoShredVector(input, f).ToUnifiedFormat(lane_fmt[f]);
		}
	}
}

// Shadow-delete a newly activated lane's path from the residual accumulator: the exact path (a
// stale diverted value) or its first non-object prefix (a parent an earlier row replaced with a
// scalar). Without this the residual-authoritative finalize overlay would prefer the stale
// residual value over the newer lane. The objects the lane implies replace that non-object prefix, so
// the prefix is recorded as replaced.
void DirectShadowDeletePath(DirectShreddedAcc &acc, const vector<PathStep> &steps) {
	JsonoView acc_view = ViewOfBlob(acc.residual);
	if (!acc_view.ParseHeader() || acc_view.Slots() == 0) {
		return;
	}
	idx_t delete_depth;
	auto outcome = ClassifyResidualPath(acc_view, steps, delete_depth);
	if (outcome == ResidualPathOutcome::Absent) {
		return; // path absent from the residual: nothing shadows the lane
	}
	if (outcome == ResidualPathOutcome::NonObjectPrefix) {
		// The accumulator is an object here, so the non-object is below the root.
		D_ASSERT(delete_depth > 0);
		acc.replaced.Add(vector<PathStep>(steps.begin(), steps.begin() + delete_depth));
	}
	// delete_depth is the whole path on Present and the prefix up to and including the non-object node
	// on NonObjectPrefix — deleting that prefix lets the finalize overlay rebuild the object chain.
	// Never destroyed on purpose — TLS destructors corrupt the mingw heap; see FoldIntoGroupState.
	static thread_local JsonoBuilder &patch_builder = *(new JsonoBuilder());
	static thread_local OwnedJsonoBlob &patch_blob = *(new OwnedJsonoBlob());
	static thread_local JsonoBuilder &merged = *(new JsonoBuilder());
	patch_builder.Reset();
	for (idx_t depth = 0; depth < delete_depth; depth++) {
		patch_builder.EmitObjectStart(1);
		patch_builder.EmitKeySlot(steps[depth].key);
		patch_builder.EmitObjectChildStart();
	}
	patch_builder.EmitNull();
	for (idx_t depth = 0; depth < delete_depth; depth++) {
		patch_builder.EmitObjectEnd();
	}
	SerializeBuilderToBlob(patch_builder, patch_blob);
	JsonoView patch_view = ViewOfBlob(patch_blob);
	patch_view.ParseHeader();
	merged.Reset();
	MergeTwoObjects(acc_view, JsonoCursor(), patch_view, JsonoCursor(), merged, MergeMode::Patch, 0);
	SerializeBuilderToBlob(merged, acc.residual);
}

// Make lane `f` the group's current value of its path, erasing the older value wherever it lives: a lane
// above or below the path, or the residual. The lane's value is a non-object on its path, which drops the
// replaced paths there; the objects it implies replace an ancestor lane that is its path's value, so
// that path is recorded as replaced.
void DirectActivateLane(DirectShreddedAcc &acc, idx_t f, const GroupMergeBindData &bind_data,
                        bool residual_has_members) {
	auto &plan = bind_data.shred_plan[f];
	// A lane can stay active under a residual value that shadows it, so a path recorded since may lie at or
	// under it. The emptiness check keeps the per-row lane writes off the set.
	if (!acc.replaced.paths.empty()) {
		acc.replaced.EraseUnder(plan.steps);
	}
	// A lane becomes active only here or in a copy of a whole state, and here the overlapping lanes go
	// inactive: an active lane has none to deactivate.
	if (!acc.lanes[f].active) {
		for (auto other : plan.overlapping_scalars) {
			auto &other_steps = bind_data.shred_plan[other].steps;
			// An active lane on an ancestor is that path's value unless the residual holds the path.
			if (acc.lanes[other].active && other_steps.size() < plan.steps.size()) {
				JsonoView acc_view = ViewOfBlob(acc.residual);
				acc_view.ParseHeader();
				if (!ResidualConflictsWithShredPath(acc_view, other_steps)) {
					acc.replaced.Add(other_steps);
				}
			}
			acc.lanes[other].active = false;
		}
		acc.lanes[f].active = true;
	}
	if (residual_has_members) {
		DirectShadowDeletePath(acc, plan.steps);
	}
}

// Erase from the accumulator what later rows replaced: the residual's content on each replaced path, and
// the scalar lanes on or under one.
void DirectEraseReplacedPaths(DirectShreddedAcc &acc, const ReplacedPaths &replaced,
                              const GroupMergeBindData &bind_data) {
	EraseReplacedPaths(acc.residual, replaced);
	for (idx_t f = 0; f < bind_data.shred_plan.size(); f++) {
		if (acc.lanes[f].active && replaced.Covers(bind_data.shred_plan[f].steps)) {
			acc.lanes[f].active = false;
		}
	}
}

// True if folding the object `incoming` (a row's residual, or a later partial state's) into the residual
// accumulator in `merge_mode` wrote `steps` itself or a non-object on one of its ancestors. Under IGNORE
// NULLS a JSON null and a member object that strips to empty write nothing; under Patch a null erases.
// `cursor` stands on the value of the first `depth` steps; `merged` is the accumulator after the fold. An
// active lane's path is absent from the accumulator before the fold (activation shadow-deletes it), so an
// object of `incoming` there left a value in `merged` exactly when it survived the strip, which the merge
// has already decided.
bool IncomingErasesPath(const JsonoView &incoming, JsonoCursor cursor, idx_t depth, const vector<PathStep> &steps,
                        const JsonoView &merged, MergeMode merge_mode) {
	while (true) {
		auto slot_tag = SlotTag(incoming.SlotAt(cursor.pos));
		if (depth == steps.size() && slot_tag == tag::OBJ_START) {
			idx_t depth_reached;
			return ClassifyResidualPath(merged, steps, depth_reached) == ResidualPathOutcome::Present;
		}
		if (slot_tag != tag::OBJ_START) {
			return slot_tag != tag::VAL_NULL || merge_mode == MergeMode::Patch;
		}
		if (!LocatePathStep(nullptr, depth, incoming, steps[depth], cursor)) {
			return false;
		}
		depth++;
	}
}

// Deactivate the erasable lanes whose path `incoming`, folded into the residual accumulator, fills, erases
// or cuts off with a non-object ancestor: its value, or its erasure, is the newer one.
void DirectDropErasedLanes(DirectShreddedAcc &acc, const JsonoView &incoming, const GroupMergeBindData &bind_data) {
	JsonoView merged = ViewOfBlob(acc.residual);
	// acc.residual was just serialized by the fold, so the parse cannot fail.
	bool merged_parsed = merged.ParseHeader();
	D_ASSERT(merged_parsed);
	(void)merged_parsed;
	for (auto &group : bind_data.erasable_scalars) {
		bool any_active = false;
		for (auto f : group.lanes) {
			any_active = any_active || acc.lanes[f].active;
		}
		JsonoCursor cursor;
		if (!any_active || !LocatePathStep(nullptr, 0, incoming, group.root, cursor)) {
			continue;
		}
		for (auto f : group.lanes) {
			auto &lane = acc.lanes[f];
			if (lane.active &&
			    IncomingErasesPath(incoming, cursor, 1, bind_data.shred_plan[f].steps, merged, bind_data.merge_mode)) {
				lane.active = false;
			}
		}
	}
}

// Fold one shredded row (residual view, arrays already plain, plus the scalar lane vectors) into
// the direct accumulator, preserving FoldIntoGroupState's semantics case by case.
void DirectFoldRow(DirectShreddedAcc &acc, const JsonoView &incoming, const GroupMergeBindData &bind_data,
                   const vector<UnifiedVectorFormat> &lane_fmt, idx_t row) {
	// Never destroyed on purpose — TLS destructors corrupt the mingw heap; see FoldIntoGroupState.
	static thread_local JsonoBuilder &scratch = *(new JsonoBuilder());
	bool incoming_is_object = SlotTag(incoming.SlotAt(0)) == tag::OBJ_START;
	if (!incoming_is_object) {
		// A non-object replaces the accumulator wholesale (jsono_merge_patch's non-object patch
		// rule). Every lane is NULL on such a row: shred paths are object-key chains.
		scratch.Reset();
		JsonoCursor cursor;
		EmitValueVerbatim(incoming, cursor, scratch, 0);
		SerializeBuilderToBlob(scratch, acc.residual);
		acc.kind = DirectShreddedAcc::Kind::NonObject;
		for (auto &lane : acc.lanes) {
			lane.active = false;
		}
		acc.replaced.Clear();
		return;
	}
	if (acc.kind != DirectShreddedAcc::Kind::Object) {
		// Fresh object state (first row, or an object after a non-object, which replaces the root): seed
		// with the incoming residual stripped (the seed drops null members, and under IgnoreNulls empty
		// objects), lanes reset and adopted below.
		if (acc.kind == DirectShreddedAcc::Kind::NonObject) {
			acc.replaced.AddRoot();
		} else if (bind_data.merge_mode == MergeMode::Patch) {
			RecordFirstRowErasures(incoming, acc.replaced);
		}
		scratch.Reset();
		JsonoCursor cursor;
		EmitValueStrip(incoming, cursor, scratch, bind_data.merge_mode, 0);
		SerializeBuilderToBlob(scratch, acc.residual);
		acc.kind = DirectShreddedAcc::Kind::Object;
		for (auto &lane : acc.lanes) {
			lane.active = false;
		}
	} else if (ContainerChildCount(SlotPayload(incoming.SlotAt(0))) > 0) {
		// The incoming residual carries members: merge it into the accumulator. A
		// fully-shredded row's empty residual skips the merge (and its re-serialize) entirely.
		JsonoView acc_view = ViewOfBlob(acc.residual);
		// acc.residual is a self-built fold output (kind == Object): SerializeBuilderToBlob always emits
		// a well-formed header, so the parse cannot fail. Assert the link; keep the call unconditional
		// so it still runs in release, where D_ASSERT vanishes.
		bool acc_parsed = acc_view.ParseHeader();
		D_ASSERT(acc_parsed);
		(void)acc_parsed;
		ReplacedPathCollector collector {
		    &acc_view, incoming, &bind_data.lane_trie, &acc.lanes, acc.replaced, bind_data.merge_mode, {}};
		collector.Walk(0, 0, 0);
		scratch.Reset();
		MergeTwoObjects(acc_view, JsonoCursor(), incoming, JsonoCursor(), scratch, bind_data.merge_mode, 0);
		SerializeBuilderToBlob(scratch, acc.residual);
		DirectDropErasedLanes(acc, incoming, bind_data);
	}
	// Adopt the row's present scalar lanes. Shadow-deletes only matter while the residual
	// accumulator has members at all — the fully-shredded hot case skips the locates. The view is
	// scoped out before the loop: DirectShadowDeletePath re-serializes the residual, dangling any
	// view of it.
	bool residual_has_members;
	{
		JsonoView acc_view = ViewOfBlob(acc.residual);
		residual_has_members =
		    acc_view.ParseHeader() && acc_view.Slots() > 0 && ContainerChildCount(SlotPayload(acc_view.SlotAt(0))) > 0;
	}
	for (idx_t f = 0; f < bind_data.shred_plan.size(); f++) {
		auto &plan = bind_data.shred_plan[f];
		if (plan.kind != ShredKind::Scalar) {
			continue;
		}
		auto &fmt = lane_fmt[f];
		auto idx = fmt.sel->get_index(row);
		if (!fmt.validity.RowIsValid(idx)) {
			continue;
		}
		auto &lane = acc.lanes[f];
		switch (plan.prim) {
		case jsono::JsonoScalarPrimitive::Varchar: {
			auto value = UnifiedVectorFormat::GetData<string_t>(fmt)[idx];
			lane.s.assign(value.GetData(), value.GetSize());
			break;
		}
		case jsono::JsonoScalarPrimitive::Bigint:
			lane.i = UnifiedVectorFormat::GetData<int64_t>(fmt)[idx];
			break;
		case jsono::JsonoScalarPrimitive::Ubigint:
			lane.u = UnifiedVectorFormat::GetData<uint64_t>(fmt)[idx];
			break;
		case jsono::JsonoScalarPrimitive::Double:
			lane.d = UnifiedVectorFormat::GetData<double>(fmt)[idx];
			break;
		case jsono::JsonoScalarPrimitive::Boolean:
			lane.b = UnifiedVectorFormat::GetData<bool>(fmt)[idx];
			break;
		}
		DirectActivateLane(acc, f, bind_data, residual_has_members);
	}
}

// Combine: fold `source`, the state of later rows, into `target` as if its rows followed target's one
// by one. Source's replaced paths erase target's content there before source merges like one later row.
void DirectFoldState(DirectShreddedAcc &target, const DirectShreddedAcc &source, const GroupMergeBindData &bind_data) {
	if (source.kind == DirectShreddedAcc::Kind::Empty) {
		return;
	}
	if (source.kind == DirectShreddedAcc::Kind::NonObject || target.kind != DirectShreddedAcc::Kind::Object ||
	    source.replaced.root) {
		// A non-object source, or one that replaced the root, replaces the target wholesale; an object
		// source over an empty or non-object target starts the object state fresh, and over a
		// non-object it replaces the root — all a state copy (the source residual is already
		// stripped/merged by its own folds).
		bool replaces_root =
		    source.kind == DirectShreddedAcc::Kind::Object && target.kind == DirectShreddedAcc::Kind::NonObject;
		target.kind = source.kind;
		target.residual = source.residual;
		target.lanes = source.lanes;
		target.replaced = source.replaced;
		if (replaces_root) {
			target.replaced.AddRoot();
		}
		return;
	}
	DirectEraseReplacedPaths(target, source.replaced, bind_data);
	JsonoView source_view = ViewOfBlob(source.residual);
	// source.residual is a self-built fold output; ResidualConflictsWithShredPath below reads its
	// slots and relies on this parse. Parse into a bool so the assert survives a release build.
	bool source_parsed = source_view.ParseHeader();
	D_ASSERT(source_parsed);
	if (source_parsed && source_view.Slots() > 0 && ContainerChildCount(SlotPayload(source_view.SlotAt(0))) > 0) {
		JsonoView target_view = ViewOfBlob(target.residual);
		// target.residual is a self-built fold output (kind == Object): the parse cannot fail. Assert the
		// link; keep the call unconditional so it still runs in release, where D_ASSERT vanishes.
		bool target_parsed = target_view.ParseHeader();
		D_ASSERT(target_parsed);
		(void)target_parsed;
		ReplacedPathCollector collector {
		    &target_view, source_view, &bind_data.lane_trie, &target.lanes, target.replaced, bind_data.merge_mode, {}};
		collector.Walk(0, 0, 0);
		// Never destroyed on purpose — TLS destructors corrupt the mingw heap; see FoldIntoGroupState.
		static thread_local JsonoBuilder &scratch = *(new JsonoBuilder());
		scratch.Reset();
		MergeTwoObjects(target_view, JsonoCursor(), source_view, JsonoCursor(), scratch, bind_data.merge_mode, 0);
		SerializeBuilderToBlob(scratch, target.residual);
		DirectDropErasedLanes(target, source_view, bind_data);
	}
	// Scoped out before the loop: DirectShadowDeletePath re-serializes target.residual, dangling any
	// view of it. source_view stays valid across the loop — shadow-deletes mutate only the target.
	bool residual_has_members;
	{
		JsonoView target_view = ViewOfBlob(target.residual);
		residual_has_members = target_view.ParseHeader() && target_view.Slots() > 0 &&
		                       ContainerChildCount(SlotPayload(target_view.SlotAt(0))) > 0;
	}
	D_ASSERT(source.lanes.size() == bind_data.shred_plan.size());
	for (idx_t f = 0; f < bind_data.shred_plan.size(); f++) {
		if (bind_data.shred_plan[f].kind != ShredKind::Scalar || !source.lanes[f].active) {
			continue;
		}
		// Adopt the source lane only when the SOURCE residual leaves the path free — i.e. source's own
		// finalize would honor the lane. When the source residual pins the path (a later divert) or
		// breaks its object skeleton (a parent replaced by a scalar), that residual value was just
		// merged into the target and legitimately out-ranks the now-stale source lane; adopting the
		// lane and shadow-deleting the merged value would silently resurrect the older lane. Skipping
		// needs no target-lane bookkeeping: the residual-authoritative finalize ignores lanes whose
		// path the residual carries, mirroring DirectFoldRow's per-row divert resolution.
		if (ResidualConflictsWithShredPath(source_view, bind_data.shred_plan[f].steps)) {
			continue;
		}
		// Activate before adopting the value: activation reads whether the target's lane was active.
		DirectActivateLane(target, f, bind_data, residual_has_members);
		target.lanes[f] = source.lanes[f];
	}
	target.replaced.AddAll(source.replaced);
}

void JsonoGroupMergeSimpleUpdate(Vector inputs[], AggregateInputData &aggr_input_data, idx_t input_count,
                                 data_ptr_t state_ptr, idx_t count) {
	(void)input_count;
	auto &bind_data = aggr_input_data.bind_data->Cast<GroupMergeBindData>();
	auto &bm = bind_data.buffer_manager;
	auto &state = *reinterpret_cast<GroupMergeState *>(state_ptr);
	JsonoView view;
	if (!bind_data.shreds.empty()) {
		// Shredded input: direct fold — residual merge plus scalar lane state, no per-row
		// reconstruct. The reader (or the filtered array composition) verifies each manifest.
		Vector arrays_plain(JsonoType(), count);
		FlatVector::SetSize(arrays_plain, count);
		JsonoRowReader reader;
		vector<UnifiedVectorFormat> lane_fmt;
		DirectFoldPrepare(inputs[0], count, bind_data, arrays_plain, reader, lane_fmt);
		auto &direct = EnsureDirectAcc(state, bind_data);
		for (idx_t row = 0; row < count; row++) {
			JsonoBlobRow blob;
			if (reader.Read(row, blob, view) != JsonoRowState::Value) {
				continue;
			}
			DirectFoldRow(direct, view, bind_data, lane_fmt, row);
			state.has_input = true;
			state.mem.Resize(bm, GroupMergeFootprint(state));
		}
		return;
	}
	// Plain input: any manifest entry is a narrowed row and the reader fails loud.
	JsonoRowReader reader;
	reader.Init(inputs[0]);
	for (idx_t row = 0; row < count; row++) {
		JsonoBlobRow blob;
		if (reader.Read(row, blob, view) != JsonoRowState::Value) {
			continue;
		}
		FoldIntoGroupState(state, view, nullptr, bind_data.merge_mode);
		state.mem.Resize(bm, GroupMergeFootprint(state));
	}
}

void JsonoGroupMergeUpdate(Vector inputs[], AggregateInputData &aggr_input_data, idx_t input_count, Vector &states,
                           idx_t count) {
	(void)input_count;
	auto &bind_data = aggr_input_data.bind_data->Cast<GroupMergeBindData>();
	auto &bm = bind_data.buffer_manager;
	UnifiedVectorFormat state_fmt;
	states.ToUnifiedFormat(state_fmt);
	auto state_data = UnifiedVectorFormat::GetData<GroupMergeState *>(state_fmt);

	JsonoView view;
	if (!bind_data.shreds.empty()) {
		// Same direct fold as the simple update, per target group state.
		Vector arrays_plain(JsonoType(), count);
		FlatVector::SetSize(arrays_plain, count);
		JsonoRowReader reader;
		vector<UnifiedVectorFormat> lane_fmt;
		DirectFoldPrepare(inputs[0], count, bind_data, arrays_plain, reader, lane_fmt);
		for (idx_t row = 0; row < count; row++) {
			JsonoBlobRow blob;
			if (reader.Read(row, blob, view) != JsonoRowState::Value) {
				continue;
			}
			auto &state = *state_data[RowIndex(state_fmt, row)];
			DirectFoldRow(EnsureDirectAcc(state, bind_data), view, bind_data, lane_fmt, row);
			state.has_input = true;
			state.mem.Resize(bm, GroupMergeFootprint(state));
		}
		return;
	}
	// Plain input: any manifest entry is a narrowed row and the reader fails loud.
	JsonoRowReader reader;
	reader.Init(inputs[0]);
	for (idx_t row = 0; row < count; row++) {
		JsonoBlobRow blob;
		if (reader.Read(row, blob, view) != JsonoRowState::Value) {
			continue;
		}
		auto &state = *state_data[RowIndex(state_fmt, row)];
		FoldIntoGroupState(state, view, nullptr, bind_data.merge_mode);
		state.mem.Resize(bm, GroupMergeFootprint(state));
	}
}

void JsonoGroupMergeCombine(Vector &source, Vector &target, AggregateInputData &aggr_input_data, idx_t count) {
	auto &bind_data = aggr_input_data.bind_data->Cast<GroupMergeBindData>();
	auto &bm = bind_data.buffer_manager;
	UnifiedVectorFormat source_fmt;
	source.ToUnifiedFormat(source_fmt);
	auto source_data = UnifiedVectorFormat::GetData<GroupMergeState *>(source_fmt);
	auto target_data = FlatVector::GetData<GroupMergeState *>(target);

	// Only targets grow here (a source is folded in, never moved out), so accounting the target per fold
	// is sufficient.
	if (!bind_data.shreds.empty()) {
		for (idx_t row = 0; row < count; row++) {
			auto &source_state = *source_data[RowIndex(source_fmt, row)];
			if (!source_state.has_input || !source_state.direct) {
				continue;
			}
			auto &target_state = *target_data[row];
			DirectFoldState(EnsureDirectAcc(target_state, bind_data), *source_state.direct, bind_data);
			target_state.has_input = true;
			target_state.mem.Resize(bm, GroupMergeFootprint(target_state));
		}
		return;
	}
	for (idx_t row = 0; row < count; row++) {
		auto &source_state = *source_data[RowIndex(source_fmt, row)];
		if (!source_state.has_input || !source_state.acc) {
			continue;
		}
		JsonoView source_view = ViewOfBlob(source_state.acc->value);
		if (!source_view.ParseHeader() || source_view.Slots() == 0) {
			continue;
		}
		auto &target_state = *target_data[row];
		FoldIntoGroupState(target_state, source_view, &source_state.acc->replaced, bind_data.merge_mode);
		target_state.mem.Resize(bm, GroupMergeFootprint(target_state));
	}
}

// Copy a serialized accumulator blob's six streams into the body writer at row `rid`.
// Write each group's accumulated plain blob (or an empty object for an empty/NULL group) into a
// plain JSONO struct vector `out` at row base+i. Shared by the plain finalize (writes straight
// into the result at the chunk offset) and the shredded finalize (writes a temp at base 0).
void FinalizePlainGroups(Vector &out, UnifiedVectorFormat &state_fmt, GroupMergeState *const *state_data, idx_t count,
                         idx_t base) {
	// Writes at rows [base, base+count). A group with zero non-NULL inputs (has_input false)
	// finalizes to SQL NULL, honoring the aggregate's DEFAULT_NULL_HANDLING; a group that had
	// input but whose merge collapsed to an empty object writes {}. `out` is always plain here
	// (this runs only when shreds are empty), so SetRowNull alone nulls the whole row.
	JsonoBodyWriter writer;
	writer.Init(out);
	JsonoBuilder empty_builder;

	for (idx_t i = 0; i < count; i++) {
		auto rid = i + base;
		auto &state = *state_data[RowIndex(state_fmt, i)];
		if (!state.has_input) {
			writer.SetRowNull(rid);
			continue;
		}
		if (!state.acc) {
			empty_builder.Reset();
			empty_builder.EmitObjectStart(0);
			empty_builder.EmitObjectEnd();
			writer.WriteRow(rid, empty_builder);
			continue;
		}
		// The accumulator is already a serialized blob; copy each component verbatim.
		auto &blob = state.acc->value;
		writer.WriteRowBlob(rid, blob, nonstd::string_view(blob.skips.data(), blob.skips.size()));
	}
}

void JsonoGroupMergeFinalize(Vector &states, AggregateFinalizeInputData &aggr_input_data, Vector &result, idx_t count,
                             idx_t offset) {
	UnifiedVectorFormat state_fmt;
	states.ToUnifiedFormat(state_fmt);
	auto state_data = UnifiedVectorFormat::GetData<GroupMergeState *>(state_fmt);

	auto &bind_data = aggr_input_data.bind_data->Cast<GroupMergeBindData>();
	if (bind_data.shreds.empty()) {
		FinalizePlainGroups(result, state_fmt, state_data, count, offset);
		return;
	}
	// Native shredded finalize from the direct accumulator: write each group's state straight into
	// the result — the residual blobs verbatim (skips re-emitted with the manifest of the lanes
	// actually stripped), the scalar lanes from the lane slots — with no staged reconstruct and no
	// reshred. Per scalar shred the residual decides, matching what compose(residual-authoritative)
	// + reshred used to emit:
	//   - path present in the residual (a later diverted write outranks the older lane) -> NULL
	//     lane, spill bit set (the value lives in the residual);
	//   - a non-object prefix (the parent was replaced by a scalar) -> NULL lane, no bit (absent
	//     field: the fold already deactivated the lane);
	//   - path absent and the lane active -> the lane value, no bit, manifested as stripped;
	//   - path absent and no lane -> NULL lane, no bit (absent field).
	// The fully-shredded hot case (empty residual) skips every locate.
	result.SetVectorType(VectorType::FLAT_VECTOR);
	JsonoBodyWriter writer;
	writer.Init(result);
	jsono::JsonoSpillStamp stamp;
	stamp.Init(result);
	auto &spill_ranks = bind_data.write_model.spill_ranks;
	vector<Vector *> lane_out(bind_data.shreds.size());
	for (idx_t f = 0; f < bind_data.shreds.size(); f++) {
		lane_out[f] = &jsono::JsonoShredVectorMutable(result, f);
		lane_out[f]->SetVectorType(VectorType::FLAT_VECTOR);
	}
	JsonoBuilder empty_builder;
	std::string skips_buf;
	JsonoStrippedLanes stripped_lanes(bind_data.write_model);
	for (idx_t i = 0; i < count; i++) {
		auto rid = offset + i;
		auto &state = *state_data[RowIndex(state_fmt, i)];
		auto *direct = state.direct;
		if (!state.has_input) {
			// Zero non-NULL inputs -> SQL NULL (DEFAULT_NULL_HANDLING). Null the body and the whole
			// shreds subtree so DuckDB's struct Verify sees every child of the NULL row NULL too.
			writer.SetRowNull(rid);
			JsonoSetRowMarkerNull(result, rid);
			continue;
		}
		bool live = direct && direct->kind != DirectShreddedAcc::Kind::Empty;
		if (!live) {
			// The group had input but folded to an empty object -> {} with NULL shreds (absent, no spill).
			stamp.ResetRow();
			stamp.StampRow(rid);
			empty_builder.Reset();
			empty_builder.EmitObjectStart(0);
			empty_builder.EmitObjectEnd();
			writer.WriteRow(rid, empty_builder);
			for (idx_t f = 0; f < bind_data.shreds.size(); f++) {
				FlatVector::SetNull(*lane_out[f], rid, true);
			}
			continue;
		}
		JsonoView acc_view = ViewOfBlob(direct->residual);
		// direct->residual is a self-built fold output (kind != Empty): the parse cannot fail. Fold the
		// asserted parse flag into residual_has_members so the flag is used in both build configs.
		bool acc_parsed = acc_view.ParseHeader();
		D_ASSERT(acc_parsed);
		bool residual_has_members = acc_parsed && acc_view.Slots() > 0 &&
		                            SlotTag(acc_view.SlotAt(0)) == tag::OBJ_START &&
		                            ContainerChildCount(SlotPayload(acc_view.SlotAt(0))) > 0;
		stripped_lanes.Clear();
		stamp.ResetRow();
		D_ASSERT(direct->lanes.size() == bind_data.shreds.size());
		for (idx_t f = 0; f < bind_data.shreds.size(); f++) {
			auto &plan = bind_data.shred_plan[f];
			if (plan.kind != ShredKind::Scalar) {
				// Array shreds have no lane state: their values sit fully composed in the residual.
				FlatVector::SetNull(*lane_out[f], rid, true);
				continue;
			}
			bool lane_active = direct->lanes[f].active;
			bool write_lane = false;
			if (residual_has_members) {
				idx_t depth_reached;
				switch (ClassifyResidualPath(acc_view, plan.steps, depth_reached)) {
				case ResidualPathOutcome::Present:
					// a later diverted write outranks the older lane; the value lives in the residual
					stamp.SetBit(spill_ranks[f]);
					break;
				case ResidualPathOutcome::Absent:
					if (lane_active) {
						write_lane = true;
					}
					break;
				case ResidualPathOutcome::NonObjectPrefix:
					break;
				}
			} else if (lane_active) {
				write_lane = true;
			}
			if (write_lane) {
				auto &lane = direct->lanes[f];
				auto &out = *lane_out[f];
				switch (plan.prim) {
				case jsono::JsonoScalarPrimitive::Varchar:
					FlatVector::GetDataMutable<string_t>(out)[rid] = StringVector::AddStringOrBlob(out, lane.s);
					break;
				case jsono::JsonoScalarPrimitive::Bigint:
					FlatVector::GetDataMutable<int64_t>(out)[rid] = lane.i;
					break;
				case jsono::JsonoScalarPrimitive::Ubigint:
					FlatVector::GetDataMutable<uint64_t>(out)[rid] = lane.u;
					break;
				case jsono::JsonoScalarPrimitive::Double:
					FlatVector::GetDataMutable<double>(out)[rid] = lane.d;
					break;
				case jsono::JsonoScalarPrimitive::Boolean:
					FlatVector::GetDataMutable<bool>(out)[rid] = lane.b;
					break;
				}
				stripped_lanes.Mark(f);
			} else {
				FlatVector::SetNull(*lane_out[f], rid, true);
			}
		}
		stamp.StampRow(rid);
		auto &blob = direct->residual;
		skips_buf.assign(blob.skips.data(), blob.skips.size());
		if (!stripped_lanes.Empty()) {
			JsonoAppendStrippedShredManifest(skips_buf, stripped_lanes);
		}
		writer.WriteRowBlob(rid, blob, nonstd::string_view(skips_buf.data(), skips_buf.size()));
	}
}

} // namespace

namespace {

AggregateFunction JsonoGroupMergeOrderedFunction(const char *name, bind_aggregate_function_t bind) {
	AggregateFunction fun(name, {LogicalType::ANY}, JsonoType(), AggregateFunction::StateSize<GroupMergeState>,
	                      AggregateFunction::StateInitialize<GroupMergeState, GroupMergeFunction>,
	                      JsonoGroupMergeUpdate, JsonoGroupMergeCombine, JsonoGroupMergeFinalize,
	                      FunctionNullHandling::DEFAULT_NULL_HANDLING, nullptr, bind,
	                      AggregateFunction::StateDestroy<GroupMergeState, GroupMergeFunction>);
	fun.SetOrderDependent(AggregateOrderDependent::ORDER_DEPENDENT);
	fun.SetFallible();
	return fun;
}

} // namespace

void RegisterJsonoGroupMerge(ExtensionLoader &loader) {
	loader.RegisterFunction(JsonoGroupMergeOrderedFunction("jsono_group_merge", JsonoGroupMergeIgnoreNullsBind));
	loader.RegisterFunction(JsonoGroupMergeOrderedFunction("jsono_group_patch", JsonoGroupPatchBind));
}

} // namespace duckdb
