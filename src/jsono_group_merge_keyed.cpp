#include "jsono.hpp"
#include "jsono_copy.hpp"
#include "jsono_extension.hpp"
#include "jsono_memory.hpp"
#include "jsono_merge_core.hpp"
#include "jsono_path.hpp"
#include "jsono_reader.hpp"
#include "jsono_reconstruct.hpp"
#include "jsono_row_read.hpp"
#include "jsono_scalar_write.hpp"
#include "jsono_shred.hpp"
#include "jsono_writer.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/stl_allocator.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/list_vector.hpp"
#include "duckdb/common/vector/string_vector.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/function/aggregate_function.hpp"
#include "duckdb/function/create_sort_key.hpp"
#include "duckdb/function/function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/expression_binder.hpp"
#include "duckdb/storage/buffer_manager.hpp"

#include "string_view.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {

namespace {

using namespace jsono;

// ===== Order-independent last-write-wins group merge (jsono_group_merge_max / _min) =====
//
// jsono_group_merge(value ORDER BY key) is order_dependent, so DuckDB drives it through the
// ordered-aggregate path that buffers and sorts EVERY input row before folding — O(rows) memory.
// These keyed variants take the ordering key as an ordinary second argument and keep, per path, the
// key of the write that decides it, so the aggregate is commutative and associative (registered
// WITHOUT order_dependent): DuckDB streams rows straight into Update with no buffer and state stays
// O(distinct paths per group).
//
// Semantics (docs/adr/0001-keyed-group-merge-semantics.md): the sequential RFC 7396 fold with
// IGNORE NULLS, exactly like jsono_group_merge, in key order —
//   _max(value, key)  ==  jsono_group_merge(value ORDER BY key ASC NULLS FIRST)
//   _min(value, key)  ==  jsono_group_merge(value ORDER BY key DESC NULLS FIRST)
// and jsono_group_patch_max, the fold of patches where a null member erases its key
// (docs/adr/0005-group-patch-folds-patches-where-null-erases.md) —
//   jsono_group_patch_max(value, key)  ==  jsono_group_patch(value ORDER BY key ASC NULLS FIRST)
// The patch fold keeps a null member as the non-object value of its path, with its row's key like any
// other: it erases what is older at and under the path, and the emit leaves the erased key out.
// including paths that change kind between rows: a scalar or array erases everything older at and
// under its path, and an object written after it starts afresh. Rows with an equal key form one
// shared patch (objects merge, a non-object value beats an object at its path and under it, and two
// non-object values fall to a fixed comparison of their bytes). The key is any comparable type —
// composite keys via ROW(...)/STRUCT compare lexicographically — encoded once per row into a
// sort-key blob (CreateSortKey, NULLS FIRST so a NULL key is the oldest patch) so every comparison is
// a memcmp and arbitrary types/null ordering are handled by DuckDB's own sort encoding.
//
// State is a heap-owned mutable tree. A node holds its object children and/or the newest non-object
// value written at its path with that row's sort key; children hold only writes newer than the
// node's value. The value's key outlives a returning object, so a write that Combine brings in later
// stays erased when it is older — that history is what the order-independent fold needs.
//
// Everything a state owns is allocated through the database's Allocator (Allocator::Get(context)), not
// the system malloc: in a host built with jemalloc (the default on 64-bit Linux, as in the PyPI wheels) that
// is the host's jemalloc, whose arenas the host tunes and flushes; otherwise malloc, or whatever allocator
// the host put into its config.
// Allocator::DefaultAllocator() would not do: DuckDB is linked into this extension statically with its
// own jemalloc copy, and the call from here reaches that copy's arenas instead of the host's. Every
// container carries the allocator (stl_allocator), a tree node is freed through its own containers'
// allocator, and the state keeps it for the other pieces it owns by pointer, so freeing never needs the
// bind data.

struct GroupMergeLWWBindData : public FunctionData {
	OrderModifiers modifiers;
	// IgnoreNulls for jsono_group_merge_max/_min, Patch for jsono_group_patch_max: which members of an
	// object row write their path (see LWWMemberWrites).
	MergeMode merge_mode;
	// Same sticky-shredded contract as jsono_group_merge: the result stays shredded in this type
	// (empty for a plain input). Drives the direct fold plan; only when that path declines does
	// Finalize reshred a plain result back into this type.
	vector<std::pair<string, LogicalType>> shreds;
	// Derived from `shreds` (not part of Equals): the direct fold's lane split — scalar lanes, list
	// lanes, and the lanes the direct path can only serve by overlaying them back into the residual —
	// plus the text-lane numbering and the write-side tables Finalize emits manifests and spill bits
	// from. Update, Combine and Finalize all need them, and building them decodes every lane name, so
	// they belong to the bind rather than to each call.
	vector<ReconShred> scalar_shreds;
	vector<ReconShred> list_shreds;
	vector<idx_t> overlay_shreds;
	vector<idx_t> scalar_text_indices;
	ShredWriteSet write;
	// A direct lane's path lies under another's ($.a and $.a.b): the direct finalize cannot place both,
	// so a group with lane values takes the fold-and-reshred route (see LWWLanesNeedTreeFold).
	bool nested_lane_paths = false;
	// Carried into Update/Combine to account the LWW tree/lane growth; re-captured on plan round-trips
	// (no serialize callback, so deserialize re-runs the bind).
	BufferManager &buffer_manager;
	// Where every state allocates; handed to each state at Initialize. Database-lifetime, like the buffer
	// manager, so it outlives the states.
	Allocator &allocator;

	GroupMergeLWWBindData(OrderModifiers modifiers, MergeMode merge_mode, BufferManager &buffer_manager,
	                      Allocator &allocator)
	    : modifiers(modifiers), merge_mode(merge_mode), buffer_manager(buffer_manager), allocator(allocator) {
	}

	void BuildShredPlan();

	unique_ptr<FunctionData> Copy() const override {
		// Copy every member, by copy-construction rather than by listing them and rebuilding the derived
		// tables: a hand-written list makes a new member's absence silent, and rebuilding hides it twice
		// over by producing a plausible copy that is missing whatever the list forgot.
		return make_uniq<GroupMergeLWWBindData>(*this);
	}

	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<GroupMergeLWWBindData>();
		return modifiers == other.modifiers && merge_mode == other.merge_mode && shreds == other.shreds;
	}
};

template <class T>
using LWWVector = std::vector<T, stl_allocator<T>>;
using LWWString = std::basic_string<char, std::char_traits<char>, stl_allocator<char>>;
using LWWBlob = BasicOwnedJsonoBlob<LWWString>;

// A single object or array of objects in the state's allocator. The containers inside the objects
// allocate through it on their own; these place and free the objects themselves (DuckDB's
// AllocateObject/DestroyObject are bound to DefaultAllocator()). A constructor that throws leaves nothing
// allocated: the pointer has not reached the state yet, so Destroy would never free it.
template <class T, class... ARGS>
T *NewLWWObject(Allocator &allocator, ARGS &&... args) {
	stl_allocator<T> typed(allocator);
	auto object = typed.allocate(1);
	try {
		typed.construct(object, std::forward<ARGS>(args)...);
	} catch (...) {
		typed.deallocate(object, 1);
		throw;
	}
	return object;
}

template <class T>
void DeleteLWWObject(Allocator &allocator, T *object) {
	if (!object) {
		return;
	}
	stl_allocator<T> typed(allocator);
	typed.destroy(object);
	typed.deallocate(object, 1);
}

template <class T, class... ARGS>
T *NewLWWArray(Allocator &allocator, idx_t count, ARGS &&... args) {
	stl_allocator<T> typed(allocator);
	auto objects = typed.allocate(count);
	try {
		std::uninitialized_fill_n(objects, count, T(std::forward<ARGS>(args)...));
	} catch (...) {
		typed.deallocate(objects, count);
		throw;
	}
	return objects;
}

template <class T>
void DeleteLWWArray(Allocator &allocator, T *objects, idx_t count) {
	if (!objects) {
		return;
	}
	std::destroy_n(objects, count);
	stl_allocator<T>(allocator).deallocate(objects, count);
}

struct LWWTreeNode;

// A node frees itself through its own containers' allocator: a child pointer carries none of its own.
struct LWWTreeNodeDeleter {
	void operator()(LWWTreeNode *node) const;
};

using LWWTreeNodePtr = std::unique_ptr<LWWTreeNode, LWWTreeNodeDeleter>;

// A string frees itself through its own allocator.
struct LWWStringDeleter {
	void operator()(LWWString *string) const {
		DeleteLWWObject(string->get_allocator().GetAllocator(), string);
	}
};

using LWWStringPtr = std::unique_ptr<LWWString, LWWStringDeleter>;

struct LWWScalarValue {
	uint64_t slot = 0;
	uint64_t num = 0;
	uint32_t length = 0;
};

constexpr uint32_t LWW_INVALID_SORT_KEY_ID = std::numeric_limits<uint32_t>::max();

struct LWWScalarLane {
	bool has_value = false;
	uint32_t sort_key_id = LWW_INVALID_SORT_KEY_ID;
	uint64_t value_bits = 0;
};

struct LWWListElement {
	LWWScalarValue value;
	LWWString text;

	explicit LWWListElement(Allocator &allocator) : text(allocator) {
	}
};

struct LWWListValue {
	LWWVector<LWWListElement> elements;
	LWWBlob skeleton;

	explicit LWWListValue(Allocator &allocator) : elements(allocator), skeleton(allocator) {
	}
};

struct LWWListLane {
	bool has_value = false;
	uint32_t sort_key_id = LWW_INVALID_SORT_KEY_ID;
	LWWListValue value;

	explicit LWWListLane(Allocator &allocator) : value(allocator) {
	}
};

// Update stores a row's sort key once however many lanes it wins, and each lane holds the key's id. A key is
// freed as soon as no lane holds it, so the state keeps at most one key per lane however many rows have won
// them.
struct LWWLaneSortKeyEntry {
	LWWString bytes;
	uint32_t lanes = 0;

	explicit LWWLaneSortKeyEntry(Allocator &allocator) : bytes(allocator) {
	}
};

struct LWWLaneSortKeys {
	LWWVector<LWWLaneSortKeyEntry> entries;
	LWWVector<uint32_t> free_ids;
	// The key stored last: the other lanes of the same row, and the next row with an equal key, share it.
	uint32_t last_id = LWW_INVALID_SORT_KEY_ID;

	explicit LWWLaneSortKeys(Allocator &allocator) : entries(allocator), free_ids(allocator) {
	}
};

struct GroupMergeLWWState {
	// The bind's allocator: everything below is allocated through it.
	Allocator *allocator;
	LWWTreeNode *root;
	LWWScalarLane *scalar_lanes;
	idx_t scalar_lane_count;
	LWWString *scalar_texts;
	idx_t scalar_text_lane_count;
	LWWListLane *list_lanes;
	idx_t list_lane_count;
	LWWLaneSortKeys *lane_sort_keys;
	bool has_input;
	JsonoMemoryReservation mem;
	// Signed accounting for keyed Update: every fold that changes the state adds the exact change of
	// GroupMergeLWWFootprint here, growth and shrink alike, and the account step settles it against `mem`.
	// Combine stays walk-based and resets it after its exact Resize.
	int64_t mem_pending;
};

struct GroupMergeLWWFunction {
	static void Initialize(GroupMergeLWWState &state, Allocator &allocator) {
		state.allocator = &allocator;
		state.root = nullptr;
		state.scalar_lanes = nullptr;
		state.scalar_lane_count = 0;
		state.scalar_texts = nullptr;
		state.scalar_text_lane_count = 0;
		state.list_lanes = nullptr;
		state.list_lane_count = 0;
		state.lane_sort_keys = nullptr;
		state.has_input = false;
		state.mem.reserved = 0;
		state.mem.buffer_manager = nullptr;
		state.mem_pending = 0;
	}

	template <class STATE>
	static void Destroy(STATE &state, AggregateInputData &) {
		state.mem.Release();
		// The hash table zeroes the memory of a state with a destructor before Initialize and destroys it
		// even when an error came in between (TupleDataAllocator::Build): such a state owns nothing.
		if (!state.allocator) {
			return;
		}
		auto &allocator = *state.allocator;
		DeleteLWWObject(allocator, state.root);
		DeleteLWWArray(allocator, state.scalar_lanes, state.scalar_lane_count);
		DeleteLWWArray(allocator, state.scalar_texts, state.scalar_text_lane_count);
		DeleteLWWArray(allocator, state.list_lanes, state.list_lane_count);
		DeleteLWWObject(allocator, state.lane_sort_keys);
		state.root = nullptr;
		state.scalar_lanes = nullptr;
		state.scalar_lane_count = 0;
		state.scalar_texts = nullptr;
		state.scalar_text_lane_count = 0;
		state.list_lanes = nullptr;
		state.list_lane_count = 0;
		state.lane_sort_keys = nullptr;
		state.has_input = false;
		state.mem_pending = 0;
	}
};

struct LWWObjectChild {
	LWWString key;
	LWWTreeNodePtr node;

	LWWObjectChild(LWWString key, LWWTreeNodePtr node) : key(std::move(key)), node(std::move(node)) {
	}

	LWWObjectChild(LWWObjectChild &&) = default;
	LWWObjectChild &operator=(LWWObjectChild &&) = default;
	LWWObjectChild(const LWWObjectChild &) = delete;
	LWWObjectChild &operator=(const LWWObjectChild &) = delete;
};

// The newest non-object value at this path (`has_value`: a scalar, an array, or a JSON null — at the
// root the document, below it the erasure of a patch) with its row's sort key, plus the object children
// written after it — each child holds only writes newer than this value. `object_key` is the newest key
// of an object write here that left no child: `{}` in a patch, or at the root an object whose members
// all strip away; such a write makes the path an object with nothing under it to say so. It is kept only
// while newer than the value (nullptr otherwise). A non-root node with none of the three is removed.
struct LWWTreeNode {
	bool has_value = false;
	LWWVector<LWWObjectChild> children;
	LWWString sort_key;
	LWWBlob value;
	LWWStringPtr object_key;

	explicit LWWTreeNode(Allocator &allocator) : children(allocator), sort_key(allocator), value(allocator) {
	}
};

// The allocator a node's subtree lives in: new children and values under it take the same one.
Allocator &LWWNodeAllocator(const LWWTreeNode &node) {
	return node.sort_key.get_allocator().GetAllocator();
}

void LWWTreeNodeDeleter::operator()(LWWTreeNode *node) const {
	DeleteLWWObject(LWWNodeAllocator(*node), node);
}

LWWTreeNodePtr NewLWWTreeNode(Allocator &allocator) {
	return LWWTreeNodePtr(NewLWWObject<LWWTreeNode>(allocator, allocator));
}

// A node is an object exactly when object writes newer than its value left children or an object key.
bool LWWNodeIsObject(const LWWTreeNode &node) {
	return !node.has_value || !node.children.empty() || node.object_key;
}

// A child whose value is a JSON null: a patch erased its key, and the emit leaves it out. The node stays
// in the state so that an older write Combine brings in later stays erased.
bool LWWNodeIsErasure(const LWWTreeNode &node) {
	if (LWWNodeIsObject(node)) {
		return false;
	}
	// Every leaf write serializes a whole value, so the first slot is there.
	D_ASSERT(node.value.slots.size() >= JSONO_HEADER_SIZE + sizeof(uint64_t));
	uint64_t slot;
	std::memcpy(&slot, node.value.slots.data() + JSONO_HEADER_SIZE, sizeof(uint64_t));
	return SlotTag(slot) == tag::VAL_NULL;
}

// Only the Patch fold writes erasures, so the other forms skip the read of every child's node and value
// that the erasure check costs.
bool LWWWritesErasures(MergeMode merge_mode) {
	return merge_mode == MergeMode::Patch;
}

// Whether the emit leaves the child out as erased.
bool LWWChildErased(const LWWObjectChild &child, MergeMode merge_mode) {
	return LWWWritesErasures(merge_mode) && LWWNodeIsErasure(*child.node);
}

struct LWWTreeScratch {
	JsonoBuilder builder;
	OwnedJsonoBlob candidate;
	// Owned-heap change accumulated by one MergeIncomingLWWNode call, so a per-row fold can add it to the
	// group's mem_pending without re-walking the tree. Reset before each top-level merge (see FoldRowLWW).
	int64_t bytes_delta = 0;
};

int64_t BytesDelta(idx_t before, idx_t after) {
	return int64_t(after) - int64_t(before);
}

idx_t LWWObjectKeyBytes(const LWWStringPtr &key) {
	return key ? sizeof(LWWString) + key->capacity() : 0;
}

// Owned-heap bytes of the node's own value (the part a value write or clear changes).
idx_t LWWNodeValueBytes(const LWWTreeNode &node) {
	return node.sort_key.capacity() + BlobBytes(node.value);
}

// Owned-heap bytes of one LWW tree node (its winning value blob, sort key, and object children,
// recursively). Walks the whole subtree: Combine pays that once per distinct state
// (see AccountDistinctStates), Update only on a subtree the row created or a node it dropped.
idx_t LWWTreeNodeBytes(const LWWTreeNode &node) {
	idx_t bytes = sizeof(LWWTreeNode) + LWWNodeValueBytes(node) + LWWObjectKeyBytes(node.object_key);
	bytes += node.children.capacity() * sizeof(LWWObjectChild);
	for (auto &child : node.children) {
		bytes += child.key.capacity();
		if (child.node) {
			bytes += LWWTreeNodeBytes(*child.node);
		}
	}
	return bytes;
}

// Owned-heap bytes of one direct list-shred lane value (its skeleton blob and element texts). Shared by
// the footprint walk and the incremental MergeLWWListLane delta so both measure the lane identically.
idx_t LWWListValueBytes(const LWWListValue &value) {
	idx_t bytes = BlobBytes(value.skeleton);
	bytes += value.elements.capacity() * sizeof(LWWListElement);
	for (auto &element : value.elements) {
		bytes += element.text.capacity();
	}
	return bytes;
}

// The scalar text array and each string's capacity(), which is non-zero even when empty (SSO).
idx_t LWWScalarTextBytes(const GroupMergeLWWState &state) {
	idx_t bytes = state.scalar_text_lane_count * sizeof(LWWString);
	for (idx_t i = 0; i < state.scalar_text_lane_count; i++) {
		bytes += state.scalar_texts[i].capacity();
	}
	return bytes;
}

idx_t GroupMergeLWWFootprint(const GroupMergeLWWState &state) {
	idx_t bytes = 0;
	if (state.root) {
		bytes += LWWTreeNodeBytes(*state.root);
	}
	bytes += state.scalar_lane_count * sizeof(LWWScalarLane);
	bytes += LWWScalarTextBytes(state);
	bytes += state.list_lane_count * sizeof(LWWListLane);
	if (state.list_lanes) {
		for (idx_t i = 0; i < state.list_lane_count; i++) {
			bytes += LWWListValueBytes(state.list_lanes[i].value);
		}
	}
	if (state.lane_sort_keys) {
		auto &keys = *state.lane_sort_keys;
		bytes += sizeof(LWWLaneSortKeys) + keys.entries.capacity() * sizeof(LWWLaneSortKeyEntry) +
		         keys.free_ids.capacity() * sizeof(uint32_t);
		for (auto &entry : keys.entries) {
			bytes += entry.bytes.capacity();
		}
	}
	return bytes;
}

idx_t LWWSettledBytes(const GroupMergeLWWState &state) {
	return idx_t(int64_t(state.mem.reserved) + state.mem_pending);
}

// Incremental accounting for keyed group_merge Update. Each fold pushes the exact change it made to the
// state's owned heap into state.mem_pending; here we settle it against the reservation, reserving a net
// growth (which throws the engine OOM if it breaches max_memory) and freeing a net shrink. Outside the
// D_ASSERT the footprint is never walked, and a state whose rows all lost the merge has nothing pending --
// that is what keeps the steady state free of a per-chunk O(tree) cost. Dedupe across rows sharing a state
// is free: the first row settles its pending and zeroes it, so later rows on the same state short-circuit.
template <class StateFor>
void AccountLWWUpdateStates(idx_t count, BufferManager &bm, StateFor state_for) {
	for (idx_t row = 0; row < count; row++) {
		auto &s = state_for(row);
		if (s.mem_pending == 0) {
			continue;
		}
		// A breach means a site changes the state without adding the change to mem_pending -- fix the site,
		// do not relax this.
		D_ASSERT(GroupMergeLWWFootprint(s) == LWWSettledBytes(s));
		s.mem.Resize(bm, LWWSettledBytes(s));
		s.mem_pending = 0;
	}
}

int CompareRawBytes(const char *a, size_t na, const char *b, size_t nb) {
	auto n = std::min(na, nb);
	if (n > 0) {
		int c = std::memcmp(a, b, n);
		if (c != 0) {
			return c;
		}
	}
	return na < nb ? -1 : (na > nb ? 1 : 0);
}

// std::string binds here via the implicit string_view conversion, yielding the same pointer+size
// the explicit per-type overloads built by hand. One wrapper covers every (string|string_view) pair.
int CompareRawBytes(nonstd::string_view a, nonstd::string_view b) {
	return CompareRawBytes(a.data(), a.size(), b.data(), b.size());
}

void AssignBytes(LWWString &out, nonstd::string_view bytes) {
	out.resize(bytes.size());
	if (bytes.size() > 0) {
		std::memcpy(&out[0], bytes.data(), bytes.size());
	}
}

// Returns the id of a stored copy of K without giving it to a lane: the caller passes the id to
// SetLWWLaneSortKey before it stores another key. All equality and order checks compare bytes, so a key
// equal to one stored earlier than the last may take a second entry.
uint32_t StoreLWWLaneSortKey(GroupMergeLWWState &state, nonstd::string_view K) {
	if (!state.lane_sort_keys) {
		state.lane_sort_keys = NewLWWObject<LWWLaneSortKeys>(*state.allocator, *state.allocator);
		state.mem_pending += int64_t(sizeof(LWWLaneSortKeys));
	}
	auto &keys = *state.lane_sort_keys;
	if (keys.last_id != LWW_INVALID_SORT_KEY_ID && CompareRawBytes(keys.entries[keys.last_id].bytes, K) == 0) {
		return keys.last_id;
	}
	uint32_t id;
	if (!keys.free_ids.empty()) {
		id = keys.free_ids.back();
		keys.free_ids.pop_back();
	} else {
		if (keys.entries.size() >= LWW_INVALID_SORT_KEY_ID) {
			throw InternalException("jsono_group_merge: too many lane sort keys in one aggregate state");
		}
		idx_t cap_before = keys.entries.capacity();
		keys.entries.emplace_back(*state.allocator);
		state.mem_pending += int64_t((keys.entries.capacity() - cap_before) * sizeof(LWWLaneSortKeyEntry) +
		                             keys.entries.back().bytes.capacity());
		id = uint32_t(keys.entries.size() - 1);
	}
	auto &bytes = keys.entries[id].bytes;
	idx_t before = bytes.capacity();
	AssignBytes(bytes, K);
	state.mem_pending += BytesDelta(before, bytes.capacity());
	keys.last_id = id;
	return id;
}

void ReleaseLWWLaneSortKey(GroupMergeLWWState &state, uint32_t id) {
	auto &keys = *state.lane_sort_keys;
	auto &entry = keys.entries[id];
	if (--entry.lanes > 0) {
		return;
	}
	idx_t before = entry.bytes.capacity();
	LWWString(entry.bytes.get_allocator()).swap(entry.bytes);
	idx_t free_cap_before = keys.free_ids.capacity();
	keys.free_ids.push_back(id);
	state.mem_pending += BytesDelta(before, entry.bytes.capacity()) +
	                     int64_t((keys.free_ids.capacity() - free_cap_before) * sizeof(uint32_t));
	// The key stored last always has a lane: every store is followed by giving the key to a lane.
	D_ASSERT(keys.last_id != id);
}

// Gives the lane the key `id` and frees the key it held when no other lane holds it. The new key is taken
// before the old one is released: a lane that wins with an equal key may get back the id it holds.
void SetLWWLaneSortKey(GroupMergeLWWState &state, uint32_t &lane_id, uint32_t id) {
	state.lane_sort_keys->entries[id].lanes++;
	if (lane_id != LWW_INVALID_SORT_KEY_ID) {
		ReleaseLWWLaneSortKey(state, lane_id);
	}
	lane_id = id;
}

nonstd::string_view LWWLaneSortKey(const GroupMergeLWWState &state, uint32_t sort_key_id) {
	if (!state.lane_sort_keys || sort_key_id >= state.lane_sort_keys->entries.size()) {
		throw InternalException("jsono_group_merge: invalid lane sort-key reference");
	}
	auto &key = state.lane_sort_keys->entries[sort_key_id].bytes;
	return nonstd::string_view(key.data(), key.size());
}

// BlobBytes counts a blob by size, and crediting a shrink frees that much reservation, so a write that
// replaced a large value must not keep its buffer: assigning over a string keeps the capacity. A buffer
// within the string's own growth policy (twice the size) stays. `replaced_bytes` is the BlobBytes of what
// the write replaced: a small value leaves a small buffer, so the hot path of small values over small ones
// pays one compare, and the constant bounds what a node can hold uncounted.
constexpr idx_t kBlobSlackBytes = 256;

template <class STRING>
bool HoldsBlobSlack(const STRING &bytes, idx_t size) {
	return bytes.capacity() > 2 * size + kBlobSlackBytes;
}

bool HoldsBlobSlack(const LWWBlob &blob) {
	for (auto *bytes : {&blob.slots, &blob.key_heap, &blob.string_heap, &blob.skips, &blob.lengths, &blob.nums}) {
		if (HoldsBlobSlack(*bytes, bytes->size())) {
			return true;
		}
	}
	return false;
}

void ReleaseBlobSlack(LWWBlob &blob, idx_t replaced_bytes) {
	if (replaced_bytes <= kBlobSlackBytes) {
		return;
	}
	for (auto *bytes : {&blob.slots, &blob.key_heap, &blob.string_heap, &blob.skips, &blob.lengths, &blob.nums}) {
		if (HoldsBlobSlack(*bytes, bytes->size())) {
			bytes->shrink_to_fit();
		}
	}
}

// A scratch document into the state: the copy lands in the state's allocator.
void AssignLWWBlob(LWWBlob &out, const OwnedJsonoBlob &in) {
	out.slots.assign(in.slots.data(), in.slots.size());
	out.key_heap.assign(in.key_heap.data(), in.key_heap.size());
	out.string_heap.assign(in.string_heap.data(), in.string_heap.size());
	out.skips.assign(in.skips.data(), in.skips.size());
	out.lengths.assign(in.lengths.data(), in.lengths.size());
	out.nums.assign(in.nums.data(), in.nums.size());
}

template <class STRING>
void WriteScalarLeafHeader(BasicOwnedJsonoBlob<STRING> &out, uint64_t slot) {
	out.slots.resize(JSONO_HEADER_SIZE + sizeof(uint64_t));
	WriteJsonoHeaderInto(reinterpret_cast<uint8_t *>(&out.slots[0]), flags::SORTED_KEYS);
	std::memcpy(&out.slots[JSONO_HEADER_SIZE], &slot, sizeof(uint64_t));
	out.key_heap.clear();
	out.string_heap.clear();
	out.lengths.clear();
	out.nums.clear();
	out.skips.resize(sizeof(ContainerMetadataHeader));
	WriteEmptyMetadataInto(reinterpret_cast<uint8_t *>(&out.skips[0]));
}

template <class STRING>
void StoreScalarLeafBlob(const JsonoView &view, JsonoCursor &cursor, BasicOwnedJsonoBlob<STRING> &out) {
	auto slot = view.SlotAt(cursor.pos);
	WriteScalarLeafHeader(out, slot);
	switch (ClassifyRawScalarSlot(slot)) {
	case RawScalarValueKind::LengthHeap: {
		auto len = view.LengthAt(cursor.length_cursor);
		auto s = view.StringAt(cursor.string_cursor, len);
		if (HoldsBlobSlack(out.string_heap, s.size())) {
			// Dropped before the write: shrink_to_fit after it would copy the string a second time.
			STRING(out.string_heap.get_allocator()).swap(out.string_heap);
		}
		out.string_heap.assign(s.data(), s.size());
		out.lengths.assign(reinterpret_cast<const char *>(&len), sizeof(uint32_t));
		cursor.string_cursor += len;
		cursor.length_cursor++;
		cursor.pos++;
		return;
	}
	case RawScalarValueKind::Number: {
		auto num = view.NumAt(cursor.num_cursor);
		out.nums.assign(reinterpret_cast<const char *>(&num), sizeof(uint64_t));
		cursor.num_cursor++;
		cursor.pos++;
		return;
	}
	case RawScalarValueKind::Literal:
		cursor.pos++;
		return;
	}
}

// Deterministic total order over two standalone JSONO leaf blobs, used only to break an exact key
// tie so the fold stays order-independent. This matches the old builder-vector order: slots
// without JSONO header, then string_heap, nums, key_heap, lengths.
template <class STRING_A, class STRING_B>
int CompareBlobValueTie(const BasicOwnedJsonoBlob<STRING_A> &a, const BasicOwnedJsonoBlob<STRING_B> &b) {
	if (a.slots.size() < JSONO_HEADER_SIZE || b.slots.size() < JSONO_HEADER_SIZE) {
		throw InternalException("jsono_group_merge: malformed leaf blob");
	}
	if (int c = CompareRawBytes(a.slots.data() + JSONO_HEADER_SIZE, a.slots.size() - JSONO_HEADER_SIZE,
	                            b.slots.data() + JSONO_HEADER_SIZE, b.slots.size() - JSONO_HEADER_SIZE)) {
		return c;
	}
	if (int c = CompareRawBytes(a.string_heap, b.string_heap)) {
		return c;
	}
	if (int c = CompareRawBytes(a.nums, b.nums)) {
		return c;
	}
	if (int c = CompareRawBytes(a.key_heap, b.key_heap)) {
		return c;
	}
	return CompareRawBytes(a.lengths, b.lengths);
}

bool LWWScalarValueHasNum(const LWWScalarValue &value) {
	auto slot_tag = SlotTag(value.slot);
	if (slot_tag == tag::VAL_INT60 || slot_tag == tag::VAL_DEC60) {
		return true;
	}
	if (slot_tag != tag::VAL_EXT) {
		return false;
	}
	auto subtype = ExtSubtype(value.slot);
	return subtype == ext_subtype::INT64 || subtype == ext_subtype::UINT64 || subtype == ext_subtype::DOUBLE;
}

bool LWWScalarValueHasLength(const LWWScalarValue &value) {
	auto slot_tag = SlotTag(value.slot);
	if (slot_tag == tag::VAL_STR_HEAP) {
		return true;
	}
	return slot_tag == tag::VAL_EXT && ExtSubtype(value.slot) == ext_subtype::NUMBER;
}

void SerializeLWWScalarValueToBlob(const LWWScalarValue &value, nonstd::string_view text, OwnedJsonoBlob &out) {
	WriteScalarLeafHeader(out, value.slot);
	if (LWWScalarValueHasLength(value)) {
		out.string_heap.assign(text.data(), text.size());
		out.lengths.assign(reinterpret_cast<const char *>(&value.length), sizeof(uint32_t));
	}
	if (LWWScalarValueHasNum(value)) {
		out.nums.assign(reinterpret_cast<const char *>(&value.num), sizeof(uint64_t));
	}
}

void EmitLWWScalarValue(const LWWScalarValue &value, nonstd::string_view text, const LogicalType &type,
                        JsonoBuilder &builder) {
	auto primitive = JsonoScalarPrimitiveFromType(type, "jsono_group_merge direct list lane");
	switch (primitive) {
	case JsonoScalarPrimitive::Varchar:
		builder.EmitString(text);
		return;
	case JsonoScalarPrimitive::Bigint: {
		int64_t v;
		std::memcpy(&v, &value.num, sizeof(v));
		builder.EmitInt(v);
		return;
	}
	case JsonoScalarPrimitive::Ubigint:
		builder.EmitUInt(value.num);
		return;
	case JsonoScalarPrimitive::Double: {
		double v;
		std::memcpy(&v, &value.num, sizeof(v));
		builder.EmitDouble(v);
		return;
	}
	case JsonoScalarPrimitive::Boolean:
		builder.EmitBool(SlotTag(value.slot) == tag::VAL_TRUE);
		return;
	}
}

void SerializeLWWListValueToBlob(const LWWListValue &value, const LogicalType &type, OwnedJsonoBlob &out,
                                 JsonoBuilder &builder) {
	builder.Reset();
	builder.EmitArrayStart();
	auto &element_type = ListType::GetChildType(type);
	for (auto &element : value.elements) {
		EmitLWWScalarValue(element.value, nonstd::string_view(element.text.data(), element.text.size()), element_type,
		                   builder);
	}
	builder.EmitArrayEnd();
	SerializeBuilderToBlob(builder, out);
}

int CompareLWWListValueTie(const LWWListValue &a, const LWWListValue &b, const LogicalType &type) {
	// Never destroyed on purpose — TLS destructors corrupt the mingw heap; see FoldIntoGroupState in
	// jsono_group_merge.cpp.
	static thread_local JsonoBuilder &builder_a = *(new JsonoBuilder());
	static thread_local JsonoBuilder &builder_b = *(new JsonoBuilder());
	static thread_local OwnedJsonoBlob &blob_a = *(new OwnedJsonoBlob());
	static thread_local OwnedJsonoBlob &blob_b = *(new OwnedJsonoBlob());
	SerializeLWWListValueToBlob(a, type, blob_a, builder_a);
	SerializeLWWListValueToBlob(b, type, blob_b, builder_b);
	return CompareBlobValueTie(blob_a, blob_b);
}

int CompareLWWListValueTie(const LWWListValue &a, const LogicalType &type, const LWWBlob &b) {
	// Never destroyed on purpose — TLS destructors corrupt the mingw heap; see FoldIntoGroupState in
	// jsono_group_merge.cpp.
	static thread_local JsonoBuilder &builder = *(new JsonoBuilder());
	static thread_local OwnedJsonoBlob &blob = *(new OwnedJsonoBlob());
	SerializeLWWListValueToBlob(a, type, blob, builder);
	return CompareBlobValueTie(blob, b);
}

size_t FindLWWChildIndex(const LWWVector<LWWObjectChild> &children, nonstd::string_view key) {
	size_t lo = 0;
	size_t hi = children.size();
	while (lo < hi) {
		auto mid = lo + (hi - lo) / 2;
		auto &stored = children[mid].key;
		if (CompareJsonoKeys(nonstd::string_view(stored.data(), stored.size()), key) < 0) {
			lo = mid + 1;
		} else {
			hi = mid;
		}
	}
	return lo;
}

void ClearLWWNodeValue(LWWTreeNode &node) {
	idx_t replaced_bytes = BlobBytes(node.value);
	node.has_value = false;
	node.sort_key.clear();
	node.value = LWWBlob(node.sort_key.get_allocator());
	// The move assignment above may keep the buffers too (libstdc++).
	ReleaseBlobSlack(node.value, replaced_bytes);
	D_ASSERT(replaced_bytes <= kBlobSlackBytes || !HoldsBlobSlack(node.value));
}

// Removed: a node with no value, children or object key says nothing about its path (see LWWTreeNode).
bool LWWNodeIsEmpty(const LWWTreeNode &node) {
	return !node.has_value && node.children.empty() && !node.object_key;
}

// Record an object write with key K that left no child at `node`; returns the footprint change.
int64_t RecordLWWObjectKey(LWWTreeNode &node, nonstd::string_view K) {
	if (node.has_value && CompareRawBytes(node.sort_key, K) >= 0) {
		return 0;
	}
	if (node.object_key && CompareRawBytes(*node.object_key, K) >= 0) {
		return 0;
	}
	idx_t before = LWWObjectKeyBytes(node.object_key);
	if (!node.object_key) {
		auto &allocator = LWWNodeAllocator(node);
		node.object_key = LWWStringPtr(NewLWWObject<LWWString>(allocator, allocator));
	}
	AssignBytes(*node.object_key, K);
	return BytesDelta(before, LWWObjectKeyBytes(node.object_key));
}

// The object key only matters while it is newer than the node's value; returns the footprint released.
JSONO_ALWAYS_INLINE idx_t DropStaleLWWObjectKey(LWWTreeNode &node) {
	if (!node.object_key || !node.has_value || CompareRawBytes(*node.object_key, node.sort_key) > 0) {
		return 0;
	}
	idx_t released = LWWObjectKeyBytes(node.object_key);
	node.object_key.reset();
	return released;
}

idx_t PruneLWWTreeNode(LWWTreeNode &node, nonstd::string_view floor);

// Drop every write under `node` that is no newer than `floor` — a non-object value at the node's
// path or above it with that key erased them — and the children left empty. Returns the footprint bytes
// this released: summed as the walk drops them, so nothing that stays is measured.
idx_t PruneLWWChildren(LWWTreeNode &node, nonstd::string_view floor) {
	idx_t released = 0;
	idx_t kept = 0;
	for (idx_t i = 0; i < node.children.size(); i++) {
		auto &child = node.children[i];
		released += PruneLWWTreeNode(*child.node, floor);
		if (LWWNodeIsEmpty(*child.node)) {
			released += child.key.capacity() + LWWTreeNodeBytes(*child.node);
			continue;
		}
		if (kept != i) {
			// Swapped rather than move-assigned: a move assignment may copy a short key into the dropped
			// child's larger buffer (libstdc++), and the kept key would no longer have the capacity it was
			// accounted with.
			std::swap(node.children[kept], child);
		}
		kept++;
	}
	node.children.erase(node.children.begin() + kept, node.children.end());
	return released;
}

// Same for the node itself, which the caller drops when it is left empty. Children of a surviving value
// are newer than it, so the walk stops there.
idx_t PruneLWWTreeNode(LWWTreeNode &node, nonstd::string_view floor) {
	idx_t released = 0;
	if (node.has_value) {
		if (CompareRawBytes(node.sort_key, floor) > 0) {
			return 0;
		}
		idx_t before = LWWNodeValueBytes(node);
		ClearLWWNodeValue(node);
		released += before - LWWNodeValueBytes(node);
	}
	if (node.object_key && CompareRawBytes(*node.object_key, floor) <= 0) {
		released += LWWObjectKeyBytes(node.object_key);
		node.object_key.reset();
	}
	released += PruneLWWChildren(node, floor);
	return released;
}

// The newer of two optional keys (nullptr: none). Floors are the newest non-object value keys on a
// path's strict ancestors.
const LWWString *NewerLWWKey(const LWWString *a, const LWWString *b) {
	if (!a) {
		return b;
	}
	if (!b) {
		return a;
	}
	return CompareRawBytes(*a, *b) >= 0 ? a : b;
}

bool LWWKeyIsNewer(const LWWString *a, const LWWString *b) {
	return a && (!b || CompareRawBytes(*a, *b) > 0);
}

// The root keys the caller keeps outside the tree; only the walk of the root object gets them.
bool LWWRootKeySkipped(const vector<nonstd::string_view> *root_skip_keys, nonstd::string_view key) {
	if (!root_skip_keys) {
		return false;
	}
	for (auto skip_key : *root_skip_keys) {
		if (skip_key == key) {
			return true;
		}
	}
	return false;
}

template <class STRING>
void SerializeIncomingLWWLeaf(const JsonoView &view, JsonoCursor &cursor, BasicOwnedJsonoBlob<STRING> &out,
                              LWWTreeScratch &scratch, size_t depth) {
	if (SlotTag(view.SlotAt(cursor.pos)) != tag::ARR_START) {
		StoreScalarLeafBlob(view, cursor, out);
		return;
	}
	scratch.builder.Reset();
	EmitValueVerbatim(view, cursor, scratch.builder, depth);
	SerializeBuilderToBlob(scratch.builder, out);
}

void StoreLWWLeafFromIncoming(LWWTreeNode &node, const JsonoView &view, JsonoCursor &cursor, nonstd::string_view K,
                              LWWTreeScratch &scratch, size_t depth) {
	// Metadata before the value emit: the keyed tie-break reads node.sort_key.
	node.has_value = true;
	AssignBytes(node.sort_key, K);
	SerializeIncomingLWWLeaf(view, cursor, node.value, scratch, depth);
}

// The members of an object row that write their path: under IgnoreNulls those that survive the strip;
// under Patch every member — a null is the value that erases its key, `{}` an object.
bool LWWMemberWrites(const JsonoView &view, size_t pos, MergeMode merge_mode) {
	return merge_mode == MergeMode::Patch || MemberSurvivesStrip(view, pos, MergeMode::IgnoreNulls);
}

void BuildIncomingLWWNode(LWWTreeNode &node, const JsonoView &V, JsonoCursor &cursor, nonstd::string_view K,
                          MergeMode merge_mode, LWWTreeScratch &scratch, size_t depth,
                          const vector<nonstd::string_view> *root_skip_keys = nullptr);

// Walk the object row at `cursor` and hand each member that writes its path (LWWMemberWrites) to
// `on_member(key, value_cursor)`, which consumes the value; a member whose root key the caller skips is
// passed over. Leaves `cursor` past the object. Returns whether any member writes, a skipped one too: the
// skipped root keys are list lanes kept outside the tree, still members of the object.
template <class ON_MEMBER>
JSONO_ALWAYS_INLINE bool ForEachWritingLWWMember(const JsonoView &V, JsonoCursor &cursor, MergeMode merge_mode,
                                                 size_t depth, const vector<nonstd::string_view> *root_skip_keys,
                                                 ON_MEMBER &&on_member) {
	if (depth > JSONO_MAX_NESTING_DEPTH) {
		throw InvalidInputException("JSONO nesting depth exceeds maximum of %llu",
		                            (unsigned long long)JSONO_MAX_NESTING_DEPTH);
	}
	auto layout = ReadObjectLayout(V, cursor.pos);
	JsonoCursor vc = cursor;
	vc.pos = layout.value_start;
	bool any_member = false;
	for (size_t i = 0; i < layout.key_count; i++) {
		auto key_slot = V.SlotAt(layout.key_start + i);
		if (SlotTag(key_slot) != tag::KEY) {
			throw InvalidInputException("malformed JSONO: object key slot expected");
		}
		if (!LWWMemberWrites(V, vc.pos, merge_mode)) {
			SkipValueFast(V, vc);
			continue;
		}
		any_member = true;
		auto key = V.KeyAt(SlotPayload(key_slot));
		if (LWWRootKeySkipped(root_skip_keys, key)) {
			SkipValueFast(V, vc);
			continue;
		}
		on_member(key, vc);
	}
	if (vc.pos >= V.Slots() || SlotTag(V.SlotAt(vc.pos)) != tag::OBJ_END) {
		throw InvalidInputException("malformed JSONO: object value span mismatch");
	}
	vc.pos++;
	cursor = vc;
	return any_member;
}

// An object that leaves no child records its key on the node (see LWWTreeNode::object_key). The caller
// counts the fresh node's footprint once it is built.
void BuildIncomingLWWObject(LWWTreeNode &node, const JsonoView &V, JsonoCursor &cursor, nonstd::string_view K,
                            MergeMode merge_mode, LWWTreeScratch &scratch, size_t depth,
                            const vector<nonstd::string_view> *root_skip_keys = nullptr) {
	auto &allocator = LWWNodeAllocator(node);
	bool any_member = ForEachWritingLWWMember(
	    V, cursor, merge_mode, depth, root_skip_keys, [&](nonstd::string_view key, JsonoCursor &vc) {
		    LWWString key_copy(allocator);
		    AssignBytes(key_copy, key);
		    auto child = NewLWWTreeNode(allocator);
		    BuildIncomingLWWNode(*child, V, vc, K, merge_mode, scratch, depth + 1);
		    node.children.emplace_back(std::move(key_copy), std::move(child));
	    });
	if (!any_member) {
		RecordLWWObjectKey(node, K);
	}
}

void BuildIncomingLWWNode(LWWTreeNode &node, const JsonoView &V, JsonoCursor &cursor, nonstd::string_view K,
                          MergeMode merge_mode, LWWTreeScratch &scratch, size_t depth,
                          const vector<nonstd::string_view> *root_skip_keys) {
	auto slot_tag = SlotTag(V.SlotAt(cursor.pos));
	if (slot_tag == tag::OBJ_START) {
		BuildIncomingLWWObject(node, V, cursor, K, merge_mode, scratch, depth, root_skip_keys);
		return;
	}
	// Arrays are a single value (replaced wholesale), exactly like jsono_group_merge. Scalars,
	// including a JSON null, are values too.
	StoreLWWLeafFromIncoming(node, V, cursor, K, scratch, depth);
}

void MergeIncomingLWWNode(LWWTreeNode &node, const JsonoView &V, JsonoCursor &cursor, nonstd::string_view K,
                          MergeMode merge_mode, LWWTreeScratch &scratch, size_t depth,
                          const vector<nonstd::string_view> *root_skip_keys = nullptr) {
	auto slot_tag = SlotTag(V.SlotAt(cursor.pos));
	if (slot_tag == tag::OBJ_START) {
		if (node.has_value && CompareRawBytes(node.sort_key, K) >= 0) {
			// A non-object value from a row at or after this one replaced the whole object.
			SkipValueFast(V, cursor);
			return;
		}
		auto &allocator = LWWNodeAllocator(node);
		idx_t child_pos = 0;
		bool any_member = ForEachWritingLWWMember(
		    V, cursor, merge_mode, depth, root_skip_keys, [&](nonstd::string_view key, JsonoCursor &vc) {
			    while (child_pos < node.children.size() &&
			           CompareJsonoKeys(nonstd::string_view(node.children[child_pos].key.data(),
			                                                node.children[child_pos].key.size()),
			                            key) < 0) {
				    child_pos++;
			    }
			    auto child_idx = child_pos;
			    bool found = child_idx < node.children.size() &&
			                 CompareJsonoKeys(nonstd::string_view(node.children[child_idx].key.data(),
			                                                      node.children[child_idx].key.size()),
			                                  key) == 0;
			    if (found) {
				    MergeIncomingLWWNode(*node.children[child_idx].node, V, vc, K, merge_mode, scratch, depth + 1);
				    child_pos = child_idx + 1;
			    } else {
				    LWWString key_copy(allocator);
				    AssignBytes(key_copy, key);
				    auto child = NewLWWTreeNode(allocator);
				    BuildIncomingLWWNode(*child, V, vc, K, merge_mode, scratch, depth + 1);
				    // Whole fresh subtree counted once here (its interior grows are BuildIncoming-owned and left
				    // uninstrumented); plus the inserted key bytes and any children-vector reallocation growth.
				    idx_t cap_before = node.children.capacity();
				    node.children.insert(node.children.begin() + child_idx,
				                         LWWObjectChild(std::move(key_copy), std::move(child)));
				    auto &inserted = node.children[child_idx];
				    scratch.bytes_delta += int64_t(LWWTreeNodeBytes(*inserted.node) + inserted.key.capacity() +
				                                   (node.children.capacity() - cap_before) * sizeof(LWWObjectChild));
				    child_pos = child_idx + 1;
			    }
		    });
		if (!any_member) {
			scratch.bytes_delta += RecordLWWObjectKey(node, K);
		}
		return;
	}
	if (node.has_value) {
		int key_cmp = CompareRawBytes(node.sort_key, K);
		if (key_cmp > 0) {
			SkipValueFast(V, cursor);
			return;
		}
		if (key_cmp == 0) {
			// Same key: the shared patch keeps one of the two values by a fixed order. Children are newer
			// than this key already, so nothing below changes.
			SerializeIncomingLWWLeaf(V, cursor, scratch.candidate, scratch, depth);
			if (CompareBlobValueTie(node.value, scratch.candidate) < 0) {
				idx_t before = LWWNodeValueBytes(node);
				idx_t replaced_bytes = BlobBytes(node.value);
				AssignLWWBlob(node.value, scratch.candidate);
				ReleaseBlobSlack(node.value, replaced_bytes);
				D_ASSERT(replaced_bytes <= kBlobSlackBytes || !HoldsBlobSlack(node.value));
				scratch.bytes_delta += BytesDelta(before, LWWNodeValueBytes(node));
			}
			return;
		}
	}
	// The newest non-object value at this path: it replaces the value and erases every write under the
	// path that is not newer than it, and an object key that is not.
	idx_t before = LWWNodeValueBytes(node);
	idx_t replaced_bytes = BlobBytes(node.value);
	StoreLWWLeafFromIncoming(node, V, cursor, K, scratch, depth);
	ReleaseBlobSlack(node.value, replaced_bytes);
	D_ASSERT(replaced_bytes <= kBlobSlackBytes || !HoldsBlobSlack(node.value));
	scratch.bytes_delta += BytesDelta(before, LWWNodeValueBytes(node));
	scratch.bytes_delta -= int64_t(DropStaleLWWObjectKey(node));
	if (!node.children.empty()) {
		scratch.bytes_delta -= int64_t(PruneLWWChildren(node, K));
	}
}

LWWTreeNodePtr CloneLWWTreeNode(const LWWTreeNode &source) {
	auto result = NewLWWTreeNode(LWWNodeAllocator(source));
	result->has_value = source.has_value;
	result->sort_key = source.sort_key;
	result->value = source.value;
	if (source.object_key) {
		auto &allocator = LWWNodeAllocator(source);
		result->object_key = LWWStringPtr(NewLWWObject<LWWString>(allocator, *source.object_key));
	}
	result->children.reserve(source.children.size());
	for (auto &child : source.children) {
		result->children.emplace_back(child.key, CloneLWWTreeNode(*child.node));
	}
	return result;
}

// The keyed combine transfers a source group's state into the target either by deep copy (a shared
// source merged into several targets) or by move (the source is consumed). `destructive` is the
// aggregate's combine_type, constant for the whole Combine call, so every copy/move twin below is
// one body branching on it: the non-destructive combine path also holds a mutable source, so the
// copy branch simply reads it without resetting.
void TransferLWWNodeValue(LWWTreeNode &target, LWWTreeNode &source, bool destructive) {
	target.has_value = source.has_value;
	if (destructive) {
		target.sort_key = std::move(source.sort_key);
		target.value = std::move(source.value);
		ClearLWWNodeValue(source);
	} else {
		target.sort_key = source.sort_key;
		target.value = source.value;
	}
}

void EnsureLWWScalarLanes(GroupMergeLWWState &state, idx_t count, idx_t text_count);
void EnsureLWWListLanes(GroupMergeLWWState &state, idx_t count);

LWWScalarLane *FindLWWScalarLane(GroupMergeLWWState &state, idx_t lane_idx) {
	if (!state.scalar_lanes || lane_idx >= state.scalar_lane_count) {
		return nullptr;
	}
	auto &lane = state.scalar_lanes[lane_idx];
	return lane.has_value ? &lane : nullptr;
}

const LWWScalarLane *FindLWWScalarLane(const GroupMergeLWWState &state, idx_t lane_idx) {
	if (!state.scalar_lanes || lane_idx >= state.scalar_lane_count) {
		return nullptr;
	}
	auto &lane = state.scalar_lanes[lane_idx];
	return lane.has_value ? &lane : nullptr;
}

LWWScalarLane &FindOrCreateLWWScalarLane(GroupMergeLWWState &state, idx_t lane_idx) {
	if (!state.scalar_lanes || lane_idx >= state.scalar_lane_count) {
		throw InternalException("jsono_group_merge: scalar lane storage is not initialized");
	}
	return state.scalar_lanes[lane_idx];
}

bool LWWScalarLaneHasText(const vector<idx_t> &text_indices, idx_t lane_idx) {
	return text_indices[lane_idx] != DConstants::INVALID_INDEX;
}

LWWString *FindLWWScalarLaneText(GroupMergeLWWState &state, const vector<idx_t> &text_indices, idx_t lane_idx) {
	if (!LWWScalarLaneHasText(text_indices, lane_idx) || !state.scalar_texts) {
		return nullptr;
	}
	return &state.scalar_texts[text_indices[lane_idx]];
}

LWWString *EnsureLWWScalarLaneText(GroupMergeLWWState &state, const vector<idx_t> &text_indices, idx_t lane_idx) {
	if (!LWWScalarLaneHasText(text_indices, lane_idx)) {
		return nullptr;
	}
	if (!state.scalar_texts) {
		throw InternalException("jsono_group_merge: scalar text lane storage is not initialized");
	}
	return &state.scalar_texts[text_indices[lane_idx]];
}

LWWString *RequireLWWScalarLaneText(GroupMergeLWWState &state, const vector<idx_t> &text_indices, idx_t lane_idx) {
	if (!LWWScalarLaneHasText(text_indices, lane_idx)) {
		return nullptr;
	}
	auto *text = FindLWWScalarLaneText(state, text_indices, lane_idx);
	if (!text) {
		throw InternalException("jsono_group_merge: missing scalar text lane");
	}
	return text;
}

nonstd::string_view LWWScalarTextView(const LWWString *text) {
	if (!text) {
		return nonstd::string_view();
	}
	return nonstd::string_view(text->data(), text->size());
}

LWWScalarValue LWWScalarValueFromShredBits(const LogicalType &type, uint64_t value_bits, nonstd::string_view text) {
	auto kind = JsonoScalarPrimitiveFromType(type, "jsono_group_merge direct shredded update");
	LWWScalarValue result;
	switch (kind) {
	case JsonoScalarPrimitive::Varchar:
		if (text.size() > std::numeric_limits<uint32_t>::max()) {
			throw InvalidInputException("jsono: string value exceeds storage limits");
		}
		result.slot = MakeSlot(tag::VAL_STR_HEAP, 0);
		result.length = uint32_t(text.size());
		return result;
	case JsonoScalarPrimitive::Bigint: {
		auto value = int64_t(value_bits);
		result.slot = FitsInt60(value) ? MakeSlot(tag::VAL_INT60, 0) : MakeExtSlot(ext_subtype::INT64);
		result.num = value_bits;
		return result;
	}
	case JsonoScalarPrimitive::Ubigint:
		if (value_bits <= uint64_t(std::numeric_limits<int64_t>::max())) {
			auto signed_value = int64_t(value_bits);
			result.slot = FitsInt60(signed_value) ? MakeSlot(tag::VAL_INT60, 0) : MakeExtSlot(ext_subtype::INT64);
		} else {
			result.slot = MakeExtSlot(ext_subtype::UINT64);
		}
		result.num = value_bits;
		return result;
	case JsonoScalarPrimitive::Double:
		result.slot = MakeExtSlot(ext_subtype::DOUBLE);
		result.num = value_bits;
		return result;
	case JsonoScalarPrimitive::Boolean:
		result.slot = MakeSlot(value_bits != 0 ? tag::VAL_TRUE : tag::VAL_FALSE, 0);
		return result;
	}
	throw InternalException("jsono_group_merge: unhandled scalar shred primitive");
}

void SerializeLWWScalarLaneToBlob(const LogicalType &type, uint64_t value_bits, nonstd::string_view text,
                                  OwnedJsonoBlob &out) {
	SerializeLWWScalarValueToBlob(LWWScalarValueFromShredBits(type, value_bits, text), text, out);
}

// All keyed tie-breaks route through CompareBlobValueTie on standalone leaf blobs: serialize the
// scalar lane value once and compare bytes. Ties (equal sort keys) are rare, so the per-tie
// serialize is cheaper than carrying a representation-specific comparator per lane shape.
int CompareLWWScalarLaneValueTie(const LWWScalarLane &lane, nonstd::string_view lane_text, const LogicalType &type,
                                 uint64_t candidate_bits, nonstd::string_view candidate_text) {
	// Never destroyed on purpose — TLS destructors corrupt the mingw heap; see FoldIntoGroupState in
	// jsono_group_merge.cpp.
	static thread_local OwnedJsonoBlob &lane_blob = *(new OwnedJsonoBlob());
	static thread_local OwnedJsonoBlob &candidate_blob = *(new OwnedJsonoBlob());
	SerializeLWWScalarLaneToBlob(type, lane.value_bits, lane_text, lane_blob);
	SerializeLWWScalarLaneToBlob(type, candidate_bits, candidate_text, candidate_blob);
	return CompareBlobValueTie(lane_blob, candidate_blob);
}

// Same copy/move split as the tree above (see TransferLWWNodeValue): `destructive` is the combine's
// constant combine_type, so the lane copy/move twins become one body. The source lane and its text
// are mutable in both modes (the non-destructive combine holds a mutable source); only move resets
// them. Re-storing the sort key into the target is identical for copy and move; consecutive lanes with an
// equal key share one target entry.
void TransferLWWScalarLane(GroupMergeLWWState &target_state, LWWScalarLane &target, LWWString *target_text,
                           const GroupMergeLWWState &source_state, LWWScalarLane &source, LWWString *source_text,
                           bool destructive) {
	target.has_value = source.has_value;
	SetLWWLaneSortKey(target_state, target.sort_key_id,
	                  StoreLWWLaneSortKey(target_state, LWWLaneSortKey(source_state, source.sort_key_id)));
	target.value_bits = source.value_bits;
	if (target_text) {
		if (!source_text) {
			throw InternalException("jsono_group_merge: missing source scalar text lane");
		}
		if (destructive) {
			*target_text = std::move(*source_text);
			source_text->clear();
		} else {
			*target_text = *source_text;
		}
	}
	if (destructive) {
		source.has_value = false;
		source.sort_key_id = LWW_INVALID_SORT_KEY_ID;
		source.value_bits = 0;
	}
}

void MergeLWWScalarLaneState(GroupMergeLWWState &target_state, GroupMergeLWWState &source_state, idx_t lane_idx,
                             LWWScalarLane &source, const vector<ReconShred> &shreds, const vector<idx_t> &text_indices,
                             bool destructive) {
	if (!source.has_value) {
		return;
	}
	auto *source_text = RequireLWWScalarLaneText(source_state, text_indices, lane_idx);
	auto *target = FindLWWScalarLane(target_state, lane_idx);
	if (!target) {
		target = &FindOrCreateLWWScalarLane(target_state, lane_idx);
		TransferLWWScalarLane(target_state, *target, EnsureLWWScalarLaneText(target_state, text_indices, lane_idx),
		                      source_state, source, source_text, destructive);
		return;
	}
	auto *target_text = RequireLWWScalarLaneText(target_state, text_indices, lane_idx);
	int key_cmp = CompareRawBytes(LWWLaneSortKey(target_state, target->sort_key_id),
	                              LWWLaneSortKey(source_state, source.sort_key_id));
	if (key_cmp < 0 ||
	    (key_cmp == 0 && CompareLWWScalarLaneValueTie(*target, LWWScalarTextView(target_text), shreds[lane_idx].type,
	                                                  source.value_bits, LWWScalarTextView(source_text)) < 0)) {
		TransferLWWScalarLane(target_state, *target, target_text, source_state, source, source_text, destructive);
	}
}

void MergeLWWScalarLanes(GroupMergeLWWState &target, GroupMergeLWWState &source, const vector<ReconShred> &shreds,
                         const vector<idx_t> &text_indices, bool destructive) {
	if (!source.scalar_lanes) {
		return;
	}
	EnsureLWWScalarLanes(target, source.scalar_lane_count, source.scalar_text_lane_count);
	for (idx_t i = 0; i < source.scalar_lane_count; i++) {
		MergeLWWScalarLaneState(target, source, i, source.scalar_lanes[i], shreds, text_indices, destructive);
	}
	if (destructive) {
		DeleteLWWArray(*source.allocator, source.scalar_lanes, source.scalar_lane_count);
		DeleteLWWArray(*source.allocator, source.scalar_texts, source.scalar_text_lane_count);
		source.scalar_lanes = nullptr;
		source.scalar_lane_count = 0;
		source.scalar_texts = nullptr;
		source.scalar_text_lane_count = 0;
	}
}

void TransferLWWListLane(GroupMergeLWWState &target_state, LWWListLane &target, const GroupMergeLWWState &source_state,
                         LWWListLane &source, bool destructive) {
	target.has_value = source.has_value;
	SetLWWLaneSortKey(target_state, target.sort_key_id,
	                  StoreLWWLaneSortKey(target_state, LWWLaneSortKey(source_state, source.sort_key_id)));
	if (destructive) {
		target.value = std::move(source.value);
		source.has_value = false;
		source.sort_key_id = LWW_INVALID_SORT_KEY_ID;
		source.value = LWWListValue(*source_state.allocator);
	} else {
		target.value = source.value;
	}
}

void MergeLWWListLaneState(GroupMergeLWWState &target_state, LWWListLane &target,
                           const GroupMergeLWWState &source_state, LWWListLane &source, const LogicalType &type,
                           bool destructive) {
	if (!source.has_value) {
		return;
	}
	if (!target.has_value) {
		TransferLWWListLane(target_state, target, source_state, source, destructive);
		return;
	}
	int key_cmp = CompareRawBytes(LWWLaneSortKey(target_state, target.sort_key_id),
	                              LWWLaneSortKey(source_state, source.sort_key_id));
	if (key_cmp < 0 || (key_cmp == 0 && CompareLWWListValueTie(target.value, source.value, type) < 0)) {
		TransferLWWListLane(target_state, target, source_state, source, destructive);
	}
}

void MergeLWWListLanes(GroupMergeLWWState &target, GroupMergeLWWState &source, const vector<ReconShred> &shreds,
                       bool destructive) {
	if (!source.list_lanes) {
		return;
	}
	EnsureLWWListLanes(target, source.list_lane_count);
	for (idx_t i = 0; i < source.list_lane_count; i++) {
		MergeLWWListLaneState(target, target.list_lanes[i], source, source.list_lanes[i], shreds[i].type, destructive);
	}
	if (destructive) {
		DeleteLWWArray(*source.allocator, source.list_lanes, source.list_lane_count);
		source.list_lanes = nullptr;
		source.list_lane_count = 0;
	}
}

// A destructive merge leaves the source without lanes, so no lane holds its keys any more: they go before the
// Combine accounts the source, which would otherwise keep reserving them until DuckDB destroys it.
void MergeLWWLanes(GroupMergeLWWState &target, GroupMergeLWWState &source, const GroupMergeLWWBindData &bind_data,
                   bool destructive) {
	MergeLWWScalarLanes(target, source, bind_data.scalar_shreds, bind_data.scalar_text_indices, destructive);
	MergeLWWListLanes(target, source, bind_data.list_shreds, destructive);
	if (destructive) {
		DeleteLWWObject(*source.allocator, source.lane_sort_keys);
		source.lane_sort_keys = nullptr;
	}
}

// Merge `source` into `target` at the same path. `target_floor` / `source_floor` are the newest
// non-object value keys on the path's strict ancestors within each state (nullptr: none). Each tree
// already holds only writes newer than its own floor, so a write survives the merge only when it is
// also newer than the other state's floor. Children merge before the values, while the two floors
// they read — the values' keys — are still in place.
void MergeLWWTreeInto(LWWTreeNode &target, LWWTreeNode &source, const LWWString *target_floor,
                      const LWWString *source_floor, bool destructive) {
	auto *target_child_floor = NewerLWWKey(target_floor, target.has_value ? &target.sort_key : nullptr);
	auto *source_child_floor = NewerLWWKey(source_floor, source.has_value ? &source.sort_key : nullptr);
	bool prune_target = LWWKeyIsNewer(source_child_floor, target_child_floor);
	bool prune_source = LWWKeyIsNewer(target_child_floor, source_child_floor);
	for (auto &source_child : source.children) {
		if (destructive && !source_child.node) {
			continue;
		}
		auto key = nonstd::string_view(source_child.key.data(), source_child.key.size());
		auto child_idx = FindLWWChildIndex(target.children, key);
		bool found = child_idx < target.children.size() &&
		             CompareJsonoKeys(nonstd::string_view(target.children[child_idx].key.data(),
		                                                  target.children[child_idx].key.size()),
		                              key) == 0;
		if (found) {
			MergeLWWTreeInto(*target.children[child_idx].node, *source_child.node, target_child_floor,
			                 source_child_floor, destructive);
			continue;
		}
		if (destructive) {
			target.children.insert(target.children.begin() + child_idx, std::move(source_child));
		} else {
			target.children.insert(target.children.begin() + child_idx,
			                       LWWObjectChild(source_child.key, CloneLWWTreeNode(*source_child.node)));
		}
		if (prune_source) {
			PruneLWWTreeNode(*target.children[child_idx].node, *target_child_floor);
			if (LWWNodeIsEmpty(*target.children[child_idx].node)) {
				target.children.erase(target.children.begin() + child_idx);
			}
		}
	}
	if (destructive) {
		source.children.clear();
	}
	if (prune_target) {
		// Also drops a merged child the source's floor left empty — only this side's floor can do that.
		PruneLWWChildren(target, *source_child_floor);
	}
	if (source.has_value && (!target.has_value || CompareRawBytes(target.sort_key, source.sort_key) < 0 ||
	                         (CompareRawBytes(target.sort_key, source.sort_key) == 0 &&
	                          CompareBlobValueTie(target.value, source.value) < 0))) {
		TransferLWWNodeValue(target, source, destructive);
	}
	if (LWWKeyIsNewer(source.object_key.get(), target.object_key.get())) {
		if (destructive) {
			target.object_key = std::move(source.object_key);
		} else {
			RecordLWWObjectKey(target, nonstd::string_view(source.object_key->data(), source.object_key->size()));
		}
	}
	auto *floor = NewerLWWKey(target_floor, source_floor);
	if (target.has_value && floor && CompareRawBytes(target.sort_key, *floor) <= 0) {
		ClearLWWNodeValue(target);
	}
	if (target.object_key && floor && CompareRawBytes(*target.object_key, *floor) <= 0) {
		target.object_key.reset();
	}
	DropStaleLWWObjectKey(target);
}

void EmitLWWTreeNode(const LWWTreeNode &node, JsonoBuilder &builder, MergeMode merge_mode, size_t depth);

void EmitLWWNodeValue(const LWWTreeNode &node, JsonoBuilder &builder, size_t depth) {
	JsonoView value_view = ViewOfBlob(node.value);
	if (!value_view.ParseHeader()) {
		throw InternalException("jsono_group_merge: malformed leaf blob");
	}
	JsonoCursor cursor;
	EmitValueVerbatim(value_view, cursor, builder, depth);
}

// Emit the object node with its children — all of them, or with `filtered` those `emitted(child)` keeps —
// each value through `emit_child(child)`. The builder takes the member count before the keys, so the count
// pass decides each child once into a mask the key and value passes read, as EmitObjectFiltered does for a
// row; a stack mask covers the common object, a wider one takes one heap mask.
template <class EMITTED, class EMIT_CHILD>
JSONO_ALWAYS_INLINE void EmitLWWObjectChildren(const LWWTreeNode &node, JsonoBuilder &builder, bool filtered,
                                               EMITTED &&emitted, EMIT_CHILD &&emit_child) {
	static constexpr idx_t MASK_STACK = 128;
	char stack_keep[MASK_STACK];
	unique_ptr<char[]> wide_keep;
	char *keep = nullptr;
	idx_t child_count = node.children.size();
	if (filtered) {
		keep = stack_keep;
		if (node.children.size() > MASK_STACK) {
			wide_keep.reset(new char[node.children.size()]);
			keep = wide_keep.get();
		}
		child_count = 0;
		for (idx_t i = 0; i < node.children.size(); i++) {
			bool kept = emitted(node.children[i]);
			keep[i] = kept ? 1 : 0;
			child_count += kept ? 1 : 0;
		}
	}
	builder.EmitObjectStart(child_count);
	for (idx_t i = 0; i < node.children.size(); i++) {
		if (!keep || keep[i]) {
			auto &key = node.children[i].key;
			builder.EmitKeySlot(nonstd::string_view(key.data(), key.size()));
		}
	}
	for (idx_t i = 0; i < node.children.size(); i++) {
		if (!keep || keep[i]) {
			builder.EmitObjectChildStart();
			emit_child(node.children[i]);
		}
	}
	builder.EmitObjectEnd();
}

void EmitLWWObjectNode(const LWWTreeNode &node, JsonoBuilder &builder, MergeMode merge_mode, size_t depth) {
	if (depth > JSONO_MAX_NESTING_DEPTH) {
		throw InvalidInputException("JSONO nesting depth exceeds maximum of %llu",
		                            (unsigned long long)JSONO_MAX_NESTING_DEPTH);
	}
	EmitLWWObjectChildren(
	    node, builder, LWWWritesErasures(merge_mode),
	    [](const LWWObjectChild &child) { return !LWWNodeIsErasure(*child.node); },
	    [&](const LWWObjectChild &child) { EmitLWWTreeNode(*child.node, builder, merge_mode, depth + 1); });
}

void EmitLWWTreeNode(const LWWTreeNode &node, JsonoBuilder &builder, MergeMode merge_mode, size_t depth) {
	if (LWWNodeIsObject(node)) {
		EmitLWWObjectNode(node, builder, merge_mode, depth);
	} else {
		EmitLWWNodeValue(node, builder, depth);
	}
}

// Fold the incoming row into the mutable per-group tree. Object rows update only the members that write
// (see LWWMemberWrites); arrays/scalars are standalone values with a copied sort key.
void FoldRowLWW(GroupMergeLWWState &state, const JsonoView &V, nonstd::string_view K, MergeMode merge_mode,
                const vector<nonstd::string_view> *root_skip_keys = nullptr) {
	// Never destroyed on purpose — TLS destructors corrupt the mingw heap; see FoldIntoGroupState in
	// jsono_group_merge.cpp.
	static thread_local LWWTreeScratch &scratch = *(new LWWTreeScratch());
	JsonoCursor cursor;
	if (!state.has_input) {
		state.root = NewLWWObject<LWWTreeNode>(*state.allocator, *state.allocator);
		BuildIncomingLWWNode(*state.root, V, cursor, K, merge_mode, scratch, 0, root_skip_keys);
		state.has_input = true;
		state.mem_pending += int64_t(LWWTreeNodeBytes(*state.root));
		return;
	}
	if (!state.root) {
		throw InternalException("jsono_group_merge: missing keyed aggregate root");
	}
	scratch.bytes_delta = 0;
	MergeIncomingLWWNode(*state.root, V, cursor, K, merge_mode, scratch, 0, root_skip_keys);
	state.mem_pending += scratch.bytes_delta;
}

vector<idx_t> LWWScalarTextLaneIndices(const vector<ReconShred> &shreds) {
	vector<idx_t> result;
	result.reserve(shreds.size());
	idx_t text_count = 0;
	for (auto &shred : shreds) {
		auto primitive = JsonoScalarPrimitiveFromType(shred.type, "jsono_group_merge direct lanes");
		if (primitive == JsonoScalarPrimitive::Varchar) {
			result.push_back(text_count++);
		} else {
			result.push_back(DConstants::INVALID_INDEX);
		}
	}
	return result;
}

idx_t LWWScalarTextLaneCount(const vector<idx_t> &text_indices) {
	idx_t count = 0;
	for (auto text_idx : text_indices) {
		if (text_idx != DConstants::INVALID_INDEX) {
			count++;
		}
	}
	return count;
}

void EnsureLWWScalarLanes(GroupMergeLWWState &state, idx_t count, idx_t text_count) {
	if (count == 0) {
		return;
	}
	if (state.scalar_lanes) {
		if (state.scalar_lane_count != count || state.scalar_text_lane_count != text_count) {
			throw InternalException("jsono_group_merge: scalar lane count changed inside one aggregate state");
		}
		return;
	}
	if (state.scalar_lane_count != 0 || state.scalar_text_lane_count != 0) {
		throw InternalException("jsono_group_merge: scalar lane count set without lane storage");
	}
	state.scalar_lanes = NewLWWArray<LWWScalarLane>(*state.allocator, count);
	state.scalar_lane_count = count;
	state.mem_pending += int64_t(count * sizeof(LWWScalarLane));
	if (text_count > 0) {
		state.scalar_texts = NewLWWArray<LWWString>(*state.allocator, text_count, *state.allocator);
		state.scalar_text_lane_count = text_count;
		// The fresh strings' capacity is accounted here, so per-write deltas only add growth beyond it.
		state.mem_pending += int64_t(LWWScalarTextBytes(state));
	}
}

void EnsureLWWListLanes(GroupMergeLWWState &state, idx_t count) {
	if (count == 0) {
		return;
	}
	if (state.list_lanes) {
		if (state.list_lane_count != count) {
			throw InternalException("jsono_group_merge: list lane count changed inside one aggregate state");
		}
		return;
	}
	if (state.list_lane_count != 0) {
		throw InternalException("jsono_group_merge: list lane count set without lane storage");
	}
	state.list_lanes = NewLWWArray<LWWListLane>(*state.allocator, count, *state.allocator);
	state.list_lane_count = count;
	state.mem_pending += int64_t(count * sizeof(LWWListLane));
}

void StorePrimitiveLaneValueBits(const LogicalType &type, const UnifiedVectorFormat &fmt, idx_t idx, uint64_t &out,
                                 nonstd::string_view &text_out) {
	auto kind = JsonoScalarPrimitiveFromType(type, "jsono_group_merge direct shredded update");
	out = JsonoPrimitiveVectorValueBits(kind, fmt, idx, text_out);
}

void StorePrimitiveLaneValue(const LogicalType &type, const UnifiedVectorFormat &fmt, idx_t idx, LWWScalarValue &out,
                             LWWString &text_out) {
	uint64_t bits;
	nonstd::string_view text;
	StorePrimitiveLaneValueBits(type, fmt, idx, bits, text);
	// The element is fresh and its text empty: only a VARCHAR value has bytes to copy.
	if (!text.empty()) {
		text_out.assign(text.data(), text.size());
	}
	out = LWWScalarValueFromShredBits(type, bits, text);
}

uint32_t ResolveLWWRowSortKey(GroupMergeLWWState &state, nonstd::string_view K, uint32_t &sort_key_id) {
	if (sort_key_id == LWW_INVALID_SORT_KEY_ID) {
		sort_key_id = StoreLWWLaneSortKey(state, K);
	}
	return sort_key_id;
}

void StoreLWWScalarLane(GroupMergeLWWState &state, LWWScalarLane &lane, LWWString *lane_text, uint64_t value_bits,
                        nonstd::string_view text, uint32_t sort_key_id) {
	lane.has_value = true;
	SetLWWLaneSortKey(state, lane.sort_key_id, sort_key_id);
	lane.value_bits = value_bits;
	if (lane_text) {
		lane_text->assign(text.data(), text.size());
	}
}

void MergeLWWScalarLane(GroupMergeLWWState &state, idx_t lane_idx, const vector<idx_t> &text_indices,
                        const LogicalType &type, uint64_t candidate_bits, nonstd::string_view candidate_text,
                        nonstd::string_view K, uint32_t &sort_key_id) {
	auto *lane = FindLWWScalarLane(state, lane_idx);
	if (!lane) {
		lane = &FindOrCreateLWWScalarLane(state, lane_idx);
		auto *lane_text = EnsureLWWScalarLaneText(state, text_indices, lane_idx);
		idx_t before = lane_text ? lane_text->capacity() : 0;
		StoreLWWScalarLane(state, *lane, lane_text, candidate_bits, candidate_text,
		                   ResolveLWWRowSortKey(state, K, sort_key_id));
		state.mem_pending += BytesDelta(before, lane_text ? lane_text->capacity() : 0);
		return;
	}
	auto *lane_text = RequireLWWScalarLaneText(state, text_indices, lane_idx);
	int key_cmp = CompareRawBytes(LWWLaneSortKey(state, lane->sort_key_id), K);
	if (key_cmp > 0) {
		return;
	}
	if (key_cmp < 0 ||
	    CompareLWWScalarLaneValueTie(*lane, LWWScalarTextView(lane_text), type, candidate_bits, candidate_text) < 0) {
		idx_t before = lane_text ? lane_text->capacity() : 0;
		StoreLWWScalarLane(state, *lane, lane_text, candidate_bits, candidate_text,
		                   ResolveLWWRowSortKey(state, K, sort_key_id));
		state.mem_pending += BytesDelta(before, lane_text ? lane_text->capacity() : 0);
	}
}

bool LocateTopLevelLWWValue(const JsonoView &view, nonstd::string_view key, JsonoCursor &out) {
	if (view.Slots() == 0 || SlotTag(view.SlotAt(0)) != tag::OBJ_START) {
		return false;
	}
	auto layout = ReadObjectLayout(view, 0);
	JsonoCursor cursor;
	cursor.pos = layout.value_start;
	for (idx_t i = 0; i < layout.key_count; i++) {
		auto key_slot = view.SlotAt(layout.key_start + i);
		if (SlotTag(key_slot) != tag::KEY) {
			throw InvalidInputException("malformed JSONO: object key slot expected");
		}
		auto current = view.KeyAt(SlotPayload(key_slot));
		if (current == key) {
			out = cursor;
			return true;
		}
		SkipValueFast(view, cursor);
	}
	return false;
}

bool StoreCompleteListShredLaneValue(const ReconShred &shred, const JsonoView &base_view,
                                     const UnifiedVectorFormat &list_fmt, const UnifiedVectorFormat &element_fmt,
                                     idx_t row, LWWTreeScratch &scratch, LWWListValue &out) {
	if (!RowIsValid(list_fmt, row)) {
		return false;
	}
	JsonoCursor skeleton_cursor;
	auto key = nonstd::string_view(shred.steps[0].key.data(), shred.steps[0].key.size());
	if (!LocateTopLevelLWWValue(base_view, key, skeleton_cursor)) {
		throw InternalException("jsono_group_merge direct list update: missing array skeleton");
	}
	auto &element_type = ListType::GetChildType(shred.type);
	auto list_entry = UnifiedVectorFormat::GetData<list_entry_t>(list_fmt)[RowIndex(list_fmt, row)];
	for (idx_t i = 0; i < list_entry.length; i++) {
		if (!RowIsValid(element_fmt, list_entry.offset + i)) {
			return false;
		}
	}
	out.elements.clear();
	out.elements.resize(list_entry.length, LWWListElement(out.elements.get_allocator().GetAllocator()));
	for (idx_t i = 0; i < list_entry.length; i++) {
		StorePrimitiveLaneValue(element_type, element_fmt, RowIndex(element_fmt, list_entry.offset + i),
		                        out.elements[i].value, out.elements[i].text);
	}
	SerializeIncomingLWWLeaf(base_view, skeleton_cursor, out.skeleton, scratch, 1);
	return true;
}

void StoreLWWListLane(GroupMergeLWWState &state, LWWListLane &lane, const LWWListValue &value, uint32_t sort_key_id) {
	idx_t replaced_bytes = BlobBytes(lane.value.skeleton);
	lane.has_value = true;
	SetLWWLaneSortKey(state, lane.sort_key_id, sort_key_id);
	lane.value = value;
	ReleaseBlobSlack(lane.value.skeleton, replaced_bytes);
	D_ASSERT(replaced_bytes <= kBlobSlackBytes || !HoldsBlobSlack(lane.value.skeleton));
}

void MergeLWWListLane(GroupMergeLWWState &state, LWWListLane &lane, const LWWListValue &candidate,
                      const LogicalType &type, nonstd::string_view K, uint32_t &sort_key_id) {
	if (!lane.has_value) {
		idx_t before = LWWListValueBytes(lane.value);
		StoreLWWListLane(state, lane, candidate, ResolveLWWRowSortKey(state, K, sort_key_id));
		state.mem_pending += BytesDelta(before, LWWListValueBytes(lane.value));
		return;
	}
	int key_cmp = CompareRawBytes(LWWLaneSortKey(state, lane.sort_key_id), K);
	if (key_cmp > 0) {
		return;
	}
	if (key_cmp < 0 || CompareLWWListValueTie(lane.value, candidate, type) < 0) {
		idx_t before = LWWListValueBytes(lane.value);
		StoreLWWListLane(state, lane, candidate, ResolveLWWRowSortKey(state, K, sort_key_id));
		state.mem_pending += BytesDelta(before, LWWListValueBytes(lane.value));
	}
}

void PrepareDirectLWWShreddedInput(const vector<std::pair<string, LogicalType>> &bind_shreds,
                                   vector<ReconShred> &scalar_shreds, vector<ReconShred> &list_shreds,
                                   vector<idx_t> &overlay_shreds) {
	for (idx_t i = 0; i < bind_shreds.size(); i++) {
		auto &name = bind_shreds[i].first;
		vector<PathStep> steps = ShredNamePath(name, "jsono_group_merge direct shredded update");
		auto &type = bind_shreds[i].second;
		if (IsShredListType(type)) {
			if (IsShredScalarArrayType(type) && steps.size() == 1) {
				ReconShred shred;
				shred.child = i;
				shred.type = type;
				shred.steps = std::move(steps);
				shred.manifest_path = JsonoLaneManifestPath(name);
				list_shreds.push_back(std::move(shred));
				continue;
			}
			overlay_shreds.push_back(i);
			continue;
		}
		ReconShred shred;
		shred.child = i;
		shred.type = type;
		shred.steps = std::move(steps);
		shred.manifest_path = JsonoLaneManifestPath(name);
		scalar_shreds.push_back(std::move(shred));
	}
	// The four walkers below merge a row's manifest entries against these vectors with a single
	// rising index, so both sequences must be in the SAME order — the manifest's, which is by logical
	// path. That is NOT the shred order these were collected in (the type lists lanes by encoded
	// name — a different permutation of the same lanes, see JsonoRanksInByteOrder), and a set-op
	// merged type is not even canonically ordered, so sort explicitly rather than inherit the field
	// order.
	auto by_manifest_path = [](const ReconShred &a, const ReconShred &b) {
		return CompareJsonoKeys(nonstd::string_view(a.manifest_path.data(), a.manifest_path.size()),
		                        nonstd::string_view(b.manifest_path.data(), b.manifest_path.size())) < 0;
	};
	std::sort(scalar_shreds.begin(), scalar_shreds.end(), by_manifest_path);
	std::sort(list_shreds.begin(), list_shreds.end(), by_manifest_path);
}

bool LWWPathIsPrefix(const vector<PathStep> &prefix, const vector<PathStep> &path) {
	for (idx_t i = 0; i < prefix.size(); i++) {
		if (prefix[i].kind != path[i].kind || prefix[i].key != path[i].key || prefix[i].index != path[i].index) {
			return false;
		}
	}
	return true;
}

void GroupMergeLWWBindData::BuildShredPlan() {
	scalar_shreds.clear();
	list_shreds.clear();
	overlay_shreds.clear();
	PrepareDirectLWWShreddedInput(shreds, scalar_shreds, list_shreds, overlay_shreds);
	scalar_text_indices = LWWScalarTextLaneIndices(scalar_shreds);
	write = JsonoBuildShredWriteSet(shreds);
	vector<const vector<PathStep> *> lane_paths;
	for (auto &shred : scalar_shreds) {
		lane_paths.push_back(&shred.steps);
	}
	for (auto &shred : list_shreds) {
		lane_paths.push_back(&shred.steps);
	}
	nested_lane_paths = false;
	for (auto *outer : lane_paths) {
		for (auto *inner : lane_paths) {
			if (outer->size() < inner->size() && LWWPathIsPrefix(*outer, *inner)) {
				nested_lane_paths = true;
			}
		}
	}
}

// The four manifest walkers below each run the same two-pointer advance (manifest and shreds are
// both sorted by path, so one rising `shred_idx` matches each entry to its shred). A shared functor
// helper was tried but regressed the keyed group_merge hot path ~6%: capturing the loop-carried
// accumulators (sort_key_id, candidate_bits) by reference forces them to the stack and defeats
// register allocation in the inner loop. The walk is deliberately inlined per function instead.
void FoldManifestedScalarShredsLWW(GroupMergeLWWState &state, const vector<ReconShred> &shreds,
                                   const vector<idx_t> &text_indices, idx_t text_count,
                                   vector<UnifiedVectorFormat> &shred_fmt,
                                   const std::vector<ShredManifestEntry> &manifest, idx_t row, nonstd::string_view K) {
	if (shreds.empty()) {
		return;
	}
	EnsureLWWScalarLanes(state, shreds.size(), text_count);
	uint32_t sort_key_id = LWW_INVALID_SORT_KEY_ID;
	idx_t shred_idx = 0;
	for (auto &entry : manifest) {
		while (shred_idx < shreds.size() &&
		       CompareJsonoKeys(
		           nonstd::string_view(shreds[shred_idx].manifest_path.data(), shreds[shred_idx].manifest_path.size()),
		           entry.path) < 0) {
			shred_idx++;
		}
		if (shred_idx >= shreds.size()) {
			break;
		}
		auto &shred = shreds[shred_idx];
		if (entry.path != nonstd::string_view(shred.manifest_path.data(), shred.manifest_path.size())) {
			continue;
		}
		if (!RowIsValid(shred_fmt[shred_idx], row)) {
			continue;
		}
		uint64_t candidate_bits;
		nonstd::string_view candidate_text;
		StorePrimitiveLaneValueBits(shred.type, shred_fmt[shred_idx], RowIndex(shred_fmt[shred_idx], row),
		                            candidate_bits, candidate_text);
		MergeLWWScalarLane(state, shred_idx, text_indices, shred.type, candidate_bits, candidate_text, K, sort_key_id);
	}
}

bool CanSkipManifestedScalarShredsLWW(const GroupMergeLWWState &state, const vector<ReconShred> &shreds,
                                      vector<UnifiedVectorFormat> &shred_fmt,
                                      const std::vector<ShredManifestEntry> &manifest, idx_t row,
                                      nonstd::string_view K) {
	if (!state.scalar_lanes) {
		return false;
	}
	if (state.scalar_lane_count != shreds.size()) {
		throw InternalException("jsono_group_merge: scalar lane count changed inside one aggregate state");
	}
	bool saw_scalar = false;
	idx_t shred_idx = 0;
	for (auto &entry : manifest) {
		while (shred_idx < shreds.size() &&
		       CompareJsonoKeys(
		           nonstd::string_view(shreds[shred_idx].manifest_path.data(), shreds[shred_idx].manifest_path.size()),
		           entry.path) < 0) {
			shred_idx++;
		}
		if (shred_idx >= shreds.size()) {
			break;
		}
		auto &shred = shreds[shred_idx];
		if (entry.path != nonstd::string_view(shred.manifest_path.data(), shred.manifest_path.size())) {
			continue;
		}
		saw_scalar = true;
		if (!RowIsValid(shred_fmt[shred_idx], row)) {
			return false;
		}
		auto *lane = FindLWWScalarLane(state, shred_idx);
		if (!lane || CompareRawBytes(LWWLaneSortKey(state, lane->sort_key_id), K) <= 0) {
			return false;
		}
	}
	return saw_scalar;
}

bool DirectListShredManifestRowComplete(const vector<ReconShred> &shreds, vector<UnifiedVectorFormat> &list_fmt,
                                        vector<UnifiedVectorFormat> &element_fmt,
                                        const std::vector<ShredManifestEntry> &manifest, idx_t row) {
	idx_t shred_idx = 0;
	for (auto &entry : manifest) {
		while (shred_idx < shreds.size() &&
		       CompareJsonoKeys(
		           nonstd::string_view(shreds[shred_idx].manifest_path.data(), shreds[shred_idx].manifest_path.size()),
		           entry.path) < 0) {
			shred_idx++;
		}
		if (shred_idx >= shreds.size()) {
			break;
		}
		auto &shred = shreds[shred_idx];
		if (entry.path != nonstd::string_view(shred.manifest_path.data(), shred.manifest_path.size())) {
			continue;
		}
		if (!RowIsValid(list_fmt[shred_idx], row)) {
			return false;
		}
		auto list_entry =
		    UnifiedVectorFormat::GetData<list_entry_t>(list_fmt[shred_idx])[RowIndex(list_fmt[shred_idx], row)];
		for (idx_t i = 0; i < list_entry.length; i++) {
			if (!RowIsValid(element_fmt[shred_idx], list_entry.offset + i)) {
				return false;
			}
		}
	}
	return true;
}

bool CanUseDirectListShreds(Vector &input, idx_t count, const vector<ReconShred> &shreds,
                            vector<UnifiedVectorFormat> &list_fmt, vector<UnifiedVectorFormat> &element_fmt) {
	if (shreds.empty()) {
		return true;
	}
	JsonoRowReader reader;
	reader.Init(input, count);
	JsonoView view;
	for (idx_t row = 0; row < count; row++) {
		JsonoBlobRow blob;
		if (reader.Read(row, blob, view) != JsonoRowState::Value) {
			continue;
		}
		if (!DirectListShredManifestRowComplete(shreds, list_fmt, element_fmt, reader.RowManifest(view), row)) {
			return false;
		}
	}
	return true;
}

void FoldManifestedListShredsLWW(GroupMergeLWWState &state, const vector<ReconShred> &shreds,
                                 vector<UnifiedVectorFormat> &list_fmt, vector<UnifiedVectorFormat> &element_fmt,
                                 const std::vector<ShredManifestEntry> &manifest, const JsonoView &base_view, idx_t row,
                                 nonstd::string_view K, vector<nonstd::string_view> &skip_root_keys) {
	if (shreds.empty()) {
		return;
	}
	// Never destroyed on purpose — TLS destructors corrupt the mingw heap; see FoldIntoGroupState in
	// jsono_group_merge.cpp.
	static thread_local LWWTreeScratch &scratch = *(new LWWTreeScratch());
	EnsureLWWListLanes(state, shreds.size());
	uint32_t sort_key_id = LWW_INVALID_SORT_KEY_ID;
	LWWListValue candidate(*state.allocator);
	idx_t shred_idx = 0;
	for (auto &entry : manifest) {
		while (shred_idx < shreds.size() &&
		       CompareJsonoKeys(
		           nonstd::string_view(shreds[shred_idx].manifest_path.data(), shreds[shred_idx].manifest_path.size()),
		           entry.path) < 0) {
			shred_idx++;
		}
		if (shred_idx >= shreds.size()) {
			break;
		}
		auto &shred = shreds[shred_idx];
		if (entry.path != nonstd::string_view(shred.manifest_path.data(), shred.manifest_path.size())) {
			continue;
		}
		if (!StoreCompleteListShredLaneValue(shred, base_view, list_fmt[shred_idx], element_fmt[shred_idx], row,
		                                     scratch, candidate)) {
			throw InternalException("jsono_group_merge direct list update: manifested list shred is incomplete");
		}
		MergeLWWListLane(state, state.list_lanes[shred_idx], candidate, shred.type, K, sort_key_id);
		skip_root_keys.push_back(nonstd::string_view(shred.steps[0].key.data(), shred.steps[0].key.size()));
	}
}

// The grouped (per-row state) and ungrouped (single state) direct-shredded updates differ only in
// where the row's accumulator comes from, so `state_for(row)` is the only varying piece: the
// SimpleUpdate wrapper returns the one state for every row, the grouped Update indexes state_data.
template <class StateFor>
bool JsonoGroupMergeLWWUpdateDirectShreddedImpl(Vector inputs[], const GroupMergeLWWBindData &bind_data, idx_t count,
                                                UnifiedVectorFormat &sk_fmt, const string_t *sk_data,
                                                StateFor state_for) {
	if (!IsShreddedJsonoType(inputs[0].GetType()) || bind_data.shreds.empty()) {
		return false;
	}
	// The direct fold reads lane values as the column holds them; a chunk with a lane DuckDB converted after the write
	// takes the reconstruct fold, which restores the value each row wrote.
	if (JsonoHasRetypedRow(inputs[0], count)) {
		return false;
	}
	auto &scalar_shreds = bind_data.scalar_shreds;
	auto &list_shreds = bind_data.list_shreds;
	auto &overlay_shreds = bind_data.overlay_shreds;
	auto &scalar_text_indices = bind_data.scalar_text_indices;
	auto scalar_text_count = LWWScalarTextLaneCount(scalar_text_indices);
	if (!list_shreds.empty() && !overlay_shreds.empty()) {
		return false;
	}
	Vector overlay(JsonoType(), count);
	Vector *base = &inputs[0];
	if (!overlay_shreds.empty()) {
		JsonoOverlayShredsToPlain(inputs[0], count, overlay_shreds, overlay);
		base = &overlay;
	}
	JsonoRowReader base_reader;
	base_reader.Init(*base, count);
	JsonoRowReader manifest_reader;
	if (base != &inputs[0]) {
		manifest_reader.Init(inputs[0], count);
	}
	vector<UnifiedVectorFormat> shred_fmt(scalar_shreds.size());
	for (idx_t k = 0; k < scalar_shreds.size(); k++) {
		JsonoShredVector(inputs[0], scalar_shreds[k].child).ToUnifiedFormat(count, shred_fmt[k]);
	}
	vector<UnifiedVectorFormat> list_fmt(list_shreds.size());
	vector<UnifiedVectorFormat> element_fmt(list_shreds.size());
	for (idx_t k = 0; k < list_shreds.size(); k++) {
		auto &list_vec = JsonoShredVector(inputs[0], list_shreds[k].child);
		list_vec.ToUnifiedFormat(count, list_fmt[k]);
		ListVector::GetEntry(list_vec).ToUnifiedFormat(ListVector::GetListSize(list_vec), element_fmt[k]);
	}
	if (!CanUseDirectListShreds(inputs[0], count, list_shreds, list_fmt, element_fmt)) {
		return false;
	}

	JsonoView base_view;
	JsonoView manifest_view;
	vector<nonstd::string_view> skip_root_keys;
	for (idx_t row = 0; row < count; row++) {
		JsonoBlobRow base_blob;
		if (base_reader.Read(row, base_blob, base_view) != JsonoRowState::Value) {
			continue;
		}
		const std::vector<ShredManifestEntry> *manifest = nullptr;
		if (base == &inputs[0]) {
			manifest = &base_reader.RowManifest(base_view);
		} else {
			JsonoBlobRow manifest_blob;
			if (manifest_reader.Read(row, manifest_blob, manifest_view) != JsonoRowState::Value) {
				continue;
			}
			manifest = &manifest_reader.RowManifest(manifest_view);
		}
		auto &k = sk_data[sk_fmt.sel->get_index(row)];
		auto K = nonstd::string_view(k.GetData(), k.GetSize());
		auto &state = state_for(row);
		skip_root_keys.clear();
		FoldManifestedListShredsLWW(state, list_shreds, list_fmt, element_fmt, *manifest, base_view, row, K,
		                            skip_root_keys);
		FoldRowLWW(state, base_view, K, bind_data.merge_mode, &skip_root_keys);
		if (!CanSkipManifestedScalarShredsLWW(state, scalar_shreds, shred_fmt, *manifest, row, K)) {
			FoldManifestedScalarShredsLWW(state, scalar_shreds, scalar_text_indices, scalar_text_count, shred_fmt,
			                              *manifest, row, K);
		}
	}
	return true;
}

bool JsonoGroupMergeLWWSimpleUpdateDirectShredded(Vector inputs[], const GroupMergeLWWBindData &bind_data,
                                                  data_ptr_t state_ptr, idx_t count, UnifiedVectorFormat &sk_fmt,
                                                  const string_t *sk_data) {
	auto &state = *reinterpret_cast<GroupMergeLWWState *>(state_ptr);
	return JsonoGroupMergeLWWUpdateDirectShreddedImpl(inputs, bind_data, count, sk_fmt, sk_data,
	                                                  [&](idx_t) -> GroupMergeLWWState & { return state; });
}

bool JsonoGroupMergeLWWUpdateDirectShredded(Vector inputs[], const GroupMergeLWWBindData &bind_data, idx_t count,
                                            UnifiedVectorFormat &sk_fmt, const string_t *sk_data,
                                            UnifiedVectorFormat &state_fmt, GroupMergeLWWState *const *state_data) {
	return JsonoGroupMergeLWWUpdateDirectShreddedImpl(
	    inputs, bind_data, count, sk_fmt, sk_data,
	    [&](idx_t row) -> GroupMergeLWWState & { return *state_data[RowIndex(state_fmt, row)]; });
}

void EmitLWWTreeNodeStrippingPaths(const LWWTreeNode &node, const vector<const vector<PathStep> *> &strip_paths,
                                   JsonoBuilder &builder, MergeMode merge_mode, size_t depth) {
	if (!LWWNodeIsObject(node)) {
		EmitLWWNodeValue(node, builder, depth);
		return;
	}
	if (strip_paths.empty()) {
		EmitLWWObjectNode(node, builder, merge_mode, depth);
		return;
	}
	vector<const vector<PathStep> *> deeper;
	EmitLWWObjectChildren(
	    node, builder, true,
	    [&](const LWWObjectChild &child) {
		    auto key = nonstd::string_view(child.key.data(), child.key.size());
		    return !LWWChildErased(child, merge_mode) && !AnyPathTerminatesOnKey(strip_paths, depth, key);
	    },
	    [&](const LWWObjectChild &child) {
		    CollectContinuingPaths(strip_paths, depth, nonstd::string_view(child.key.data(), child.key.size()), deeper);
		    EmitLWWTreeNodeStrippingPaths(*child.node, deeper, builder, merge_mode, depth + 1);
	    });
}

struct LWWRootEmitEntry {
	bool is_list_override;
	idx_t index;
	nonstd::string_view key;
};

void EmitLWWListSkeleton(const LWWListLane &lane, JsonoBuilder &builder, size_t depth) {
	JsonoView value_view = ViewOfBlob(lane.value.skeleton);
	if (!value_view.ParseHeader()) {
		throw InternalException("jsono_group_merge: malformed list skeleton blob");
	}
	JsonoCursor cursor;
	EmitValueVerbatim(value_view, cursor, builder, depth);
}

void EmitLWWTreeNodeWithListOverrides(const LWWTreeNode &node, JsonoBuilder &builder,
                                      const vector<const vector<PathStep> *> &scalar_strip_paths,
                                      const vector<idx_t> &skip_children, const vector<idx_t> &list_override_indices,
                                      const vector<ReconShred> &list_shreds, const LWWListLane *list_lanes,
                                      MergeMode merge_mode, size_t depth) {
	if (list_override_indices.empty()) {
		EmitLWWTreeNodeStrippingPaths(node, scalar_strip_paths, builder, merge_mode, depth);
		return;
	}
	if (!LWWNodeIsObject(node) || depth != 0 || !list_lanes) {
		throw InternalException("jsono_group_merge: list skeleton override requires a root object");
	}
	vector<LWWRootEmitEntry> entries;
	entries.reserve(node.children.size() - skip_children.size() + list_override_indices.size());
	idx_t skip_pos = 0;
	for (idx_t i = 0; i < node.children.size(); i++) {
		if (skip_pos < skip_children.size() && skip_children[skip_pos] == i) {
			skip_pos++;
			continue;
		}
		auto key = nonstd::string_view(node.children[i].key.data(), node.children[i].key.size());
		if (!LWWChildErased(node.children[i], merge_mode) && !AnyPathTerminatesOnKey(scalar_strip_paths, depth, key)) {
			entries.push_back(LWWRootEmitEntry {false, i, key});
		}
	}
	for (auto list_idx : list_override_indices) {
		auto &key = list_shreds[list_idx].steps[0].key;
		entries.push_back(LWWRootEmitEntry {true, list_idx, nonstd::string_view(key.data(), key.size())});
	}
	std::sort(entries.begin(), entries.end(),
	          [](const LWWRootEmitEntry &a, const LWWRootEmitEntry &b) { return CompareJsonoKeys(a.key, b.key) < 0; });
	for (idx_t i = 1; i < entries.size(); i++) {
		if (CompareJsonoKeys(entries[i - 1].key, entries[i].key) == 0) {
			throw InternalException("jsono_group_merge: duplicate root key while emitting list skeleton override");
		}
	}
	builder.EmitObjectStart(entries.size());
	for (auto &entry : entries) {
		builder.EmitKeySlot(entry.key);
	}
	for (auto &entry : entries) {
		builder.EmitObjectChildStart();
		if (entry.is_list_override) {
			EmitLWWListSkeleton(list_lanes[entry.index], builder, depth + 1);
		} else {
			vector<const vector<PathStep> *> deeper;
			CollectContinuingPaths(scalar_strip_paths, depth, entry.key, deeper);
			EmitLWWTreeNodeStrippingPaths(*node.children[entry.index].node, deeper, builder, merge_mode, depth + 1);
		}
	}
	builder.EmitObjectEnd();
}

int CompareLWWScalarLaneToTreeLeaf(const GroupMergeLWWState &state, const LWWScalarLane &lane,
                                   const LWWString *lane_text, const ReconShred &shred, const LWWTreeNode &node) {
	if (LWWNodeIsObject(node)) {
		throw InternalException("jsono_group_merge: lane compared against an object (see LWWLanesNeedTreeFold)");
	}
	int key_cmp = CompareRawBytes(LWWLaneSortKey(state, lane.sort_key_id), node.sort_key);
	if (key_cmp != 0) {
		return key_cmp;
	}
	// Never destroyed on purpose — TLS destructors corrupt the mingw heap; see FoldIntoGroupState in
	// jsono_group_merge.cpp.
	static thread_local OwnedJsonoBlob &lane_blob = *(new OwnedJsonoBlob());
	SerializeLWWScalarLaneToBlob(shred.type, lane.value_bits, LWWScalarTextView(lane_text), lane_blob);
	return CompareBlobValueTie(lane_blob, node.value);
}

int CompareLWWListLaneToTreeLeaf(const GroupMergeLWWState &state, const LWWListLane &lane, const ReconShred &shred,
                                 const LWWTreeNode &node) {
	if (LWWNodeIsObject(node)) {
		throw InternalException("jsono_group_merge: lane compared against an object (see LWWLanesNeedTreeFold)");
	}
	int key_cmp = CompareRawBytes(LWWLaneSortKey(state, lane.sort_key_id), node.sort_key);
	if (key_cmp != 0) {
		return key_cmp;
	}
	return CompareLWWListValueTie(lane.value, shred.type, node.value);
}

void WriteLWWScalarLaneValue(const LWWScalarValue &value, nonstd::string_view text, const LogicalType &type,
                             Vector &out, idx_t rid) {
	auto primitive = JsonoScalarPrimitiveFromType(type, "jsono_group_merge direct finalize");
	FlatVector::ValidityMutable(out).SetValid(rid);
	switch (primitive) {
	case JsonoScalarPrimitive::Varchar:
		FlatVector::GetDataMutable<string_t>(out)[rid] = StringVector::AddString(out, text.data(), text.size());
		return;
	case JsonoScalarPrimitive::Bigint: {
		int64_t v;
		std::memcpy(&v, &value.num, sizeof(v));
		FlatVector::GetDataMutable<int64_t>(out)[rid] = v;
		return;
	}
	case JsonoScalarPrimitive::Ubigint:
		FlatVector::GetDataMutable<uint64_t>(out)[rid] = value.num;
		return;
	case JsonoScalarPrimitive::Double: {
		double v;
		std::memcpy(&v, &value.num, sizeof(v));
		FlatVector::GetDataMutable<double>(out)[rid] = v;
		return;
	}
	case JsonoScalarPrimitive::Boolean:
		FlatVector::GetDataMutable<bool>(out)[rid] = SlotTag(value.slot) == tag::VAL_TRUE;
		return;
	}
}

void WriteLWWScalarLaneValue(const LWWScalarLane &lane, const LWWString *lane_text, const ReconShred &shred,
                             Vector &out, idx_t rid) {
	auto text = LWWScalarTextView(lane_text);
	WriteLWWScalarLaneValue(LWWScalarValueFromShredBits(shred.type, lane.value_bits, text), text, shred.type, out, rid);
}

void WriteLWWListLaneValue(const LWWListLane &lane, const ReconShred &shred, Vector &out, idx_t rid) {
	FlatVector::ValidityMutable(out).SetValid(rid);
	auto start = ListVector::GetListSize(out);
	EnsureListCapacity(out, start + lane.value.elements.size());
	auto &child = ListVector::GetEntry(out);
	child.SetVectorType(VectorType::FLAT_VECTOR);
	auto &element_type = ListType::GetChildType(shred.type);
	for (idx_t i = 0; i < lane.value.elements.size(); i++) {
		auto &element = lane.value.elements[i];
		WriteLWWScalarLaneValue(element.value, nonstd::string_view(element.text.data(), element.text.size()),
		                        element_type, child, start + i);
	}
	FinishListRow(out, rid, start, lane.value.elements.size());
}

// `diverted` (out) is the per-shred completeness signal for the keyed finalize: true when a PRESENT
// value at this scalar-shred path stays in the residual (a bare lane read would miss its `->>`), so
// the finalize must mark the shred not-complete. A container (object/array subtree), a present scalar
// that does not fit the typed/VARCHAR lane — all divert. Only an explicit JSON null leaves it false:
// a bare NULL read equals `->>` there. This function never runs for an absent path (the caller gates
// on `found`), so every NULL-lane return except explicit-null is a divert.
bool WriteLWWScalarShredValue(const LWWTreeNode &node, const ReconShred &shred, Vector &out, idx_t rid,
                              bool &diverted) {
	diverted = false;
	if (LWWNodeIsObject(node)) {
		// A merged object/array subtree at a scalar-shred path: it stays in the residual skeleton.
		diverted = true;
		return false;
	}
	JsonoView value_view = ViewOfBlob(node.value);
	if (!value_view.ParseHeader() || value_view.Slots() == 0) {
		diverted = true;
		return false;
	}
	auto slot_tag = SlotTag(value_view.SlotAt(0));
	if (slot_tag == tag::OBJ_START || slot_tag == tag::ARR_START) {
		// A container value: it cannot fit a scalar lane and stays in the residual.
		diverted = true;
		return false;
	}
	JsonoCursor cursor;
	auto scalar = DecodeScalarAt(value_view, cursor);
	auto primitive = JsonoScalarPrimitiveFromType(shred.type, "jsono_group_merge direct finalize");
	if (primitive == JsonoScalarPrimitive::Varchar) {
		if (scalar.kind != JsonoScalarKind::String) {
			// A non-string scalar (number/bool) renders to `->>` text but is not captured here, so it
			// stays in the residual; an explicit JSON null reads NULL either way.
			diverted = scalar.kind != JsonoScalarKind::Null;
			return false;
		}
		FlatVector::ValidityMutable(out).SetValid(rid);
		FlatVector::GetDataMutable<string_t>(out)[rid] =
		    StringVector::AddString(out, scalar.text.data(), scalar.text.size());
		return true;
	}
	if (!JsonoScalarFitsPrimitive(scalar, primitive)) {
		// A present scalar that does not fit the typed lane stays in the residual; an explicit JSON
		// null reads NULL either way, so a bare read of the NULL lane is correct.
		diverted = scalar.kind != JsonoScalarKind::Null;
		return false;
	}
	FlatVector::ValidityMutable(out).SetValid(rid);
	switch (primitive) {
	case JsonoScalarPrimitive::Bigint:
		FlatVector::GetDataMutable<int64_t>(out)[rid] = scalar.int_value;
		return true;
	case JsonoScalarPrimitive::Ubigint:
		FlatVector::GetDataMutable<uint64_t>(out)[rid] =
		    scalar.kind == JsonoScalarKind::UInt64 ? scalar.uint_value : uint64_t(scalar.int_value);
		return true;
	case JsonoScalarPrimitive::Double:
		FlatVector::GetDataMutable<double>(out)[rid] = scalar.double_value;
		return true;
	case JsonoScalarPrimitive::Boolean:
		FlatVector::GetDataMutable<bool>(out)[rid] = scalar.bool_value;
		return true;
	case JsonoScalarPrimitive::Varchar:
		break;
	}
	return false;
}

LWWTreeNode *FindLWWChild(LWWTreeNode &node, const PathStep &step) {
	auto key = nonstd::string_view(step.key.data(), step.key.size());
	auto child_idx = FindLWWChildIndex(node.children, key);
	bool found =
	    child_idx < node.children.size() &&
	    CompareJsonoKeys(nonstd::string_view(node.children[child_idx].key.data(), node.children[child_idx].key.size()),
	                     key) == 0;
	return found ? node.children[child_idx].node.get() : nullptr;
}

// The node at `steps`, or nullptr when the path is not in the tree.
LWWTreeNode *FindLWWPathNode(LWWTreeNode &root, const vector<PathStep> &steps) {
	LWWTreeNode *node = &root;
	for (auto &step : steps) {
		node = FindLWWChild(*node, step);
		if (!node) {
			return nullptr;
		}
	}
	return node;
}

// The direct finalize resolves a lane against the tree only at the lane's own path: the lane wins or
// loses to the value there by key. That is the whole resolution unless a non-object value sits on the
// way down (it may erase the lane, or turn back into an object only because of it), the tree holds
// an object at the lane path (it may be older or newer than the lane), or one lane path lies under
// another. A group like that folds its lanes into a copy of the tree and reshreds instead.
bool LWWLanePathNeedsTreeFold(LWWTreeNode &root, const vector<PathStep> &steps) {
	LWWTreeNode *node = &root;
	for (auto &step : steps) {
		if (node->has_value) {
			return true;
		}
		node = FindLWWChild(*node, step);
		if (!node) {
			return false;
		}
	}
	return LWWNodeIsObject(*node);
}

bool LWWStateHasLaneValues(const GroupMergeLWWState &state) {
	for (idx_t s = 0; state.scalar_lanes && s < state.scalar_lane_count; s++) {
		if (state.scalar_lanes[s].has_value) {
			return true;
		}
	}
	for (idx_t s = 0; state.list_lanes && s < state.list_lane_count; s++) {
		if (state.list_lanes[s].has_value) {
			return true;
		}
	}
	return false;
}

bool LWWLanesNeedTreeFold(const GroupMergeLWWState &state, const GroupMergeLWWBindData &bind_data) {
	if (bind_data.nested_lane_paths) {
		return LWWStateHasLaneValues(state);
	}
	for (idx_t s = 0; state.scalar_lanes && s < state.scalar_lane_count; s++) {
		if (state.scalar_lanes[s].has_value &&
		    LWWLanePathNeedsTreeFold(*state.root, bind_data.scalar_shreds[s].steps)) {
			return true;
		}
	}
	for (idx_t s = 0; state.list_lanes && s < state.list_lane_count; s++) {
		if (state.list_lanes[s].has_value && LWWLanePathNeedsTreeFold(*state.root, bind_data.list_shreds[s].steps)) {
			return true;
		}
	}
	return false;
}

// Fold one lane's winner into a tree as the write it stands for: its row wrote objects along the path
// and this non-object value at the end of it.
void FoldLWWLaneValue(LWWTreeNode &root, const vector<PathStep> &steps, nonstd::string_view K,
                      const OwnedJsonoBlob &value) {
	LWWTreeNode *node = &root;
	for (auto &step : steps) {
		if (node->has_value && CompareRawBytes(node->sort_key, K) >= 0) {
			return;
		}
		auto key = nonstd::string_view(step.key.data(), step.key.size());
		auto child_idx = FindLWWChildIndex(node->children, key);
		bool found = child_idx < node->children.size() &&
		             CompareJsonoKeys(nonstd::string_view(node->children[child_idx].key.data(),
		                                                  node->children[child_idx].key.size()),
		                              key) == 0;
		if (!found) {
			auto &allocator = LWWNodeAllocator(*node);
			node->children.insert(
			    node->children.begin() + child_idx,
			    LWWObjectChild(LWWString(step.key.data(), step.key.size(), allocator), NewLWWTreeNode(allocator)));
		}
		node = node->children[child_idx].node.get();
	}
	if (node->has_value) {
		int key_cmp = CompareRawBytes(node->sort_key, K);
		if (key_cmp > 0) {
			return;
		}
		if (key_cmp == 0) {
			if (CompareBlobValueTie(node->value, value) < 0) {
				AssignLWWBlob(node->value, value);
			}
			return;
		}
	}
	node->has_value = true;
	AssignBytes(node->sort_key, K);
	AssignLWWBlob(node->value, value);
	DropStaleLWWObjectKey(*node);
	PruneLWWChildren(*node, K);
}

// The group's document with the lane winners folded back in, for the plain finalize (a plain input,
// or a shredded group the direct finalize declined). The state itself is left as it is.
void EmitLWWStateDocument(const GroupMergeLWWState &state, const GroupMergeLWWBindData &bind_data,
                          JsonoBuilder &builder) {
	if (!LWWStateHasLaneValues(state)) {
		EmitLWWTreeNode(*state.root, builder, bind_data.merge_mode, 0);
		return;
	}
	auto root = CloneLWWTreeNode(*state.root);
	OwnedJsonoBlob value;
	for (idx_t s = 0; state.scalar_lanes && s < state.scalar_lane_count; s++) {
		auto &lane = state.scalar_lanes[s];
		if (!lane.has_value) {
			continue;
		}
		auto &shred = bind_data.scalar_shreds[s];
		const LWWString *text = nullptr;
		if (LWWScalarLaneHasText(bind_data.scalar_text_indices, s)) {
			text = &state.scalar_texts[bind_data.scalar_text_indices[s]];
		}
		SerializeLWWScalarLaneToBlob(shred.type, lane.value_bits, LWWScalarTextView(text), value);
		FoldLWWLaneValue(*root, shred.steps, LWWLaneSortKey(state, lane.sort_key_id), value);
	}
	JsonoBuilder list_builder;
	for (idx_t s = 0; state.list_lanes && s < state.list_lane_count; s++) {
		auto &lane = state.list_lanes[s];
		if (!lane.has_value) {
			continue;
		}
		auto &shred = bind_data.list_shreds[s];
		SerializeLWWListValueToBlob(lane.value, shred.type, value, list_builder);
		FoldLWWLaneValue(*root, shred.steps, LWWLaneSortKey(state, lane.sort_key_id), value);
	}
	EmitLWWTreeNode(*root, builder, bind_data.merge_mode, 0);
}

bool JsonoGroupMergeLWWFinalizeDirectShredded(Vector &result, UnifiedVectorFormat &state_fmt,
                                              GroupMergeLWWState *const *state_data,
                                              const GroupMergeLWWBindData &bind_data, idx_t count, idx_t offset) {
	auto &scalar_shreds = bind_data.scalar_shreds;
	auto &list_shreds = bind_data.list_shreds;
	auto &scalar_text_indices = bind_data.scalar_text_indices;
	if (!list_shreds.empty() && !bind_data.overlay_shreds.empty()) {
		return false;
	}
	for (idx_t i = 0; i < count; i++) {
		auto &state = *state_data[RowIndex(state_fmt, i)];
		if (state.has_input && state.root && LWWLanesNeedTreeFold(state, bind_data)) {
			return false;
		}
	}

	JsonoBodyWriter writer;
	writer.Init(result);
	vector<Vector *> shred_out(bind_data.shreds.size());
	for (idx_t f = 0; f < bind_data.shreds.size(); f++) {
		shred_out[f] = &JsonoShredVector(result, f);
		shred_out[f]->SetVectorType(VectorType::FLAT_VECTOR);
	}
	JsonoSpillStamp stamp;
	stamp.Init(result);
	auto &spill_ranks = bind_data.write.Model().spill_ranks;

	JsonoBuilder builder;
	vector<const vector<PathStep> *> scalar_strip_paths;
	vector<idx_t> stripped_child_indices;
	JsonoStrippedLanes stripped_lanes(bind_data.write.Model());
	vector<idx_t> list_override_indices;
	std::string manifest;
	for (idx_t i = 0; i < count; i++) {
		auto rid = i + offset;
		for (auto *shred : shred_out) {
			FlatVector::SetNull(*shred, rid, true);
		}
		// The clean/dirty marker + spill stamp lands after the scalar loop below has collected this
		// row's divert bits (a no-input group emits SQL NULL instead).
		stamp.ResetRow();

		auto &state = *state_data[RowIndex(state_fmt, i)];
		builder.Reset();
		scalar_strip_paths.clear();
		stripped_child_indices.clear();
		stripped_lanes.Clear();
		list_override_indices.clear();
		if (!state.has_input) {
			// Zero non-NULL inputs -> SQL NULL (DEFAULT_NULL_HANDLING): null the body and the whole
			// shreds subtree (set marker + every shred field) so struct Verify sees a fully-NULL row.
			writer.SetRowNull(rid);
			JsonoSetRowMarkerNull(result, rid);
			continue;
		}
		if (!state.root) {
			throw InternalException("jsono_group_merge: missing keyed aggregate root");
		}
		if (state.scalar_lanes && state.scalar_lane_count != scalar_shreds.size()) {
			throw InternalException("jsono_group_merge: scalar lane count changed inside one aggregate state");
		}
		if (state.list_lanes && state.list_lane_count != list_shreds.size()) {
			throw InternalException("jsono_group_merge: list lane count changed inside one aggregate state");
		}
		// A lane value makes the root an object: LWWLanesNeedTreeFold sent a group whose root holds a
		// value and a lane value to the plain route.
		if (LWWNodeIsObject(*state.root)) {
			for (idx_t s = 0; s < scalar_shreds.size(); s++) {
				auto &shred = scalar_shreds[s];
				auto *node = FindLWWPathNode(*state.root, shred.steps);
				auto *lane = FindLWWScalarLane(state, s);
				auto *lane_text = lane ? RequireLWWScalarLaneText(state, scalar_text_indices, s) : nullptr;
				bool found = node != nullptr;
				if (lane && (!found || CompareLWWScalarLaneToTreeLeaf(state, *lane, lane_text, shred, *node) >= 0)) {
					WriteLWWScalarLaneValue(*lane, lane_text, shred, *shred_out[shred.child], rid);
					if (found) {
						scalar_strip_paths.push_back(&shred.steps);
					}
					stripped_lanes.Mark(shred.child);
					continue;
				}
				if (!found) {
					continue;
				}
				bool diverted = false;
				if (WriteLWWScalarShredValue(*node, shred, *shred_out[shred.child], rid, diverted)) {
					scalar_strip_paths.push_back(&shred.steps);
					stripped_lanes.Mark(shred.child);
				}
				if (diverted) {
					stamp.SetBit(spill_ranks[shred.child]);
				}
			}
			for (idx_t s = 0; s < list_shreds.size(); s++) {
				auto &shred = list_shreds[s];
				auto key = nonstd::string_view(shred.steps[0].key.data(), shred.steps[0].key.size());
				auto child_idx = FindLWWChildIndex(state.root->children, key);
				bool found = child_idx < state.root->children.size() &&
				             CompareJsonoKeys(nonstd::string_view(state.root->children[child_idx].key.data(),
				                                                  state.root->children[child_idx].key.size()),
				                              key) == 0;
				auto *lane = state.list_lanes && state.list_lanes[s].has_value ? &state.list_lanes[s] : nullptr;
				if (!lane) {
					continue;
				}
				if (!found ||
				    CompareLWWListLaneToTreeLeaf(state, *lane, shred, *state.root->children[child_idx].node) >= 0) {
					if (found) {
						stripped_child_indices.push_back(child_idx);
					}
					WriteLWWListLaneValue(*lane, shred, *shred_out[shred.child], rid);
					stripped_lanes.Mark(shred.child);
					list_override_indices.push_back(s);
				}
			}
		}
		std::sort(stripped_child_indices.begin(), stripped_child_indices.end());
		EmitLWWTreeNodeWithListOverrides(*state.root, builder, scalar_strip_paths, stripped_child_indices,
		                                 list_override_indices, list_shreds, state.list_lanes, bind_data.merge_mode, 0);
		stamp.StampRow(rid);
		const std::string *manifest_ptr = nullptr;
		if (!stripped_lanes.Empty()) {
			manifest.clear();
			JsonoAppendStrippedShredManifest(manifest, stripped_lanes);
			manifest_ptr = &manifest;
		}
		writer.WriteRow(rid, builder, manifest_ptr);
	}
	return true;
}

unique_ptr<FunctionData> JsonoGroupMergeLWWBind(BindAggregateFunctionInput &input, OrderType direction,
                                                MergeMode merge_mode) {
	auto &context = input.GetClientContext();
	auto &function = input.GetBoundFunction();
	auto &arguments = input.GetArguments();
	if (arguments.size() != 2) {
		throw BinderException("%s requires a JSONO value and an order key argument", function.GetName());
	}
	if (arguments[0]->HasParameter() || arguments[1]->HasParameter()) {
		throw ParameterNotResolvedException();
	}
	auto &type = arguments[0]->GetReturnType();
	JsonoRequireExtensionOptimizerForShredded(context, type, function.GetName().GetIdentifierName());
	auto bind_data =
	    make_uniq<GroupMergeLWWBindData>(OrderModifiers(direction, OrderByNullType::NULLS_FIRST), merge_mode,
	                                     BufferManager::GetBufferManager(context), Allocator::Get(context));
	if (IsShreddedJsonoType(type)) {
		// Sticky shredding, same as jsono_group_merge: keep the shredded argument native and capture
		// the shreds. Update folds shredded rows directly and Finalize writes the native lanes out;
		// the reconstruct-to-plain / reshred pair is the fallback taken only when those decline.
		JsonoLayoutType layout;
		TryParseJsonoLayoutType(type, layout);
		for (auto &shred : layout.shreds) {
			bind_data->shreds.emplace_back(shred.first, shred.second);
		}
		bind_data->BuildShredPlan();
		function.GetArguments()[0] = type;
		function.SetReturnType(type);
	} else if (type.id() == LogicalTypeId::SQLNULL || IsJsonoType(type)) {
		function.GetArguments()[0] = JsonoType();
	} else {
		JsonoRejectForeignLayout(type, function.GetName().GetIdentifierName());
		throw BinderException("%s value argument must be JSONO", function.GetName());
	}
	// arguments[1] (order key) is not cast (function.arguments[1] is ANY), and CreateSortKey in Update
	// encodes it as ORDER BY sorts it: PushCollation wraps in the collation ORDER BY applies to the key
	// (a string's COLLATE or default_collation, DuckDB's own for types such as TIMETZ), as core
	// arg_min/arg_max do, because the sort key of the raw value orders those keys otherwise.
	ExpressionBinder::PushCollation(context, arguments[1], arguments[1]->GetReturnType());
	return std::move(bind_data);
}

unique_ptr<FunctionData> JsonoGroupMergeMaxBind(BindAggregateFunctionInput &input) {
	return JsonoGroupMergeLWWBind(input, OrderType::ASCENDING, MergeMode::IgnoreNulls);
}

unique_ptr<FunctionData> JsonoGroupMergeMinBind(BindAggregateFunctionInput &input) {
	return JsonoGroupMergeLWWBind(input, OrderType::DESCENDING, MergeMode::IgnoreNulls);
}

unique_ptr<FunctionData> JsonoGroupPatchMaxBind(BindAggregateFunctionInput &input) {
	return JsonoGroupMergeLWWBind(input, OrderType::ASCENDING, MergeMode::Patch);
}

// Encode each row's order key into a memcmp-comparable sort-key blob, with the direction baked in
// at bind (ASC → greatest wins, DESC → smallest wins; NULLS FIRST so a NULL key is the oldest patch).
void LWWMakeSortKeys(Vector &order_key, idx_t count, const GroupMergeLWWBindData &bind_data, Vector &sort_keys) {
	CreateSortKeyHelpers::CreateSortKey(order_key, count, bind_data.modifiers, sort_keys);
}

// Reconstruct a shredded input to plain for the keyed-LWW fallback below (the non-keyed direct fold
// in jsono_group_merge.cpp consumes the residual and lanes natively and never stages this). Plain
// input passes through unchanged.
Vector *GroupMergeReadInput(Vector &input, idx_t count, Vector &reconstructed) {
	if (IsShreddedJsonoType(input.GetType())) {
		JsonoReconstructToPlain(input, count, reconstructed);
		return &reconstructed;
	}
	return &input;
}

// Fallback for inputs the direct-shredded path declined (plain JSONO, or shreds it can't fold
// directly): reconstruct each row to plain and fold it. Same `state_for(row)` indirection as the
// direct path, so the ungrouped and grouped updates share this loop.
template <class StateFor>
void JsonoGroupMergeLWWReconstructFold(Vector inputs[], idx_t count, MergeMode merge_mode, UnifiedVectorFormat &sk_fmt,
                                       const string_t *sk_data, StateFor state_for) {
	Vector reconstructed(JsonoType(), count);
	JsonoRowReader reader;
	reader.Init(*GroupMergeReadInput(inputs[0], count, reconstructed), count);
	JsonoView view;
	for (idx_t row = 0; row < count; row++) {
		JsonoBlobRow blob;
		if (reader.Read(row, blob, view) != JsonoRowState::Value) {
			continue;
		}
		auto &k = sk_data[sk_fmt.sel->get_index(row)];
		auto K = nonstd::string_view(k.GetData(), k.GetSize());
		FoldRowLWW(state_for(row), view, K, merge_mode);
	}
}

void JsonoGroupMergeLWWSimpleUpdate(Vector inputs[], AggregateInputData &aggr_input_data, idx_t input_count,
                                    data_ptr_t state_ptr, idx_t count) {
	(void)input_count;
	auto &bind_data = aggr_input_data.bind_data->Cast<GroupMergeLWWBindData>();
	Vector sort_keys(LogicalType::BLOB, count);
	LWWMakeSortKeys(inputs[1], count, bind_data, sort_keys);
	UnifiedVectorFormat sk_fmt;
	sort_keys.ToUnifiedFormat(count, sk_fmt);
	auto sk_data = UnifiedVectorFormat::GetData<string_t>(sk_fmt);
	auto &state = *reinterpret_cast<GroupMergeLWWState *>(state_ptr);
	auto account = [&]() {
		AccountLWWUpdateStates(count, bind_data.buffer_manager, [&](idx_t) -> GroupMergeLWWState & { return state; });
	};
	if (JsonoGroupMergeLWWSimpleUpdateDirectShredded(inputs, bind_data, state_ptr, count, sk_fmt, sk_data)) {
		account();
		return;
	}
	JsonoGroupMergeLWWReconstructFold(inputs, count, bind_data.merge_mode, sk_fmt, sk_data,
	                                  [&](idx_t) -> GroupMergeLWWState & { return state; });
	account();
}

void JsonoGroupMergeLWWUpdate(Vector inputs[], AggregateInputData &aggr_input_data, idx_t input_count, Vector &states,
                              idx_t count) {
	(void)input_count;
	auto &bind_data = aggr_input_data.bind_data->Cast<GroupMergeLWWBindData>();
	Vector sort_keys(LogicalType::BLOB, count);
	LWWMakeSortKeys(inputs[1], count, bind_data, sort_keys);
	UnifiedVectorFormat sk_fmt;
	sort_keys.ToUnifiedFormat(count, sk_fmt);
	auto sk_data = UnifiedVectorFormat::GetData<string_t>(sk_fmt);
	UnifiedVectorFormat state_fmt;
	states.ToUnifiedFormat(count, state_fmt);
	auto state_data = UnifiedVectorFormat::GetData<GroupMergeLWWState *>(state_fmt);
	// Settle each state's pending bytes after the chunk folds; the pending == 0 fast path skips states no
	// incoming row resized (the common steady-state LWW case).
	auto account = [&]() {
		AccountLWWUpdateStates(count, bind_data.buffer_manager, [&](idx_t row) -> GroupMergeLWWState & {
			return *state_data[RowIndex(state_fmt, row)];
		});
	};
	if (JsonoGroupMergeLWWUpdateDirectShredded(inputs, bind_data, count, sk_fmt, sk_data, state_fmt, state_data)) {
		account();
		return;
	}
	JsonoGroupMergeLWWReconstructFold(
	    inputs, count, bind_data.merge_mode, sk_fmt, sk_data,
	    [&](idx_t row) -> GroupMergeLWWState & { return *state_data[RowIndex(state_fmt, row)]; });
	account();
}

void JsonoGroupMergeLWWCombine(Vector &source, Vector &target, AggregateInputData &aggr_input_data, idx_t count) {
	auto &bind_data = aggr_input_data.bind_data->Cast<GroupMergeLWWBindData>();

	UnifiedVectorFormat source_fmt;
	source.ToUnifiedFormat(count, source_fmt);
	auto source_data = UnifiedVectorFormat::GetData<GroupMergeLWWState *>(source_fmt);
	auto target_data = FlatVector::GetData<GroupMergeLWWState *>(target);
	auto destructive = aggr_input_data.combine_type == AggregateCombineType::ALLOW_DESTRUCTIVE;

	for (idx_t row = 0; row < count; row++) {
		auto &src = *source_data[RowIndex(source_fmt, row)];
		if (!src.has_input) {
			continue;
		}
		if (!src.root) {
			throw InternalException("jsono_group_merge: missing keyed aggregate root");
		}
		auto &tgt = *target_data[row];
		if (!tgt.has_input) {
			if (destructive) {
				tgt.root = src.root;
				tgt.scalar_lanes = src.scalar_lanes;
				tgt.scalar_lane_count = src.scalar_lane_count;
				tgt.scalar_texts = src.scalar_texts;
				tgt.scalar_text_lane_count = src.scalar_text_lane_count;
				tgt.list_lanes = src.list_lanes;
				tgt.list_lane_count = src.list_lane_count;
				tgt.lane_sort_keys = src.lane_sort_keys;
				src.root = nullptr;
				src.scalar_lanes = nullptr;
				src.scalar_lane_count = 0;
				src.scalar_texts = nullptr;
				src.scalar_text_lane_count = 0;
				src.list_lanes = nullptr;
				src.list_lane_count = 0;
				src.lane_sort_keys = nullptr;
				src.has_input = false;
			} else {
				tgt.root = CloneLWWTreeNode(*src.root).release();
				MergeLWWLanes(tgt, src, bind_data, false);
			}
			tgt.has_input = true;
			continue;
		}
		if (!tgt.root) {
			throw InternalException("jsono_group_merge: missing keyed aggregate root");
		}
		MergeLWWTreeInto(*tgt.root, *src.root, nullptr, nullptr, destructive);
		MergeLWWLanes(tgt, src, bind_data, destructive);
		if (destructive) {
			DeleteLWWObject(*src.allocator, src.root);
			src.root = nullptr;
			src.has_input = false;
		}
	}
	auto &bm = bind_data.buffer_manager;
	// Targets grow; a destructive combine also shrinks sources by moving their trees/lanes out. Account
	// sources (freeing the transferred bytes) only in the destructive case, then targets (reserving them),
	// so the transfer nets to zero and a PRESERVE_INPUT window combine only reserves the copy.
	if (destructive) {
		AccountDistinctStates<GroupMergeLWWState>(
		    count, bm, [&](idx_t row) -> GroupMergeLWWState & { return *source_data[RowIndex(source_fmt, row)]; },
		    [](const GroupMergeLWWState &s) { return GroupMergeLWWFootprint(s); });
	}
	AccountDistinctStates<GroupMergeLWWState>(
	    count, bm, [&](idx_t row) -> GroupMergeLWWState & { return *target_data[row]; },
	    [](const GroupMergeLWWState &s) { return GroupMergeLWWFootprint(s); });
	// The exact-footprint Resize above is authoritative: reserved now equals the true size, so the pending
	// deltas the transfer left (lane sort keys, a dropped root object key) are already counted. Reset them on
	// every accounted state -- sources only in the destructive case, mirroring the walk above (a
	// PRESERVE_INPUT window combine leaves the untouched source's own pending intact).
	for (idx_t row = 0; row < count; row++) {
		auto &tgt = *target_data[row];
		tgt.mem_pending = 0;
	}
	if (destructive) {
		for (idx_t row = 0; row < count; row++) {
			auto &src = *source_data[RowIndex(source_fmt, row)];
			src.mem_pending = 0;
		}
	}
}

// Serialize each group's document into `out` (SQL NULL for a group without input).
void FinalizeLWWPlainGroups(Vector &out, UnifiedVectorFormat &state_fmt, GroupMergeLWWState *const *state_data,
                            const GroupMergeLWWBindData &bind_data, idx_t count, idx_t base) {
	JsonoBodyWriter writer;
	writer.Init(out);
	JsonoBuilder builder;
	for (idx_t i = 0; i < count; i++) {
		auto rid = i + base;
		auto &state = *state_data[RowIndex(state_fmt, i)];
		builder.Reset();
		if (!state.has_input) {
			// Zero non-NULL inputs -> SQL NULL (DEFAULT_NULL_HANDLING). `out` is plain here (shreds
			// empty, or the reshred-fallback's plain temp, where JsonoShredFromLayout carries the NULL
			// row through into the shredded result).
			writer.SetRowNull(rid);
			continue;
		}
		if (!state.root) {
			throw InternalException("jsono_group_merge: missing keyed aggregate root");
		}
		EmitLWWStateDocument(state, bind_data, builder);
		writer.WriteRow(rid, builder);
	}
}

void JsonoGroupMergeLWWFinalize(Vector &states, AggregateFinalizeInputData &aggr_input_data, Vector &result,
                                idx_t count, idx_t offset) {
	UnifiedVectorFormat state_fmt;
	states.ToUnifiedFormat(count, state_fmt);
	auto state_data = UnifiedVectorFormat::GetData<GroupMergeLWWState *>(state_fmt);

	auto &bind_data = aggr_input_data.bind_data->Cast<GroupMergeLWWBindData>();
	if (bind_data.shreds.empty()) {
		FinalizeLWWPlainGroups(result, state_fmt, state_data, bind_data, count, offset);
		return;
	}
	if (JsonoGroupMergeLWWFinalizeDirectShredded(result, state_fmt, state_data, bind_data, count, offset)) {
		return;
	}
	Vector plain(JsonoType(), count);
	FinalizeLWWPlainGroups(plain, state_fmt, state_data, bind_data, count, 0);
	Vector shredded(result.GetType(), count);
	JsonoShredFromLayout(plain, count, bind_data.write, shredded);
	result.SetVectorType(VectorType::FLAT_VECTOR);
	VectorOperations::Copy(shredded, result, count, 0, offset);
}

// Hands every state the bind's allocator before anything allocates: the state needs it again in Destroy,
// where the bind data may be gone.
void JsonoGroupMergeLWWInitialize(AggregateStateInput &input, data_ptr_t *states, idx_t count) {
	auto &allocator = input.bind_data->Cast<GroupMergeLWWBindData>().allocator;
	for (idx_t i = 0; i < count; i++) {
		GroupMergeLWWFunction::Initialize(*reinterpret_cast<GroupMergeLWWState *>(states[i]), allocator);
	}
}

AggregateFunction JsonoGroupMergeKeyedFunction(const char *name, bind_aggregate_function_t bind) {
	AggregateFunction fun(name, {LogicalType::ANY, LogicalType::ANY}, JsonoType(),
	                      AggregateFunction::StateSize<GroupMergeLWWState>, JsonoGroupMergeLWWInitialize,
	                      JsonoGroupMergeLWWUpdate, JsonoGroupMergeLWWCombine, JsonoGroupMergeLWWFinalize,
	                      FunctionNullHandling::DEFAULT_NULL_HANDLING, nullptr, bind,
	                      AggregateFunction::StateDestroy<GroupMergeLWWState, GroupMergeLWWFunction>);
	// The fold by the key argument is commutative and associative over the keyed state: declaring it
	// not-order-dependent lets DuckDB stream rows into Update (no ordered-aggregate row buffer).
	fun.SetOrderDependent(AggregateOrderDependent::NOT_ORDER_DEPENDENT);
	fun.SetFallible();
	return fun;
}

} // namespace

void RegisterJsonoGroupMergeKeyed(ExtensionLoader &loader) {
	// Order-independent keyed variants: the order key is an argument the state keeps per path,
	// so these are commutative/associative (no ORDER BY, no O(rows) buffering — memory O(groups)).
	loader.RegisterFunction(JsonoGroupMergeKeyedFunction("jsono_group_merge_max", JsonoGroupMergeMaxBind));
	loader.RegisterFunction(JsonoGroupMergeKeyedFunction("jsono_group_merge_min", JsonoGroupMergeMinBind));
	loader.RegisterFunction(JsonoGroupMergeKeyedFunction("jsono_group_patch_max", JsonoGroupPatchMaxBind));
}

} // namespace duckdb
