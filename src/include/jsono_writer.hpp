#pragma once

#include "jsono.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/list_vector.hpp"
#include "duckdb/common/vector/string_vector.hpp"
#include "duckdb/common/vector/struct_vector.hpp"
#include "duckdb/common/vector/unified_vector_format.hpp"

#include "string_view.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace duckdb {

struct CastParameters;

namespace jsono {

// The number of body BLOBs and their fixed child order inside the body STRUCT.
constexpr idx_t BODY_BLOB_COUNT = 6;
constexpr idx_t BODY_SLOTS = 0;
constexpr idx_t BODY_KEY_HEAP = 1;
constexpr idx_t BODY_STRING_HEAP = 2;
constexpr idx_t BODY_SKIPS = 3;
constexpr idx_t BODY_LENGTHS = 4;
constexpr idx_t BODY_NUMS = 5;

// A value jsono cannot store: a non-finite number, a writer limit (nesting depth, key, string, container or row
// size), or input that is not JSON. TRY_CAST makes such a row NULL. Corrupt storage read on the way is a plain
// InvalidInputException, so a catch of this type never turns it into NULL.
class JsonoRejectedValueException : public InvalidInputException {
public:
	using InvalidInputException::InvalidInputException;
};

// JSON has no representation for NaN/Infinity: every writer rejects one before it stores the number.
inline void CheckJsonoFiniteDouble(double v) {
	if (!std::isfinite(v)) {
		throw JsonoRejectedValueException("jsono: cannot store non-finite double value (NaN/Infinity)");
	}
}

// A string's length is one u32 `lengths` entry; the fixed width is what keeps LengthAt(i) O(1) for checkpoint
// jumps, so a longer string is rejected rather than widened.
inline void CheckJsonoStringLength(size_t len) {
	if (len > std::numeric_limits<uint32_t>::max()) {
		throw JsonoRejectedValueException("jsono: string value exceeds storage limits");
	}
}

// A KEY slot packs a 36-bit heap offset and a 24-bit length; reject rather than silently truncate.
constexpr uint64_t KEY_OFFSET_LIMIT = PAYLOAD_MASK >> HEAP_LEN_BITS;

inline void CheckJsonoKeyLength(uint64_t len) {
	if (len > HEAP_LEN_MASK) {
		throw JsonoRejectedValueException("jsono: object key exceeds maximum length");
	}
}

inline uint64_t MakeCheckedKeySlot(uint64_t offset, uint64_t len) {
	CheckJsonoKeyLength(len);
	if (offset > KEY_OFFSET_LIMIT) {
		throw JsonoRejectedValueException("jsono: key heap exceeds storage limits");
	}
	return MakeSlot(tag::KEY, MakeKeyPayload(offset, len));
}

struct JsonoBuilder {
	std::vector<uint64_t> slots;
	std::vector<char> key_heap;
	std::vector<char> string_heap;
	std::vector<uint32_t> lengths;
	std::vector<uint64_t> nums;
	// Sparse span storage: spans exist only for non-empty arrays and objects with
	// child_count > OBJECT_CHECKPOINT_STRIDE. `span_ids` holds their container ids; it is sorted by
	// construction (ids are assigned in container-start order, and a span is pushed
	// either at the container's own start or at its first container child's start —
	// at which point its subtree has produced no spans yet). `skips` is the parallel
	// span array.
	std::vector<uint32_t> span_ids;
	std::vector<ContainerSpan> skips;
	std::vector<ObjectCheckpointIndex> object_checkpoint_index;
	std::vector<ObjectCursorCheckpoint> object_checkpoints;
	uint64_t container_count = 0;

	static constexpr size_t NO_SPAN = std::numeric_limits<size_t>::max();

	struct OpenContainer {
		uint64_t id;
		uint64_t tag;
		uint32_t child_count;
		uint32_t checkpoint_offset;
		uint16_t checkpoint_stride;
		uint32_t next_child_index;
		size_t span_index;
		size_t start_slot;
		size_t start_string;
		size_t start_length;
		size_t start_num;
	};

	std::vector<OpenContainer> open_containers;

	void Reset() {
		slots.clear();
		key_heap.clear();
		string_heap.clear();
		lengths.clear();
		nums.clear();
		span_ids.clear();
		skips.clear();
		object_checkpoint_index.clear();
		object_checkpoints.clear();
		open_containers.clear();
		container_count = 0;
	}

	// Push a KEY slot referencing key bytes already present at [offset, offset+len).
	void PushKeySlot(uint64_t offset, uint64_t len) {
		slots.push_back(MakeCheckedKeySlot(offset, len));
	}

	void EmitKeySlot(nonstd::string_view sv) {
		auto offset = key_heap.size();
		PushKeySlot(uint64_t(offset), uint64_t(sv.size()));
		key_heap.insert(key_heap.end(), sv.begin(), sv.end());
	}

	// Append one `lengths` entry.
	void PushLength(size_t len) {
		CheckJsonoStringLength(len);
		lengths.push_back(uint32_t(len));
	}

	void EmitString(nonstd::string_view s) {
		PushLength(s.size());
		string_heap.insert(string_heap.end(), s.begin(), s.end());
		slots.push_back(MakeSlot(tag::VAL_STR_HEAP, 0));
	}

	void EmitInt(int64_t v) {
		slots.push_back(FitsInt60(v) ? MakeSlot(tag::VAL_INT60, 0) : MakeExtSlot(ext_subtype::INT64));
		nums.push_back(uint64_t(v));
	}

	// Stay on the encoding ladder: an int64-representable value takes INT60/VAL_EXT-INT64 so
	// its slot tag never depends on which writer produced it; only 2^63..2^64-1 is UINT64.
	static bool UIntStoresAsInt(uint64_t v) {
		return v <= uint64_t(std::numeric_limits<int64_t>::max());
	}

	void EmitUInt(uint64_t v) {
		if (UIntStoresAsInt(v)) {
			EmitInt(int64_t(v));
			return;
		}
		slots.push_back(MakeExtSlot(ext_subtype::UINT64));
		nums.push_back(v);
	}

	void EmitDouble(double v) {
		CheckJsonoFiniteDouble(v);
		slots.push_back(MakeExtSlot(ext_subtype::DOUBLE));
		uint64_t bits;
		std::memcpy(&bits, &v, sizeof(bits));
		nums.push_back(bits);
	}

	void EmitDec60(bool negative, uint64_t abs_mantissa, uint64_t scale) {
		slots.push_back(MakeSlot(tag::VAL_DEC60, 0));
		nums.push_back(MakeDec60Payload(negative, abs_mantissa, scale));
	}

	// VAL_EXT/NUMBER: raw byte-exact number text stored in string_heap and
	// consumed in walk order, like a string value.
	void EmitNumberText(nonstd::string_view text) {
		PushLength(text.size());
		string_heap.insert(string_heap.end(), text.begin(), text.end());
		slots.push_back(MakeExtSlot(ext_subtype::NUMBER));
	}

	void EmitBool(bool b) {
		slots.push_back(MakeSlot(b ? tag::VAL_TRUE : tag::VAL_FALSE, 0));
	}

	void EmitNull() {
		slots.push_back(MakeSlot(tag::VAL_NULL, 0));
	}

	// Whether a container starts with a ContainerSpan placeholder: arrays first reserve
	// one because their final size is only known at close; empty arrays drop it again in
	// FinishContainer. Large objects keep a span for subtree skip and cursor checkpoints.
	// Small objects store no span, even with container children: their key count is bounded,
	// so skipping them by walking their immediate children is cheap.
	static bool ContainerStoresSpan(uint64_t container_tag, uint32_t child_count) {
		return container_tag == tag::ARR_START ||
		       (container_tag == tag::OBJ_START && child_count > OBJECT_CHECKPOINT_STRIDE);
	}

	void PushContainerSpanPlaceholder(uint64_t id, size_t &span_index) {
		span_index = skips.size();
		span_ids.push_back(uint32_t(id));
		skips.push_back(ContainerSpan {0, 0, 0, 0, 0});
	}

	void EmitContainerStart(uint64_t container_tag, uint32_t child_count) {
		// open_containers.size() is the current nesting depth; reject before opening
		// another level so deep input cannot overflow the recursive tape walkers.
		if (open_containers.size() >= JSONO_MAX_NESTING_DEPTH) {
			throw JsonoRejectedValueException("jsono: nesting depth exceeds maximum of %llu",
			                                  (unsigned long long)JSONO_MAX_NESTING_DEPTH);
		}
		// The sparse span index stores u32 ids (and CONTAINER_ID_MAX bounds the payload).
		if (container_count > std::numeric_limits<uint32_t>::max() || container_count > CONTAINER_ID_MAX) {
			throw JsonoRejectedValueException("jsono: too many containers for storage");
		}
		auto id = container_count++;
		auto span_index = NO_SPAN;
		if (ContainerStoresSpan(container_tag, child_count)) {
			PushContainerSpanPlaceholder(id, span_index);
		}
		auto checkpoint_offset = NO_OBJECT_CHECKPOINTS;
		auto checkpoint_stride = uint16_t(0);
		if (container_tag == tag::OBJ_START && child_count > OBJECT_CHECKPOINT_STRIDE) {
			checkpoint_stride = OBJECT_CHECKPOINT_STRIDE;
			auto checkpoint_count = (child_count - 1) / checkpoint_stride;
			if (object_checkpoints.size() > std::numeric_limits<uint32_t>::max() - checkpoint_count) {
				throw JsonoRejectedValueException("jsono: too many object cursor checkpoints for storage");
			}
			checkpoint_offset = uint32_t(object_checkpoints.size());
			object_checkpoint_index.push_back(
			    ObjectCheckpointIndex {uint32_t(id), checkpoint_offset, checkpoint_stride, 0});
			object_checkpoints.resize(object_checkpoints.size() + checkpoint_count);
		}
		open_containers.push_back(OpenContainer {id, container_tag, child_count, checkpoint_offset, checkpoint_stride,
		                                         0, span_index, slots.size(), string_heap.size(), lengths.size(),
		                                         nums.size()});
		slots.push_back(MakeSlot(container_tag, MakeContainerPayload(id, child_count)));
	}

	void EmitObjectChildStart() {
		if (open_containers.empty() || open_containers.back().tag != tag::OBJ_START) {
			throw InternalException("jsono writer: object child start without object container");
		}
		auto &open = open_containers.back();
		if (open.next_child_index >= open.child_count) {
			throw InternalException("jsono writer: too many object children");
		}
		if (open.checkpoint_offset != NO_OBJECT_CHECKPOINTS && open.next_child_index > 0 &&
		    open.next_child_index % open.checkpoint_stride == 0) {
			auto value_start = open.start_slot + 1 + size_t(open.child_count);
			auto slot_delta = slots.size() - value_start;
			auto string_delta = string_heap.size() - open.start_string;
			auto length_delta = lengths.size() - open.start_length;
			auto num_delta = nums.size() - open.start_num;
			if (slot_delta > std::numeric_limits<uint32_t>::max() ||
			    string_delta > std::numeric_limits<uint32_t>::max() ||
			    length_delta > std::numeric_limits<uint32_t>::max() ||
			    num_delta > std::numeric_limits<uint32_t>::max()) {
				throw JsonoRejectedValueException("jsono: object cursor checkpoint exceeds storage limits");
			}
			object_checkpoints[open.checkpoint_offset + open.next_child_index / open.checkpoint_stride - 1] =
			    ObjectCursorCheckpoint {uint32_t(slot_delta), uint32_t(string_delta), uint32_t(length_delta),
			                            uint32_t(num_delta)};
		}
		open.next_child_index++;
	}

	void FinishContainer() {
		if (open_containers.empty()) {
			throw InternalException("jsono writer: container end without start");
		}
		auto open = open_containers.back();
		open_containers.pop_back();
		if (open.tag == tag::OBJ_START && open.next_child_index != open.child_count) {
			throw InternalException("jsono writer: object child count mismatch");
		}
		if (open.span_index == NO_SPAN) {
			return;
		}
		auto slot_span = slots.size() - open.start_slot;
		auto string_byte_span = string_heap.size() - open.start_string;
		auto length_count = lengths.size() - open.start_length;
		auto num_count = nums.size() - open.start_num;
		if (open.tag == tag::ARR_START && slot_span == 2) {
			if (open.span_index + 1 != skips.size() || span_ids[open.span_index] != open.id) {
				throw InternalException("jsono writer: empty array span is not the last sparse span");
			}
			span_ids.pop_back();
			skips.pop_back();
			return;
		}
		if (slot_span > std::numeric_limits<uint32_t>::max() ||
		    string_byte_span > std::numeric_limits<uint32_t>::max() ||
		    length_count > std::numeric_limits<uint32_t>::max() || num_count > std::numeric_limits<uint32_t>::max()) {
			throw JsonoRejectedValueException("jsono: container span exceeds storage limits");
		}
		// Spanned objects carry a shape_hash over their stored (sorted) KEY slots; arrays
		// leave it 0. The struct constructor's external_root_keys fast path writes KEY slots
		// whose offsets point into a shared external key_heap (not this builder's), so guard
		// the fingerprint on the last key being in-bounds; that owner patches skips afterward.
		uint64_t shape_hash = 0;
		if (open.tag == tag::OBJ_START && open.child_count > 0) {
			auto last_key_payload = SlotPayload(slots[open.start_slot + open.child_count]);
			if (KeyOffset(last_key_payload) + KeyLen(last_key_payload) <= key_heap.size()) {
				shape_hash = HashObjectKeySlots(slots.data(), open.start_slot + 1, open.child_count, key_heap.data());
			}
		} else if (open.tag == tag::OBJ_START) {
			shape_hash = HASH_SEED; // empty object: stable constant, matches HashObjectKeySlots(0 keys)
		}
		skips[open.span_index] = ContainerSpan {uint32_t(slot_span), uint32_t(string_byte_span), shape_hash,
		                                        uint32_t(length_count), uint32_t(num_count)};
	}

	void EmitObjectStart(uint64_t N) {
		if (N > CONTAINER_CHILD_COUNT_MASK) {
			throw JsonoRejectedValueException("jsono: object has too many keys for storage");
		}
		EmitContainerStart(tag::OBJ_START, uint32_t(N));
	}

	void EmitObjectEnd() {
		slots.push_back(MakeSlot(tag::OBJ_END, 0));
		FinishContainer();
	}

	void EmitArrayStart() {
		EmitContainerStart(tag::ARR_START, 0);
	}

	void EmitArrayEnd() {
		slots.push_back(MakeSlot(tag::ARR_END, 0));
		FinishContainer();
	}
};

// Allocates one body blob of a row. Each limit of the row can hold while a blob of it outgrows a DuckDB string
// (three 2 GiB strings in one string heap): that is a row jsono cannot store, not an engine failure.
inline string_t EmptyJsonoBlob(Vector &vec, size_t size) {
	if (size > string_t::MAX_STRING_SIZE) {
		throw JsonoRejectedValueException("jsono: row exceeds storage limits");
	}
	return StringVector::EmptyString(vec, size);
}

inline string_t WriteBlobInto(Vector &vec, const char *data, size_t size) {
	auto s = EmptyJsonoBlob(vec, size);
	if (size > 0) {
		std::memcpy(s.GetDataWriteable(), data, size);
	}
	s.Finalize();
	return s;
}

// Stamp the 8-byte JsonoHeader at the start of a slots buffer. `flags` differs per
// caller (SORTED_KEYS vs 0), so it is explicit — a wrong flag silently corrupts read ordering.
inline void WriteJsonoHeaderInto(uint8_t *slots_buf, uint8_t flags) {
	JsonoHeader header;
	header.magic = MAGIC;
	header.reserved0 = 0;
	header.flags = flags;
	header.reserved1 = 0;
	std::memcpy(slots_buf, &header, JSONO_HEADER_SIZE);
}

// Stamp an empty ContainerMetadataHeader {0,0,0} at the start of a skips buffer (no spans,
// no checkpoints) — for scalar/leaf rows whose skips blob is the header alone.
inline void WriteEmptyMetadataInto(uint8_t *skips_buf) {
	ContainerMetadataHeader header {0, 0, 0};
	std::memcpy(skips_buf, &header, sizeof(header));
}

inline string_t WriteJsonoBlobInto(Vector &vec, const JsonoBuilder &builder) {
	auto slots_bytes = builder.slots.size() * sizeof(uint64_t);
	auto slots_total = JSONO_HEADER_SIZE + slots_bytes;
	auto slots_str = EmptyJsonoBlob(vec, slots_total);
	auto slots_dst = slots_str.GetDataWriteable();

	WriteJsonoHeaderInto(reinterpret_cast<uint8_t *>(slots_dst), flags::SORTED_KEYS);
	if (slots_bytes > 0) {
		std::memcpy(slots_dst + JSONO_HEADER_SIZE, builder.slots.data(), slots_bytes);
	}
	slots_str.Finalize();
	return slots_str;
}

// `manifest` is the pre-serialized shred-manifest tail (see ShredManifestEntry in jsono.hpp),
// appended after the checkpoint sections; only the shred writer passes one.
inline string_t WriteSkipsBlobInto(Vector &vec, const JsonoBuilder &builder, const std::string *manifest = nullptr) {
	auto span_ids_bytes = builder.span_ids.size() * sizeof(uint32_t);
	auto spans_bytes = builder.skips.size() * sizeof(ContainerSpan);
	auto index_bytes = builder.object_checkpoint_index.size() * sizeof(ObjectCheckpointIndex);
	auto checkpoints_bytes = builder.object_checkpoints.size() * sizeof(ObjectCursorCheckpoint);
	auto manifest_bytes = manifest ? manifest->size() : 0;
	auto total = sizeof(ContainerMetadataHeader) + span_ids_bytes + spans_bytes + index_bytes + checkpoints_bytes +
	             manifest_bytes;
	auto skips_str = EmptyJsonoBlob(vec, total);
	auto skips_dst = skips_str.GetDataWriteable();

	if (builder.skips.size() > std::numeric_limits<uint32_t>::max() ||
	    builder.object_checkpoint_index.size() > std::numeric_limits<uint32_t>::max() ||
	    builder.object_checkpoints.size() > std::numeric_limits<uint32_t>::max()) {
		throw JsonoRejectedValueException("jsono: skips blob exceeds storage limits");
	}
	ContainerMetadataHeader header;
	header.span_count = uint32_t(builder.skips.size());
	header.checkpoint_index_count = uint32_t(builder.object_checkpoint_index.size());
	header.checkpoint_count = uint32_t(builder.object_checkpoints.size());
	std::memcpy(skips_dst, &header, sizeof(header));
	auto offset = sizeof(header);
	if (span_ids_bytes > 0) {
		std::memcpy(skips_dst + offset, builder.span_ids.data(), span_ids_bytes);
	}
	offset += span_ids_bytes;
	if (spans_bytes > 0) {
		std::memcpy(skips_dst + offset, builder.skips.data(), spans_bytes);
	}
	offset += spans_bytes;
	if (index_bytes > 0) {
		std::memcpy(skips_dst + offset, builder.object_checkpoint_index.data(), index_bytes);
	}
	offset += index_bytes;
	if (checkpoints_bytes > 0) {
		std::memcpy(skips_dst + offset, builder.object_checkpoints.data(), checkpoints_bytes);
	}
	offset += checkpoints_bytes;
	if (manifest_bytes > 0) {
		std::memcpy(skips_dst + offset, manifest->data(), manifest_bytes);
	}
	skips_str.Finalize();
	return skips_str;
}

inline string_t WriteLengthsBlobInto(Vector &vec, const JsonoBuilder &builder) {
	return WriteBlobInto(vec, reinterpret_cast<const char *>(builder.lengths.data()),
	                     builder.lengths.size() * sizeof(uint32_t));
}

inline string_t WriteNumsBlobInto(Vector &vec, const JsonoBuilder &builder) {
	return WriteBlobInto(vec, reinterpret_cast<const char *>(builder.nums.data()),
	                     builder.nums.size() * sizeof(uint64_t));
}

// The two struct levels above the six blob vectors of a jsono vector (plain or shredded): top-level
// layout field [0] -> body [0]. A reader and the writer handle the validity of both; the blobs are
// the body's children. V is const Vector for a read and Vector for a write.
template <class V>
struct JsonoBodyLevels {
	V &layout;
	V &body;
};

template <class V>
JsonoBodyLevels<V> JsonoBodyLevelsOf(V &value) {
	auto &layout = StructVector::GetEntries(value)[0];
	return {layout, StructVector::GetEntries(layout)[0]};
}

// A self-owned JSONO blob: a complete document (header + metadata framing) serialized into six
// owned byte streams, viewable in place — shared here so the six-blob framing (including the
// oversized-count guard) has one source of truth for every accumulator that owns documents.
// STRING picks where the streams live: an aggregate state that allocates through the database's
// Allocator keeps its documents in strings over that allocator.
template <class STRING>
struct BasicOwnedJsonoBlob {
	STRING slots;
	STRING key_heap;
	STRING string_heap;
	STRING skips;
	STRING lengths;
	STRING nums;

	BasicOwnedJsonoBlob() = default;
	explicit BasicOwnedJsonoBlob(const typename STRING::allocator_type &allocator)
	    : slots(allocator), key_heap(allocator), string_heap(allocator), skips(allocator), lengths(allocator),
	      nums(allocator) {
	}
};

using OwnedJsonoBlob = BasicOwnedJsonoBlob<std::string>;

template <class STRING>
void SerializeBuilderToBlob(const JsonoBuilder &builder, BasicOwnedJsonoBlob<STRING> &out) {
	auto slots_bytes = builder.slots.size() * sizeof(uint64_t);
	out.slots.resize(JSONO_HEADER_SIZE + slots_bytes);
	WriteJsonoHeaderInto(reinterpret_cast<uint8_t *>(&out.slots[0]), flags::SORTED_KEYS);
	if (slots_bytes > 0) {
		std::memcpy(&out.slots[JSONO_HEADER_SIZE], builder.slots.data(), slots_bytes);
	}
	out.key_heap.assign(builder.key_heap.data(), builder.key_heap.size());
	out.string_heap.assign(builder.string_heap.data(), builder.string_heap.size());
	out.lengths.assign(reinterpret_cast<const char *>(builder.lengths.data()),
	                   builder.lengths.size() * sizeof(uint32_t));
	out.nums.assign(reinterpret_cast<const char *>(builder.nums.data()), builder.nums.size() * sizeof(uint64_t));

	auto span_ids_bytes = builder.span_ids.size() * sizeof(uint32_t);
	auto spans_bytes = builder.skips.size() * sizeof(ContainerSpan);
	auto index_bytes = builder.object_checkpoint_index.size() * sizeof(ObjectCheckpointIndex);
	auto checkpoints_bytes = builder.object_checkpoints.size() * sizeof(ObjectCursorCheckpoint);
	if (builder.skips.size() > std::numeric_limits<uint32_t>::max() ||
	    builder.object_checkpoint_index.size() > std::numeric_limits<uint32_t>::max() ||
	    builder.object_checkpoints.size() > std::numeric_limits<uint32_t>::max()) {
		// Fail loud on the 32-bit count truncation rather than silently writing a wrong header, matching
		// WriteSkipsBlobInto on the writer path.
		throw JsonoRejectedValueException("jsono: skips blob exceeds storage limits");
	}
	out.skips.resize(sizeof(ContainerMetadataHeader) + span_ids_bytes + spans_bytes + index_bytes + checkpoints_bytes);
	ContainerMetadataHeader meta;
	meta.span_count = uint32_t(builder.skips.size());
	meta.checkpoint_index_count = uint32_t(builder.object_checkpoint_index.size());
	meta.checkpoint_count = uint32_t(builder.object_checkpoints.size());
	size_t off = 0;
	std::memcpy(&out.skips[off], &meta, sizeof(meta));
	off += sizeof(meta);
	if (span_ids_bytes > 0) {
		std::memcpy(&out.skips[off], builder.span_ids.data(), span_ids_bytes);
		off += span_ids_bytes;
	}
	if (spans_bytes > 0) {
		std::memcpy(&out.skips[off], builder.skips.data(), spans_bytes);
		off += spans_bytes;
	}
	if (index_bytes > 0) {
		std::memcpy(&out.skips[off], builder.object_checkpoint_index.data(), index_bytes);
		off += index_bytes;
	}
	if (checkpoints_bytes > 0) {
		std::memcpy(&out.skips[off], builder.object_checkpoints.data(), checkpoints_bytes);
	}
}

// The view borrows the blob's bytes: any later write to the blob (another SerializeBuilderToBlob
// into it) dangles every view taken before it — re-take the view after each serialize.
template <class STRING>
JsonoView ViewOfBlob(const BasicOwnedJsonoBlob<STRING> &b) {
	return JsonoView(b.slots.data(), b.slots.size(), b.key_heap.data(), b.key_heap.size(), b.string_heap.data(),
	                 b.string_heap.size(), b.skips.data(), b.skips.size(), b.lengths.data(), b.lengths.size(),
	                 b.nums.data(), b.nums.size());
}

// The shred navigators below come in pairs, as ListVector::GetChild / GetChildMutable do: the plain
// name reads a part of a shredded jsono vector, the `Mutable` name writes it. Each pair has one body
// in `detail`, over V = const Vector or Vector.

namespace detail {
template <class V>
V &JsonoShredsStructVector(V &result) {
	auto &layout = StructVector::GetEntries(result)[0];
	return StructVector::GetEntries(layout)[1];
}
} // namespace detail

// The `shreds` STRUCT vector of a shredded jsono vector: layout field [0] -> shreds [1] (after body).
inline const Vector &JsonoShredsStructVector(const Vector &result) {
	return detail::JsonoShredsStructVector(result);
}
inline Vector &JsonoShredsStructVectorMutable(Vector &result) {
	return detail::JsonoShredsStructVector(result);
}

// The `shreds` STRUCT type of a shredded jsono type: layout field [0] -> shreds [1] (after body).
inline const LogicalType &JsonoShredsStructType(const LogicalType &type) {
	auto &layout_type = StructType::GetChildTypes(type)[0].second;
	return StructType::GetChildTypes(layout_type)[1].second;
}

// `shreds` struct field names of a shredded jsono type, by field index — shared by every
// accessor below so recognition (MatchJsonoLayoutField) and reads agree on which field is the
// marker, which are spill columns and which are shreds regardless of their position: a set-op merge
// of a narrow and a wide shred set (CombineStructTypes) appends the wide branch's unique fields —
// including a second spill column — at the END, past the narrow branch's shreds, so the reserved
// fields are not always contiguous (see MatchJsonoLayoutField for the full merge shape).
inline const child_list_t<LogicalType> &JsonoShredsStructFields(const LogicalType &type) {
	return StructType::GetChildTypes(JsonoShredsStructType(type));
}

// The spill column count of a shredded jsono vector's type: every `$jsono$spill$<n>` field by name,
// wherever it sits (see JsonoSpillColumnsOf; a merged type may carry fewer than its shred count
// needs).
inline idx_t JsonoSpillColumnsOf(const Vector &result) {
	auto &fields = JsonoShredsStructFields(result.GetType());
	idx_t columns = 0;
	for (auto &field : fields) {
		if (JsonoIsShredSpillName(field.first.GetIdentifierName())) {
			columns++;
		}
	}
	return columns;
}

namespace detail {
template <class V>
V &JsonoShredVector(V &result, idx_t shred_index) {
	auto &entries = StructVector::GetEntries(JsonoShredsStructVector(result));
	auto &fields = JsonoShredsStructFields(result.GetType());
	idx_t seen = 0;
	for (idx_t i = 0; i < fields.size(); i++) {
		if (fields[i].first.GetIdentifierName() == JsonoShredSetName() ||
		    JsonoIsShredSpillName(fields[i].first.GetIdentifierName())) {
			continue;
		}
		if (seen == shred_index) {
			return entries[i];
		}
		seen++;
	}
	throw InternalException("JsonoShredVector: shred index %llu out of range", shred_index);
}
} // namespace detail

// Shred `shred_index` (0-based over the shred set, in struct field order) of a shredded jsono
// vector: every `shreds` field that is neither the marker nor a spill column, in the order they
// appear in the struct. A scalar shred is its bare typed lane, an array shred its LIST — the field
// itself either way. `shred_index` must be below the shred count.
inline const Vector &JsonoShredVector(const Vector &result, idx_t shred_index) {
	return detail::JsonoShredVector(result, shred_index);
}
inline Vector &JsonoShredVectorMutable(Vector &result, idx_t shred_index) {
	return detail::JsonoShredVector(result, shred_index);
}

namespace detail {
template <class V>
V &JsonoShredFieldVector(V &result, idx_t field_index) {
	auto &entries = StructVector::GetEntries(JsonoShredsStructVector(result));
	// Loud, not asserted: the index comes from JsonoFindShredsFieldIndex, which answers
	// DConstants::INVALID_INDEX when the name is absent. That is unreachable while encode and decode
	// stay inverse, but a release build with the check compiled out would read a wild pointer instead
	// of naming the broken invariant, and this runs once per chunk, not per row.
	if (field_index >= entries.size()) {
		throw InternalException("JsonoShredFieldVector: shreds field index %llu out of range (%llu fields)",
		                        (unsigned long long)field_index, (unsigned long long)entries.size());
	}
	return entries[field_index];
}
} // namespace detail

// The `shreds` field at `field_index`, for a caller that resolved the index BY NAME once
// (JsonoFindShredsFieldIndex) and reuses it across chunks. The scanning accessors around it re-read
// the field names on every call, which is quadratic once a wide shred set is touched lane by lane.
inline const Vector &JsonoShredFieldVector(const Vector &result, idx_t field_index) {
	return detail::JsonoShredFieldVector(result, field_index);
}
inline Vector &JsonoShredFieldVectorMutable(Vector &result, idx_t field_index) {
	return detail::JsonoShredFieldVector(result, field_index);
}

namespace detail {
template <class V>
V &JsonoShredSetVector(V &result) {
	auto &entries = StructVector::GetEntries(JsonoShredsStructVector(result));
	auto &fields = JsonoShredsStructFields(result.GetType());
	for (idx_t i = 0; i < fields.size(); i++) {
		if (fields[i].first.GetIdentifierName() == JsonoShredSetName()) {
			return entries[i];
		}
	}
	throw InternalException("JsonoShredSetVector: no marker field in shreds struct");
}
} // namespace detail

// The shred-set marker vector (BIGINT) of a shredded jsono vector: the `shreds` field named
// `$jsono$set`.
inline const Vector &JsonoShredSetVector(const Vector &result) {
	return detail::JsonoShredSetVector(result);
}
inline Vector &JsonoShredSetVectorMutable(Vector &result) {
	return detail::JsonoShredSetVector(result);
}

namespace detail {
template <class V>
V &JsonoShredSpillVector(V &result, idx_t column) {
	auto &entries = StructVector::GetEntries(JsonoShredsStructVector(result));
	auto &fields = JsonoShredsStructFields(result.GetType());
	auto name = JsonoShredSpillName(column);
	for (idx_t i = 0; i < fields.size(); i++) {
		if (fields[i].first.GetIdentifierName() == name) {
			return entries[i];
		}
	}
	throw InternalException("JsonoShredSpillVector: no spill column %llu in shreds struct", column);
}
} // namespace detail

// Spill bitmap column `column` (its canonical column NUMBER, not its struct position) of a
// shredded jsono vector: the `shreds` field named `$jsono$spill$<column>`.
inline const Vector &JsonoShredSpillVector(const Vector &result, idx_t column) {
	return detail::JsonoShredSpillVector(result, column);
}
inline Vector &JsonoShredSpillVectorMutable(Vector &result, idx_t column) {
	return detail::JsonoShredSpillVector(result, column);
}

// Whether a row's `$jsono$set` marker names the shred set whose layout hash is `layout_hash`, clean or
// dirty. Only then do the row's spill bits number its lanes by this set's ranks.
inline bool JsonoMarkerNamesSet(int64_t marker, uint64_t layout_hash) {
	return uint64_t(marker) == layout_hash || uint64_t(marker) == (layout_hash ^ JSONO_DIRTY_HASH_FLIP);
}

// Whether the spill bit of canonical rank `rank` is set in `mask`, the row's word of spill column
// `rank / JSONO_SPILL_BITS`.
inline bool JsonoSpillBitSet(int64_t mask, idx_t rank) {
	return (uint64_t(mask) >> (rank % JSONO_SPILL_BITS)) & 1;
}

// Whether `mask`, a row's word of spill column `column`, is in the domain of a set of `shred_count`
// lanes: non-negative, with no bit at or above the lanes the column numbers. A word out of it marks a
// hand-built row, whose bits number nothing.
inline bool JsonoSpillWordInDomain(int64_t mask, idx_t column, idx_t shred_count) {
	auto first = column * JSONO_SPILL_BITS;
	auto word_bits = first < shred_count ? MinValue<idx_t>(JSONO_SPILL_BITS, shred_count - first) : 0;
	return mask >= 0 && (uint64_t(mask) >> word_bits) == 0;
}

// Read-side handle over a shredded input's marker + spill columns. A row's spill bits number the
// input set's lanes only when its marker names that set, clean or dirty (a by-name cast copies masks
// across shred sets in foreign numbering), and every spill word is in the set's domain (a word out of
// it marks a hand-built row). A marker or spill column that is not BIGINT (a value round trip can
// re-parse them wider) leaves no row's bits trusted.
class JsonoSpillReader {
public:
	void Init(const Vector &input, idx_t shred_count_p) {
		shred_count = shred_count_p;
		layout_hash = JsonoLayoutHashOf(input.GetType());
		auto &set_vec = JsonoShredSetVector(input);
		auto spill_columns = JsonoSpillColumnsOf(input);
		vector<const Vector *> spill_vecs;
		bool readable = set_vec.GetType().id() == LogicalTypeId::BIGINT;
		for (idx_t column = 0; column < spill_columns; column++) {
			spill_vecs.push_back(&JsonoShredSpillVector(input, column));
			readable = readable && spill_vecs.back()->GetType().id() == LogicalTypeId::BIGINT;
		}
		spill_fmt.clear();
		if (!readable) {
			return;
		}
		set_vec.ToUnifiedFormat(set_fmt);
		spill_fmt.resize(spill_columns);
		for (idx_t column = 0; column < spill_columns; column++) {
			spill_vecs[column]->ToUnifiedFormat(spill_fmt[column]);
		}
		markers = UnifiedVectorFormat::GetData<int64_t>(set_fmt);
	}

	// Whether `row`'s spill bits number the input set's lanes.
	bool RowBitsTrusted(idx_t row) const {
		if (!markers) {
			return false;
		}
		auto idx = set_fmt.sel->get_index(row);
		if (!set_fmt.validity.RowIsValid(idx) || !JsonoMarkerNamesSet(markers[idx], layout_hash)) {
			return false;
		}
		for (idx_t column = 0; column < spill_fmt.size(); column++) {
			auto word_idx = spill_fmt[column].sel->get_index(row);
			if (spill_fmt[column].validity.RowIsValid(word_idx) &&
			    !JsonoSpillWordInDomain(UnifiedVectorFormat::GetData<int64_t>(spill_fmt[column])[word_idx], column,
			                            shred_count)) {
				return false;
			}
		}
		return true;
	}

	// Whether the input carries the spill column of canonical rank `rank`: a UNION across the 63-lane
	// boundary can leave a set one column short.
	bool Covers(idx_t rank) const {
		return rank / JSONO_SPILL_BITS < spill_fmt.size();
	}

	// The spill bit of canonical rank `rank` on `row`; a NULL word sets none. Requires Covers(rank).
	bool Bit(idx_t row, idx_t rank) const {
		auto &fmt = spill_fmt[rank / JSONO_SPILL_BITS];
		auto idx = fmt.sel->get_index(row);
		return fmt.validity.RowIsValid(idx) && JsonoSpillBitSet(UnifiedVectorFormat::GetData<int64_t>(fmt)[idx], rank);
	}

private:
	idx_t shred_count = 0;
	uint64_t layout_hash = 0;
	UnifiedVectorFormat set_fmt;
	const int64_t *markers = nullptr;
	vector<UnifiedVectorFormat> spill_fmt;
};

// Write-side handle over a shredded result's marker + spill columns: the two-valued clean/dirty
// stamp discipline every shred writer follows, plus the per-row mask scratch. A clean row (all-zero
// masks) stamps the clean hash with every spill column NULL; a dirty row the flipped hash with
// every column's mask word (zeroes allowed per column).
struct JsonoSpillStamp {
	int64_t *set_data = nullptr;
	std::vector<Vector *> spill_columns;
	uint64_t layout_hash = 0;
	std::vector<uint64_t> row_masks; // scratch, reset per row via ResetRow

	void Init(Vector &result) {
		layout_hash = JsonoLayoutHashOf(result.GetType());
		auto &set_vec = JsonoShredSetVectorMutable(result);
		set_vec.SetVectorType(VectorType::FLAT_VECTOR);
		set_data = FlatVector::GetDataMutable<int64_t>(set_vec);
		auto columns = JsonoSpillColumnsOf(result);
		spill_columns.clear();
		for (idx_t column = 0; column < columns; column++) {
			spill_columns.push_back(&JsonoShredSpillVectorMutable(result, column));
			spill_columns.back()->SetVectorType(VectorType::FLAT_VECTOR);
		}
		row_masks.assign(columns, 0);
	}

	void ResetRow() {
		std::fill(row_masks.begin(), row_masks.end(), 0);
	}

	// Set the spill bit of canonical rank `rank` in the row scratch. Ranks beyond the type's
	// columns cannot happen for writer-built types (they always carry ⌈N/63⌉ columns).
	void SetBit(idx_t rank) {
		row_masks[rank / JSONO_SPILL_BITS] |= uint64_t(1) << (rank % JSONO_SPILL_BITS);
	}

	void StampRow(idx_t row) {
		bool dirty = false;
		for (auto mask : row_masks) {
			dirty |= mask != 0;
		}
		if (!dirty) {
			set_data[row] = int64_t(layout_hash);
			for (auto *column : spill_columns) {
				FlatVector::SetNull(*column, row, true);
			}
			return;
		}
		set_data[row] = int64_t(layout_hash ^ JSONO_DIRTY_HASH_FLIP);
		for (idx_t column = 0; column < spill_columns.size(); column++) {
			FlatVector::ValidityMutable(*spill_columns[column]).SetValid(row);
			FlatVector::GetDataMutable<int64_t>(*spill_columns[column])[row] = int64_t(row_masks[column]);
		}
	}
};

// Fill the clean shred-set marker (= the layout hash) AND NULL spill columns on every row: for a
// producer that by construction never diverts a present scalar into the residual — e.g. type-driven
// auto-shred, where each shred's type IS its source field's type, so a present value always fits
// and a NULL is only an absent field, never a residual diversion. The marker is part of the struct,
// so this also keeps such a value structurally equal (under `=`) to one the text/struct path built
// with the same data and the same shred set. Callers null the marker per row on SQL-NULL rows via
// JsonoSetRowMarkerNull.
inline void JsonoFillShredMarker(Vector &result, idx_t count) {
	auto &layout_type = StructType::GetChildTypes(result.GetType())[0].second;
	auto &fields = StructType::GetChildTypes(layout_type);
	if (fields.size() < 2 || fields[1].first.GetIdentifierName() != JsonoShredsName()) {
		return;
	}
	JsonoSpillStamp stamp;
	stamp.Init(result);
	for (idx_t row = 0; row < count; row++) {
		stamp.StampRow(row);
	}
}

// Null the whole `shreds` subtree for a SQL-NULL result row: the `shreds` struct itself, the
// shred-set marker, the spill bitmap, and every shred field. DuckDB's struct Verify requires every
// child of a NULL struct to be NULL too — JsonoBodyWriter's SetRowNull nulls result/layout/body, so
// the layout's other child (`shreds`) must be nulled here.
inline void JsonoSetRowMarkerNull(Vector &result, idx_t row) {
	auto &shreds = JsonoShredsStructVectorMutable(result);
	FlatVector::SetNull(shreds, row, true);
	auto &shred_fields = StructVector::GetEntries(shreds);
	for (auto &field : shred_fields) {
		FlatVector::SetNull(field, row, true);
	}
}

// Write-side handle over a jsono result vector's six body blob children, flattening the nested
// struct chain (result -> layout -> body -> blobs) once so per-row writes are flat data stores.
// Mirrors InitJsonoVectorData's navigation on the write side; the rest of the writer is
// layout-agnostic. The validity masks of all nine levels are cached at Init so a NULL row is
// nine direct mask stores instead of FlatVector::SetNull's per-row recursion through
// StructVector::GetEntries (which dominated extract scenarios with many absent-path rows).
struct JsonoBodyWriter {
	static constexpr idx_t NULL_MASK_COUNT = BODY_BLOB_COUNT + 3;

	Vector *result = nullptr;
	Vector *vec[BODY_BLOB_COUNT] = {nullptr};
	string_t *data[BODY_BLOB_COUNT] = {nullptr};
	ValidityMask *null_masks[NULL_MASK_COUNT] = {nullptr};

	void Init(Vector &result_p) {
		result = &result_p;
		result_p.SetVectorType(VectorType::FLAT_VECTOR);
		auto levels = JsonoBodyLevelsOf(result_p);
		null_masks[0] = &FlatVector::ValidityMutable(result_p);
		null_masks[1] = &FlatVector::ValidityMutable(levels.layout);
		null_masks[2] = &FlatVector::ValidityMutable(levels.body);
		auto &blobs = StructVector::GetEntries(levels.body);
		for (idx_t i = 0; i < BODY_BLOB_COUNT; i++) {
			blobs[i].SetVectorType(VectorType::FLAT_VECTOR);
			vec[i] = &blobs[i];
			data[i] = FlatVector::GetDataMutable<string_t>(blobs[i]);
			null_masks[3 + i] = &FlatVector::ValidityMutable(blobs[i]);
		}
	}

	Vector &Slots() {
		return *vec[BODY_SLOTS];
	}
	Vector &KeyHeap() {
		return *vec[BODY_KEY_HEAP];
	}
	Vector &StringHeap() {
		return *vec[BODY_STRING_HEAP];
	}
	Vector &Skips() {
		return *vec[BODY_SKIPS];
	}
	Vector &Lengths() {
		return *vec[BODY_LENGTHS];
	}
	Vector &Nums() {
		return *vec[BODY_NUMS];
	}

	void WriteRow(idx_t row, const JsonoBuilder &builder, const std::string *manifest = nullptr) {
		WriteRowWithKeyHeap(row, builder, WriteBlobInto(KeyHeap(), builder.key_heap.data(), builder.key_heap.size()),
		                    manifest);
	}

	// A row whose key heap is already in the result: a STRUCT's field names, shared by every row.
	void WriteRowWithKeyHeap(idx_t row, const JsonoBuilder &builder, string_t key_heap,
	                         const std::string *manifest = nullptr) {
		data[BODY_SLOTS][row] = WriteJsonoBlobInto(Slots(), builder);
		data[BODY_KEY_HEAP][row] = key_heap;
		data[BODY_STRING_HEAP][row] =
		    WriteBlobInto(StringHeap(), builder.string_heap.data(), builder.string_heap.size());
		data[BODY_SKIPS][row] = WriteSkipsBlobInto(Skips(), builder, manifest);
		data[BODY_LENGTHS][row] = WriteLengthsBlobInto(Lengths(), builder);
		data[BODY_NUMS][row] = WriteNumsBlobInto(Nums(), builder);
	}

	// Write a row's six body blobs from bytes already encoded, in BODY_* order.
	void WriteRowBytes(idx_t row, const nonstd::string_view (&blobs)[BODY_BLOB_COUNT]) {
		for (idx_t i = 0; i < BODY_BLOB_COUNT; i++) {
			data[i][row] = WriteBlobInto(*vec[i], blobs[i].data(), blobs[i].size());
		}
	}

	// Write an owned blob unchanged but for its skips blob: a manifest the caller rebuilt, or its own.
	template <class STRING>
	void WriteRowBlob(idx_t row, const BasicOwnedJsonoBlob<STRING> &blob, nonstd::string_view skips) {
		auto view = [](const STRING &bytes) {
			return nonstd::string_view(bytes.data(), bytes.size());
		};
		WriteRowBytes(row, {view(blob.slots), view(blob.key_heap), view(blob.string_heap), skips, view(blob.lengths),
		                    view(blob.nums)});
	}

	// Null a jsono row: all nine levels (result, layout, body, six blobs), matching what
	// FlatVector::SetNull's struct recursion would set — the top-level NULL is what makes the
	// row read back as SQL NULL, and the children must be null too so downstream consumers
	// never read undefined string_t data. A shredded result's shred columns are nulled by the
	// caller (they are written per-row anyway).
	void SetRowNull(idx_t row) {
		for (idx_t i = 0; i < NULL_MASK_COUNT; i++) {
			null_masks[i]->SetInvalid(row);
		}
	}
};

// Whether a row that jsono cannot store becomes NULL: try_jsono sets null_on_error; TRY_CAST signals tolerance via a
// non-null error_message slot instead.
bool JsonoRowErrorBecomesNull(bool null_on_error, CastParameters *parameters);

// Called from the handler of an InvalidInputException that writing a row threw — a writer limit (nesting depth,
// key/string size) or a value jsono cannot store. A tolerant caller gets the row NULL; the strict forms rethrow the
// exception being handled.
void HandleJsonoEmitError(const InvalidInputException &ex, JsonoBodyWriter &writer, idx_t row, bool null_on_error,
                          CastParameters *parameters);

// LIST result-vector helpers shared by the producers that emit LIST columns (jsono_entries and the
// array shred writer): grow the child capacity, finalize a row's list entry, and null a list row.
inline void EnsureListCapacity(Vector &result, idx_t needed) {
	if (needed <= ListVector::GetListCapacity(result)) {
		return;
	}
	auto next = std::max<idx_t>(needed, std::max<idx_t>(ListVector::GetListCapacity(result) * 2, 1));
	ListVector::Reserve(result, next);
}

inline void FinishListRow(Vector &result, idx_t row, idx_t start_offset, idx_t length) {
	FlatVector::GetDataMutable<list_entry_t>(result)[row] = {start_offset, length};
	ListVector::SetListSize(result, start_offset + length);
}

inline void SetListRowNull(Vector &result, idx_t row) {
	FlatVector::SetNull(result, row, true);
	FlatVector::GetDataMutable<list_entry_t>(result)[row] = {0, 0};
}

} // namespace jsono
} // namespace duckdb
