#pragma once

#include "jsono_copy.hpp"
#include "jsono_reader.hpp"
#include "jsono_scalar_write.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/vector/unified_vector_format.hpp"

#include <cstring>

namespace duckdb {
namespace jsono {

// Value equality over canonical JSONO, shared by jsono_diff (what changed) and jsono_drop_values (which
// members match the list): one definition of "equal by type and text".

// Canonical scalar equality. The caller guarantees `cur` is a scalar; `prev` may be any value. Slot
// words are shape-constant in the v4 format (the value lives in the streams), so equal slot words
// mean equal tag/ext-subtype — and a container's slot word (carrying a container id/child count)
// never equals a scalar's, so this also rejects a type change to a scalar. The stream payload is then
// compared per the scalar's storage kind. Number representation is part of identity (1 INT60, 1.0
// DEC60 and 1e0 NUMBER-text carry distinct slot words), so this reports them unequal — by design.
inline bool ScalarEqual(const JsonoView &pv, const JsonoCursor &pc, const JsonoView &cv, const JsonoCursor &cc) {
	auto cur_slot = cv.SlotAt(cc.pos);
	auto prev_slot = pv.SlotAt(pc.pos);
	if (prev_slot != cur_slot) {
		return false;
	}
	switch (ClassifyRawScalarSlot(cur_slot)) {
	case RawScalarValueKind::Literal:
		return true;
	case RawScalarValueKind::Number:
		return pv.NumAt(pc.num_cursor) == cv.NumAt(cc.num_cursor);
	case RawScalarValueKind::LengthHeap: {
		auto prev_len = pv.LengthAt(pc.length_cursor);
		auto cur_len = cv.LengthAt(cc.length_cursor);
		if (prev_len != cur_len) {
			return false;
		}
		return pv.StringAt(pc.string_cursor, prev_len) == cv.StringAt(cc.string_cursor, cur_len);
	}
	}
	return false;
}

// Structural equality of two canonical JSONO values at `pc`/`cc`, advancing both cursors past the
// value on the equal path (a difference returns early and leaves the cursors mid-value — the caller
// then bails, so the drift is moot). Both inputs are canonical (sorted keys), so logical equality is
// structural equality: equal slot tags, equal scalar payloads (the same slot-word identity as
// ScalarEqual — 1 INT60, 1.0 DEC60 and 1e0 NUMBER-text stay distinct), equal key sequences, and
// recursively equal children. This is the allocation-free equivalent of comparing two canonical
// ElementKeys: re-emitting a value into a fresh builder and concatenating its streams produces
// byte-identical output for two values iff they are structurally equal, so the direct walk decides
// the same equivalence without the per-element re-emit + heap concat.
inline bool ValueEqualAdvance(const JsonoView &pv, JsonoCursor &pc, const JsonoView &cv, JsonoCursor &cc,
                              size_t depth) {
	if (depth > JSONO_MAX_NESTING_DEPTH) {
		throw InvalidInputException("JSONO nesting depth exceeds maximum of %llu",
		                            (unsigned long long)JSONO_MAX_NESTING_DEPTH);
	}
	auto prev_slot = pv.SlotAt(pc.pos);
	auto cur_slot = cv.SlotAt(cc.pos);
	auto cur_tag = SlotTag(cur_slot);
	if (cur_tag == tag::OBJ_START) {
		if (SlotTag(prev_slot) != tag::OBJ_START) {
			return false;
		}
		auto prev_layout = ReadObjectLayout(pv, pc.pos);
		auto cur_layout = ReadObjectLayout(cv, cc.pos);
		if (prev_layout.key_count != cur_layout.key_count) {
			return false;
		}
		for (size_t i = 0; i < cur_layout.key_count; i++) {
			auto prev_key_slot = pv.SlotAt(prev_layout.key_start + i);
			auto cur_key_slot = cv.SlotAt(cur_layout.key_start + i);
			if (SlotTag(prev_key_slot) != tag::KEY || SlotTag(cur_key_slot) != tag::KEY) {
				throw InvalidInputException("malformed JSONO: object key slot expected");
			}
			if (pv.KeyAt(SlotPayload(prev_key_slot)) != cv.KeyAt(SlotPayload(cur_key_slot))) {
				return false;
			}
		}
		pc.pos = prev_layout.value_start;
		cc.pos = cur_layout.value_start;
		for (size_t i = 0; i < cur_layout.key_count; i++) {
			if (!ValueEqualAdvance(pv, pc, cv, cc, depth + 1)) {
				return false;
			}
		}
		pc.pos++; // OBJ_END
		cc.pos++;
		return true;
	}
	if (cur_tag == tag::ARR_START) {
		if (SlotTag(prev_slot) != tag::ARR_START) {
			return false;
		}
		auto prev_end = ReadArrayEndPos(pv, pc.pos);
		auto cur_end = ReadArrayEndPos(cv, cc.pos);
		pc.pos++;
		cc.pos++;
		while (pc.pos < prev_end && cc.pos < cur_end) {
			if (!ValueEqualAdvance(pv, pc, cv, cc, depth + 1)) {
				return false;
			}
		}
		if (pc.pos != prev_end || cc.pos != cur_end) {
			return false; // element-count mismatch
		}
		pc.pos = prev_end + 1; // ARR_END
		cc.pos = cur_end + 1;
		return true;
	}
	// A cur scalar: ScalarEqual rejects a prev container by its slot word.
	if (!ScalarEqual(pv, pc, cv, cc)) {
		return false;
	}
	TrySkipScalarFromSlot(pv, prev_slot, pc);
	TrySkipScalarFromSlot(cv, cur_slot, cc);
	return true;
}

inline bool ValueEqual(const JsonoView &pv, const JsonoCursor &pc, const JsonoView &cv, const JsonoCursor &cc,
                       size_t depth) {
	JsonoCursor a = pc;
	JsonoCursor b = cc;
	return ValueEqualAdvance(pv, a, cv, b, depth);
}

// Typed equality of one lane cell pair. Doubles compare bitwise: the reconstruct oracle emits the
// lane's raw bits and the plain diff compares num-stream words, so -0.0 != 0.0 there too.
inline bool LaneValueEqual(JsonoScalarPrimitive prim, const UnifiedVectorFormat &pf, idx_t pi,
                           const UnifiedVectorFormat &cf, idx_t ci) {
	switch (prim) {
	case JsonoScalarPrimitive::Varchar:
		return UnifiedVectorFormat::GetData<string_t>(pf)[pi] == UnifiedVectorFormat::GetData<string_t>(cf)[ci];
	case JsonoScalarPrimitive::Bigint:
		return UnifiedVectorFormat::GetData<int64_t>(pf)[pi] == UnifiedVectorFormat::GetData<int64_t>(cf)[ci];
	case JsonoScalarPrimitive::Ubigint:
		return UnifiedVectorFormat::GetData<uint64_t>(pf)[pi] == UnifiedVectorFormat::GetData<uint64_t>(cf)[ci];
	case JsonoScalarPrimitive::Double: {
		auto a = UnifiedVectorFormat::GetData<double>(pf)[pi];
		auto b = UnifiedVectorFormat::GetData<double>(cf)[ci];
		return std::memcmp(&a, &b, sizeof(double)) == 0;
	}
	case JsonoScalarPrimitive::Boolean:
		return UnifiedVectorFormat::GetData<bool>(pf)[pi] == UnifiedVectorFormat::GetData<bool>(cf)[ci];
	}
	return false;
}

} // namespace jsono
} // namespace duckdb
