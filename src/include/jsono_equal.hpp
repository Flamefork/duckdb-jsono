#pragma once

#include "jsono_copy.hpp"
#include "jsono_number.hpp"
#include "jsono_reader.hpp"
#include "jsono_scalar_write.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/vector/unified_vector_format.hpp"

#include <cstring>

namespace duckdb {
namespace jsono {

// Value equality over canonical JSONO, shared by jsono_diff (what changed) and jsono_drop_values (which
// members match the list): one definition of "equal by type and text".

// Every number encoding but VAL_EXT/DOUBLE is a function of the number's text (1 INT60, 1.0 DEC60 and 1e0 NUMBER-text
// carry distinct slot words, and stay unequal), so equal slot words and payloads are equal text. A double has no source
// text: its text is EmitDouble's, the shortest that reads back to the same bits and keeps the sign of zero. So two
// doubles are equal exactly when their bits are, and a double is equal to a number of another encoding when that
// number's text is the double's. The parser stores a text as a DEC60 only when the DEC60 writes it back byte for byte,
// and as NUMBER text as it is, so the record of the double's text (EmitDoubleAsText, the jsono_diff element key) equals
// another number's record exactly when the texts are equal, which ScalarEqual and the DOUBLE lane candidates check.
inline bool IsDoubleSlot(uint64_t slot) {
	return slot == MakeExtSlot(ext_subtype::DOUBLE);
}

inline double DoubleOfBits(uint64_t bits) {
	double value;
	std::memcpy(&value, &bits, sizeof(value));
	return value;
}

// The double that a DEC60 or a raw number text reads as: the only double whose text the number can be, since
// EmitDouble's text reads back to its double. False for every other scalar (an integer's text is never a double's:
// EmitDouble always writes a point or an exponent) and for a number text that reads as no finite double (`1e400`).
inline bool NumberAsDouble(const JsonoScalar &scalar, double &out) {
	switch (scalar.kind) {
	case JsonoScalarKind::Dec60:
		out = Dec60ToDouble(scalar.dec_negative, scalar.dec_mantissa, scalar.dec_scale);
		return true;
	case JsonoScalarKind::NumberText:
		return ParseDoubleText(scalar.text, out);
	default:
		return false;
	}
}

// Whether the text of `number`, a DEC60 or a raw number text, is the text of `value`. Rendering allocates, so callers
// ask only once the number reads as `value` (NumberAsDouble): `2.50` reads as 2.5 but is not its text.
inline bool NumberHasTextOf(const JsonoScalar &number, double value, ConvertedJSONHolder &holder) {
	if (number.kind == JsonoScalarKind::NumberText) {
		return IsEmitDoubleText(value, holder, number.text);
	}
	std::string text;
	AppendDec60Text(text, number.dec_negative, number.dec_mantissa, number.dec_scale);
	return IsEmitDoubleText(value, holder, text);
}

// The double equal by text to `scalar`, for a DOUBLE lane, which holds doubles; `out` is unspecified on false.
inline bool DoubleEqualTo(const JsonoScalar &scalar, ConvertedJSONHolder &holder, double &out) {
	return NumberAsDouble(scalar, out) && NumberHasTextOf(scalar, out, holder);
}

// `other_slot` is the slot at `oc`: any value but a double.
inline bool DoubleEqualsOther(double value, const JsonoView &ov, const JsonoCursor &oc, uint64_t other_slot,
                              ConvertedJSONHolder &holder) {
	JsonoCursor cursor = oc;
	ScalarDecodeSink other;
	double candidate;
	return DecodeScalarSlot(ov, other_slot, cursor, other) && NumberAsDouble(other.scalar, candidate) &&
	       SameDoubleBits(candidate, value) && NumberHasTextOf(other.scalar, value, holder);
}

// The caller guarantees `cur` is a scalar; `prev` may be any value. Slot words are shape-constant in the v4 format (the
// value lives in the streams), so equal slot words mean equal tag/ext-subtype — and a container's slot word (carrying a
// container id/child count) never equals a scalar's, so this also rejects a type change to a scalar.
inline bool ScalarEqual(const JsonoView &pv, const JsonoCursor &pc, const JsonoView &cv, const JsonoCursor &cc,
                        ConvertedJSONHolder &holder) {
	auto cur_slot = cv.SlotAt(cc.pos);
	auto prev_slot = pv.SlotAt(pc.pos);
	if (prev_slot != cur_slot) {
		if (IsDoubleSlot(cur_slot)) {
			return DoubleEqualsOther(DoubleOfBits(cv.NumAt(cc.num_cursor)), pv, pc, prev_slot, holder);
		}
		if (IsDoubleSlot(prev_slot)) {
			return DoubleEqualsOther(DoubleOfBits(pv.NumAt(pc.num_cursor)), cv, cc, cur_slot, holder);
		}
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

// A scalar leaf of an equality key (EmitValueWithScalars): a double goes in as the stored form of its text, every other
// scalar verbatim, so two values have equal keys exactly when ValueEqual holds.
struct EqualityKeyScalar {
	ConvertedJSONHolder &holder;

	void operator()(const JsonoView &view, JsonoCursor &cursor, JsonoBuilder &builder) const {
		auto scalar = ReadRawScalar(view, cursor);
		if (IsDoubleSlot(scalar.slot)) {
			EmitDoubleAsText(DoubleOfBits(scalar.num), holder, builder);
			return;
		}
		EmitRawScalar(scalar, builder);
	}
};

// Structural equality of two canonical JSONO values at `pc`/`cc`, advancing both cursors past the
// value on the equal path (a difference returns early and leaves the cursors mid-value — the caller
// then bails, so the drift is moot). Both inputs are canonical (sorted keys), so logical equality is
// structural equality: equal container tags, scalars equal by ScalarEqual (by type and text), equal key
// sequences, and recursively equal children. This is the allocation-free equivalent of comparing two
// jsono_diff ElementKeys: re-emitting a value into a fresh builder with EqualityKeyScalar leaves and
// concatenating its streams produces byte-identical output for two values iff they are equal, so the
// direct walk decides the same equivalence without the per-element re-emit + heap concat.
inline bool ValueEqualAdvance(const JsonoView &pv, JsonoCursor &pc, const JsonoView &cv, JsonoCursor &cc, size_t depth,
                              ConvertedJSONHolder &holder) {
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
			if (!ValueEqualAdvance(pv, pc, cv, cc, depth + 1, holder)) {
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
			if (!ValueEqualAdvance(pv, pc, cv, cc, depth + 1, holder)) {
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
	if (!ScalarEqual(pv, pc, cv, cc, holder)) {
		return false;
	}
	TrySkipScalarFromSlot(pv, prev_slot, pc);
	TrySkipScalarFromSlot(cv, cur_slot, cc);
	return true;
}

inline bool ValueEqual(const JsonoView &pv, const JsonoCursor &pc, const JsonoView &cv, const JsonoCursor &cc,
                       size_t depth, ConvertedJSONHolder &holder) {
	JsonoCursor a = pc;
	JsonoCursor b = cc;
	return ValueEqualAdvance(pv, a, cv, b, depth, holder);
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
		return SameDoubleBits(UnifiedVectorFormat::GetData<double>(pf)[pi],
		                      UnifiedVectorFormat::GetData<double>(cf)[ci]);
	}
	case JsonoScalarPrimitive::Boolean:
		return UnifiedVectorFormat::GetData<bool>(pf)[pi] == UnifiedVectorFormat::GetData<bool>(cf)[ci];
	}
	return false;
}

} // namespace jsono
} // namespace duckdb
