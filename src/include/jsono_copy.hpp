#pragma once

#include "jsono_reader.hpp"
#include "jsono_writer.hpp"

namespace duckdb {

// How a raw scalar slot's value bytes are encoded, derived from the slot tag and the
// EXT subtype. The three outcomes drive both the verbatim builder copy and the
// standalone-blob store: a num word, a length+heap pair, or nothing (literal). The two
// throws are the fail-loud guard against forged/corrupt raw slots — they must NOT be
// dropped (unlike the trusted LWWScalarValue accessors which skip validation).
enum class RawScalarValueKind { Number, LengthHeap, Literal };

JSONO_ALWAYS_INLINE RawScalarValueKind ClassifyRawScalarSlot(uint64_t slot) {
	switch (jsono::SlotTag(slot)) {
	case jsono::tag::VAL_STR_HEAP:
		return RawScalarValueKind::LengthHeap;
	case jsono::tag::VAL_EXT: {
		auto subtype = jsono::ExtSubtype(slot);
		if (subtype == jsono::ext_subtype::NUMBER) {
			return RawScalarValueKind::LengthHeap;
		}
		if (subtype >= jsono::ext_subtype::COUNT) {
			throw InvalidInputException("malformed JSONO: unknown VAL_EXT subtype");
		}
		return RawScalarValueKind::Number;
	}
	case jsono::tag::VAL_INT60:
	case jsono::tag::VAL_DEC60:
		return RawScalarValueKind::Number;
	case jsono::tag::VAL_TRUE:
	case jsono::tag::VAL_FALSE:
	case jsono::tag::VAL_NULL:
		return RawScalarValueKind::Literal;
	default:
		throw InvalidInputException("malformed JSONO: non-value slot in value position");
	}
}

// A raw scalar slot with its stream entries: the num word or the heap bytes, per its kind.
struct RawScalar {
	uint64_t slot;
	RawScalarValueKind kind;
	uint64_t num = 0;
	nonstd::string_view text;
};

// Reads the scalar at `cursor` and advances the cursor past it; the text points into the view. Caller must
// have excluded container slots.
JSONO_ALWAYS_INLINE RawScalar ReadRawScalar(const jsono::JsonoView &view, jsono::JsonoCursor &cursor) {
	RawScalar scalar {view.SlotAt(cursor.pos), RawScalarValueKind::Literal};
	scalar.kind = ClassifyRawScalarSlot(scalar.slot);
	switch (scalar.kind) {
	case RawScalarValueKind::LengthHeap: {
		auto len = view.LengthAt(cursor.length_cursor);
		scalar.text = view.StringAt(cursor.string_cursor, len);
		cursor.string_cursor += len;
		cursor.length_cursor++;
		break;
	}
	case RawScalarValueKind::Number:
		scalar.num = view.NumAt(cursor.num_cursor);
		cursor.num_cursor++;
		break;
	case RawScalarValueKind::Literal:
		break;
	}
	cursor.pos++;
	return scalar;
}

// Writes a scalar read by ReadRawScalar into the builder: its slot and stream entries as they are.
JSONO_ALWAYS_INLINE void EmitRawScalar(const RawScalar &scalar, jsono::JsonoBuilder &builder) {
	builder.slots.push_back(scalar.slot);
	switch (scalar.kind) {
	case RawScalarValueKind::LengthHeap:
		builder.string_heap.insert(builder.string_heap.end(), scalar.text.begin(), scalar.text.end());
		builder.lengths.push_back(uint32_t(scalar.text.size()));
		return;
	case RawScalarValueKind::Number:
		builder.nums.push_back(scalar.num);
		return;
	case RawScalarValueKind::Literal:
		return;
	}
}

// Copy a scalar value at `cursor` byte-for-byte into the builder, advancing the
// cursor. Equivalent to decoding the scalar and re-emitting it, but without
// reconstructing the value: every scalar encoding round-trips to the identical
// slot + stream entries (INT60/DEC60 re-store the same nums word; ext INT64/
// UINT64/DOUBLE re-store the same raw bits; STR_HEAP/NUMBER re-append the same
// heap bytes and length entry), so copying the source slot and stream entries is
// the same result with none of the decode/re-classify work. Caller must have
// excluded container slots. JSONO_ALWAYS_INLINE keeps the scalar leaf folded into
// EmitValueVerbatim — without it the move to header (vague linkage) makes the inliner
// tail-branch instead, regressing the hot merge value loop.
JSONO_ALWAYS_INLINE void EmitScalarVerbatim(const jsono::JsonoView &view, jsono::JsonoCursor &cursor,
                                            jsono::JsonoBuilder &builder) {
	EmitRawScalar(ReadRawScalar(view, cursor), builder);
}

// Copies the value at `cursor` into the builder, containers as they are and each scalar leaf by
// `emit_scalar(view, cursor, builder)`, which advances the cursor past it.
template <class EMIT_SCALAR>
inline void EmitValueWithScalars(const jsono::JsonoView &view, jsono::JsonoCursor &cursor, jsono::JsonoBuilder &builder,
                                 size_t depth, const EMIT_SCALAR &emit_scalar) {
	if (depth > jsono::JSONO_MAX_NESTING_DEPTH) {
		throw InvalidInputException("JSONO nesting depth exceeds maximum of %llu",
		                            (unsigned long long)jsono::JSONO_MAX_NESTING_DEPTH);
	}
	auto slot_tag = jsono::SlotTag(view.SlotAt(cursor.pos));
	if (slot_tag == jsono::tag::OBJ_START) {
		auto layout = ReadObjectLayout(view, cursor.pos);
		builder.EmitObjectStart(layout.key_count);
		for (size_t i = 0; i < layout.key_count; i++) {
			auto key_slot = view.SlotAt(layout.key_start + i);
			if (jsono::SlotTag(key_slot) != jsono::tag::KEY) {
				throw InvalidInputException("malformed JSONO: object key slot expected");
			}
			builder.EmitKeySlot(view.KeyAt(jsono::SlotPayload(key_slot)));
		}
		cursor.pos = layout.value_start;
		for (size_t i = 0; i < layout.key_count; i++) {
			builder.EmitObjectChildStart();
			EmitValueWithScalars(view, cursor, builder, depth + 1, emit_scalar);
		}
		builder.EmitObjectEnd();
		if (cursor.pos >= view.Slots() || jsono::SlotTag(view.SlotAt(cursor.pos)) != jsono::tag::OBJ_END) {
			throw InvalidInputException("malformed JSONO: object value span mismatch");
		}
		cursor.pos++;
		return;
	}
	if (slot_tag == jsono::tag::ARR_START) {
		auto end_pos = ReadArrayEndPos(view, cursor.pos);
		builder.EmitArrayStart();
		cursor.pos++;
		while (cursor.pos < end_pos) {
			EmitValueWithScalars(view, cursor, builder, depth + 1, emit_scalar);
		}
		builder.EmitArrayEnd();
		cursor.pos = end_pos + 1;
		return;
	}
	emit_scalar(view, cursor, builder);
}

struct VerbatimScalar {
	JSONO_ALWAYS_INLINE void operator()(const jsono::JsonoView &view, jsono::JsonoCursor &cursor,
	                                    jsono::JsonoBuilder &builder) const {
		EmitScalarVerbatim(view, cursor, builder);
	}
};

inline void EmitValueVerbatim(const jsono::JsonoView &view, jsono::JsonoCursor &cursor, jsono::JsonoBuilder &builder,
                              size_t depth) {
	EmitValueWithScalars(view, cursor, builder, depth, VerbatimScalar());
}

} // namespace duckdb
