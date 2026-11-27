#pragma once

#include "jsono.hpp"
#include "jsono_path.hpp"
#include "jsono_render.hpp"
#include "jsono_scalar_write.hpp"
#include "jsono_writer.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/operator/cast_operators.hpp"
#include "duckdb/common/types/vector.hpp"

#include "string_view.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace duckdb {
namespace jsono {

// A lane DuckDB converted to another type after the row was written — `read_parquet(union_by_name := true)` over
// files with different lane types, a multi-file read without it, a UNION without the extension optimizer — still
// reads as the value the row wrote: the row's manifest names the written type, and the lane value is converted
// back (docs/adr/0004-retyped-lane-reads-as-written.md, docs/jsono_format.md "Shred manifest").

// The scalar a manifest type names: the lane's own for a scalar lane, the element's for a scalar-array lane.
inline JsonoScalarPrimitive ShredManifestTypePrimitive(nonstd::string_view type) {
	if (type.size() > 2 && type.substr(type.size() - 2) == "[]") {
		type = type.substr(0, type.size() - 2);
	}
	for (auto primitive : {JsonoScalarPrimitive::Varchar, JsonoScalarPrimitive::Bigint, JsonoScalarPrimitive::Ubigint,
	                       JsonoScalarPrimitive::Double, JsonoScalarPrimitive::Boolean}) {
		if (type == JsonoScalarPrimitiveTypeName(primitive)) {
			return primitive;
		}
	}
	throw InvalidInputException("malformed JSONO: shred manifest names a lane type '%s' that is not a shred type",
	                            std::string(type));
}

// The largest magnitude below which a DOUBLE holds every integer exactly: 2^53 itself is also the rounding of 2^53+1.
constexpr double JSONO_DOUBLE_EXACT_INTEGER_BOUND = 9007199254740992.0;

inline bool DoubleHoldsExactInteger(double value) {
	return std::fabs(value) < JSONO_DOUBLE_EXACT_INTEGER_BOUND && std::trunc(value) == value;
}

inline bool TryParseCanonicalSigned(nonstd::string_view text, int64_t &value) {
	if (!TryCast::Operation<string_t, int64_t>(string_t(text.data(), uint32_t(text.size())), value, true)) {
		return false;
	}
	std::string canonical;
	AppendSignedText(value, canonical);
	return canonical == text;
}

inline bool TryParseCanonicalUnsigned(nonstd::string_view text, uint64_t &value) {
	if (!TryCast::Operation<string_t, uint64_t>(string_t(text.data(), uint32_t(text.size())), value, true)) {
		return false;
	}
	std::string canonical;
	AppendUnsignedText(value, canonical);
	return canonical == text;
}

inline JsonoScalar MakeRecoveredInt(int64_t value) {
	JsonoScalar scalar;
	scalar.kind = JsonoScalarKind::Int64;
	scalar.int_value = value;
	return scalar;
}

inline JsonoScalar MakeRecoveredUInt(uint64_t value) {
	JsonoScalar scalar;
	scalar.kind = JsonoScalarKind::UInt64;
	scalar.uint_value = value;
	return scalar;
}

inline JsonoScalar MakeRecoveredBool(bool value) {
	JsonoScalar scalar;
	scalar.kind = JsonoScalarKind::Bool;
	scalar.bool_value = value;
	return scalar;
}

// The value a row wrote as `written`, restored from the lane value DuckDB converted to `carried`: the scalar an honest
// lane of type `written` holds, so it renders and types exactly as the written value did. Returns false when the
// conversion lost the written value — an integer of magnitude 2^53 or more in a DOUBLE, a narrowing such as BIGINT to
// BOOLEAN, a number or BOOLEAN that a VARCHAR lane cannot have come from. The table is docs/jsono_format.md, "Shred
// manifest".
inline bool TryRecoverLaneScalar(JsonoScalarPrimitive written, JsonoScalarPrimitive carried,
                                 const UnifiedVectorFormat &fmt, idx_t idx, JsonoScalar &out) {
	auto value = JsonoScalarFromPrimitiveVector(carried, fmt, idx);
	if (written == carried) {
		out = value;
		return true;
	}
	switch (written) {
	case JsonoScalarPrimitive::Bigint:
		switch (carried) {
		case JsonoScalarPrimitive::Ubigint:
			if (value.uint_value > uint64_t(std::numeric_limits<int64_t>::max())) {
				return false;
			}
			out = MakeRecoveredInt(int64_t(value.uint_value));
			return true;
		case JsonoScalarPrimitive::Double:
			if (!DoubleHoldsExactInteger(value.double_value)) {
				return false;
			}
			out = MakeRecoveredInt(int64_t(value.double_value));
			return true;
		case JsonoScalarPrimitive::Varchar: {
			int64_t parsed;
			if (!TryParseCanonicalSigned(value.text, parsed)) {
				return false;
			}
			out = MakeRecoveredInt(parsed);
			return true;
		}
		default:
			return false;
		}
	case JsonoScalarPrimitive::Ubigint:
		switch (carried) {
		case JsonoScalarPrimitive::Bigint:
			if (value.int_value < 0) {
				return false;
			}
			out = MakeRecoveredUInt(uint64_t(value.int_value));
			return true;
		case JsonoScalarPrimitive::Double:
			if (value.double_value < 0 || !DoubleHoldsExactInteger(value.double_value)) {
				return false;
			}
			out = MakeRecoveredUInt(uint64_t(value.double_value));
			return true;
		case JsonoScalarPrimitive::Varchar: {
			uint64_t parsed;
			if (!TryParseCanonicalUnsigned(value.text, parsed)) {
				return false;
			}
			out = MakeRecoveredUInt(parsed);
			return true;
		}
		default:
			return false;
		}
	case JsonoScalarPrimitive::Double: {
		if (carried != JsonoScalarPrimitive::Varchar) {
			return false;
		}
		// DuckDB renders a DOUBLE as the shortest text that parses back to the same double.
		double parsed;
		if (!TryCast::Operation<string_t, double>(string_t(value.text.data(), uint32_t(value.text.size())), parsed,
		                                          true) ||
		    !std::isfinite(parsed)) {
			return false;
		}
		out.kind = JsonoScalarKind::Double;
		out.double_value = parsed;
		return true;
	}
	case JsonoScalarPrimitive::Boolean:
		switch (carried) {
		case JsonoScalarPrimitive::Bigint:
			if (value.int_value != 0 && value.int_value != 1) {
				return false;
			}
			out = MakeRecoveredBool(value.int_value == 1);
			return true;
		case JsonoScalarPrimitive::Ubigint:
			if (value.uint_value > 1) {
				return false;
			}
			out = MakeRecoveredBool(value.uint_value == 1);
			return true;
		case JsonoScalarPrimitive::Double:
			if (value.double_value != 0 && value.double_value != 1) {
				return false;
			}
			out = MakeRecoveredBool(value.double_value == 1);
			return true;
		case JsonoScalarPrimitive::Varchar:
			if (value.text != "true" && value.text != "false") {
				return false;
			}
			out = MakeRecoveredBool(value.text == "true");
			return true;
		default:
			return false;
		}
	case JsonoScalarPrimitive::Varchar:
		return false;
	}
	throw InternalException("jsono: unhandled scalar primitive");
}

// Store a scalar TryRecoverLaneScalar produced, the way an honest lane of its type stores its value.
inline void EmitJsonoLaneScalar(JsonoBuilder &builder, const JsonoScalar &scalar) {
	switch (scalar.kind) {
	case JsonoScalarKind::String:
		builder.EmitString(scalar.text);
		return;
	case JsonoScalarKind::Int64:
		builder.EmitInt(scalar.int_value);
		return;
	case JsonoScalarKind::UInt64:
		builder.EmitUInt(scalar.uint_value);
		return;
	case JsonoScalarKind::Double:
		builder.EmitDouble(scalar.double_value);
		return;
	case JsonoScalarKind::Bool:
		builder.EmitBool(scalar.bool_value);
		return;
	default:
		throw InternalException("jsono: a lane value is a %s scalar", std::string(JsonoScalarTypeName(scalar.kind)));
	}
}

// Where a lane value sits, for the message of a read that cannot restore it: the lane's manifest path, plus the
// element field of an object-array lane or the element of a scalar-array lane.
struct JsonoLaneValuePlace {
	nonstd::string_view manifest_path;
	nonstd::string_view subfield;
	bool element = false;
};

[[noreturn]] inline void ThrowUnrecoverableLane(const JsonoLaneValuePlace &place, JsonoScalarPrimitive written,
                                                JsonoScalarPrimitive carried) {
	auto path = JsonoManifestPathAddress(place.manifest_path);
	std::string what;
	if (!place.subfield.empty()) {
		what = "the element field '" + std::string(place.subfield) + "' of '" + path + "'";
	} else if (place.element) {
		what = "an element of '" + path + "'";
	} else {
		what = "the value at '" + path + "'";
	}
	throw InvalidInputException(
	    "JSONO: the row wrote %s as %s, but the column carries its lane as %s, and that conversion lost the written "
	    "value. To read these rows, read their files separately or reshred them to one lane type with "
	    "jsono(value, shredding := '{...}')",
	    what.c_str(), JsonoScalarPrimitiveTypeName(written), JsonoScalarPrimitiveTypeName(carried));
}

// The lane value as the row wrote it, or the error of a read whose answer needs a value the conversion lost.
JSONO_ALWAYS_INLINE JsonoScalar RecoverLaneScalar(JsonoScalarPrimitive written, JsonoScalarPrimitive carried,
                                                  const UnifiedVectorFormat &fmt, idx_t idx,
                                                  const JsonoLaneValuePlace &place) {
	JsonoScalar scalar;
	if (!TryRecoverLaneScalar(written, carried, fmt, idx, scalar)) {
		ThrowUnrecoverableLane(place, written, carried);
	}
	return scalar;
}

// Emit a lane value into a document under construction as the row wrote it.
JSONO_ALWAYS_INLINE void EmitWrittenLaneValue(JsonoBuilder &builder, JsonoScalarPrimitive written,
                                              JsonoScalarPrimitive carried, const UnifiedVectorFormat &fmt, idx_t idx,
                                              const JsonoLaneValuePlace &place) {
	if (written == carried) {
		EmitJsonoPrimitiveVectorValue(builder, carried, fmt, idx);
		return;
	}
	EmitJsonoLaneScalar(builder, RecoverLaneScalar(written, carried, fmt, idx, place));
}

// The jsono_type of a lane value as the row wrote it. Every written type but UBIGINT names one JSON type whatever the
// value, so a lost value still answers; a UBIGINT lane also holds integers jsono stores as BIGINT (those below 2^63),
// and a DOUBLE that rounded one answers only when every integer it can have come from falls on one side of 2^63.
inline nonstd::string_view WrittenLaneTypeName(JsonoScalarPrimitive written, JsonoScalarPrimitive carried,
                                               const UnifiedVectorFormat &fmt, idx_t idx,
                                               const JsonoLaneValuePlace &place) {
	JsonoScalar scalar;
	if (TryRecoverLaneScalar(written, carried, fmt, idx, scalar)) {
		return JsonoScalarTypeName(JsonoScalarStoredKind(scalar));
	}
	switch (written) {
	case JsonoScalarPrimitive::Varchar:
		return JsonoScalarTypeName(JsonoScalarKind::String);
	case JsonoScalarPrimitive::Bigint:
		return JsonoScalarTypeName(JsonoScalarKind::Int64);
	case JsonoScalarPrimitive::Double:
		return JsonoScalarTypeName(JsonoScalarKind::Double);
	case JsonoScalarPrimitive::Boolean:
		return JsonoScalarTypeName(JsonoScalarKind::Bool);
	case JsonoScalarPrimitive::Ubigint:
		break;
	}
	if (carried == JsonoScalarPrimitive::Double) {
		// 2^63 is the one double that integers on both sides of it round to.
		constexpr double two_to_63 = 9223372036854775808.0;
		auto value = UnifiedVectorFormat::GetData<double>(fmt)[idx];
		if (value >= 0 && std::trunc(value) == value && value != two_to_63) {
			return JsonoScalarTypeName(value < two_to_63 ? JsonoScalarKind::Int64 : JsonoScalarKind::UInt64);
		}
	}
	ThrowUnrecoverableLane(place, written, carried);
}

// The planner's two facts about a conversion, for every value it may carry. KeepsExtractText: the `->>` text of the
// carried value — the lane read the optimizer emits without the manifest — equals the text of the written one.
// KeepsTypedCast: CAST(<written text> AS <carried type>) equals the carried value; an integer rounded into a DOUBLE
// qualifies, because the cast of its text rounds the same way, and so does a string DuckDB cast out of a VARCHAR lane,
// because the carried value is that same cast of the written text.
inline bool RetypeKeepsExtractText(JsonoScalarPrimitive written, JsonoScalarPrimitive carried) {
	if (written == carried) {
		return true;
	}
	switch (carried) {
	case JsonoScalarPrimitive::Varchar:
		return written == JsonoScalarPrimitive::Bigint || written == JsonoScalarPrimitive::Ubigint ||
		       written == JsonoScalarPrimitive::Boolean;
	case JsonoScalarPrimitive::Bigint:
		return written == JsonoScalarPrimitive::Ubigint;
	case JsonoScalarPrimitive::Ubigint:
		return written == JsonoScalarPrimitive::Bigint;
	default:
		return false;
	}
}

inline bool RetypeKeepsTypedCast(JsonoScalarPrimitive written, JsonoScalarPrimitive carried) {
	if (RetypeKeepsExtractText(written, carried) || written == JsonoScalarPrimitive::Varchar) {
		return true;
	}
	return carried == JsonoScalarPrimitive::Double &&
	       (written == JsonoScalarPrimitive::Bigint || written == JsonoScalarPrimitive::Ubigint);
}

} // namespace jsono
} // namespace duckdb
