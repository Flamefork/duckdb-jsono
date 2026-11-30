#pragma once

#include "jsono.hpp"
#include "jsono_writer.hpp"

#include "duckdb/common/types/hugeint.hpp"

#include "string_view.hpp"

#include <cstring>
#include <string>

namespace duckdb {

class ConvertedJSONHolder;

namespace jsono {

// Classify a raw JSON-number token (as delivered by yyjson under
// YYJSON_READ_NUMBER_AS_RAW — already validated to be a well-formed RFC 8259
// number) and emit it into `builder` along the spec ladder:
//
//   integer  |v|<2^59          -> VAL_INT60
//            2^59..2^63         -> VAL_EXT/INT64
//            2^63..2^64-1       -> VAL_EXT/UINT64
//            else (bignum)      -> VAL_EXT/NUMBER (raw text)
//   fraction fits-decimal       -> VAL_DEC60
//            else               -> VAL_EXT/NUMBER (raw text)
//
// The classifier never does float arithmetic for INT60/INT64/UINT64/DEC60; it
// reads digits out of the text. DEC60 is chosen only when the value's canonical
// mantissa/scale text reconstruction is byte-identical to the input — so any
// form not reconstructible that way (exponent, scale>22, mantissa>=2^53) falls
// through to NUMBER and is preserved byte-exact.
void EmitNumberFromText(nonstd::string_view text, JsonoBuilder &builder);

// A DECIMAL as the number core to_json writes for it: its exact digits, `1.50` staying `1.50`. A fraction whose
// mantissa and scale fit DEC60 goes straight from (mantissa, scale) to the slot the classifier picks for those digits;
// any other value goes through its digits.
void EmitDecimalNumber(hugeint_t mantissa, uint8_t width, uint8_t scale, JsonoBuilder &builder);

// Classification result decoupled from a builder so the two-pass direct writer
// can classify once in its sizing pass and replay the slot in its write pass.
// `slot` is the complete slot word; when consumes_num is true the value stores
// `num` as one nums entry, otherwise it is VAL_EXT/NUMBER and stores the raw
// source text (string_heap bytes + one lengths entry).
struct ClassifiedNumber {
	uint64_t slot;
	uint64_t num;
	bool consumes_num;
};

ClassifiedNumber ClassifyNumberFromText(nonstd::string_view text);

// Canonical mantissa/scale text used both to verify DEC60 eligibility at encode
// time and to materialise a stored DEC60 slot back to JSON text. scale must be
// >= 1 (pure integers never take the DEC60 path).
void AppendDec60Text(std::string &out, bool negative, uint64_t abs_mantissa, uint64_t scale);

// Serialize a binary double to its shortest round-trippable decimal text via
// yyjson (Dragonbox). Only VAL_EXT/DOUBLE values (struct-constructed, no source
// text) take this path; text-sourced numbers keep their bytes via DEC60/NUMBER.
// yyjson writes through `holder`, which is left reset: a caller keeps one per
// function call or cast, as DuckDB's variant_extract_string does.
void EmitDouble(double v, ConvertedJSONHolder &holder, std::string &out);

// jsono_diff and jsono_drop_values compare numbers by their to_json text, and a VAL_EXT/DOUBLE has no text of its own:
// its text is EmitDouble's. EmitDoubleAsText emits a double as the parser stores that text. ParseDoubleText reads a
// number text as the double it rounds to (false when that is not finite, and for a text longer than any EmitDouble
// text, without reading it); IsEmitDoubleText tells whether `text` is the text of `v`.
void EmitDoubleAsText(double v, ConvertedJSONHolder &holder, JsonoBuilder &builder);
bool ParseDoubleText(nonstd::string_view text, double &out);
bool IsEmitDoubleText(double v, ConvertedJSONHolder &holder, nonstd::string_view text);

// Two doubles are the same number when their bits are: the sign of zero counts.
inline bool SameDoubleBits(double a, double b) {
	return std::memcmp(&a, &b, sizeof(double)) == 0;
}

// The stored-number rules the writer keeps: a VAL_EXT/NUMBER holds a number token by the JSON grammar (RFC 8259), a
// VAL_EXT/DOUBLE a finite double. A damaged blob breaks them; each throws the malformed-JSONO error that
// jsono_validate turns into `false`.
void RequireValidNumberText(nonstd::string_view text);
void RequireFiniteDouble(double value);

} // namespace jsono
} // namespace duckdb
