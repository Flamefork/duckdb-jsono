#include "jsono_from_variant.hpp"

#include "jsono_number.hpp"

#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/time.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/types/variant_visitor.hpp"

#include "string_view.hpp"

#include <string>
#include <type_traits>

namespace duckdb {
namespace jsono {

namespace {

// Each value becomes what core json's VARIANT -> JSON writes for it (JSONConverterBase in
// duckdb/function/cast/variant/to_json.cpp), as jsono reads that text back: a scalar outside JSON renders through the
// same call, as a string; an integer beyond 64 bits, a BIGNUM and a DECIMAL go as their exact digits; a FLOAT widens to
// DOUBLE. A non-finite DOUBLE, which core writes as the non-JSON token Infinity or NaN, is refused by EmitDouble, as
// jsono(struct) refuses it.
struct JsonoVariantEmitter {
	using result_type = void;

	static void EmitText(const string &text, JsonoBuilder &builder) {
		builder.EmitString(nonstd::string_view(text.data(), text.size()));
	}

	static void VisitNull(JsonoBuilder &builder) {
		builder.EmitNull();
	}

	static void VisitBoolean(bool val, JsonoBuilder &builder) {
		builder.EmitBool(val);
	}

	template <typename T>
	static void VisitInteger(T val, JsonoBuilder &builder) {
		if constexpr (std::is_same_v<T, hugeint_t> || std::is_same_v<T, uhugeint_t>) {
			EmitNumberFromText(val.ToString(), builder);
		} else if constexpr (std::is_same_v<T, uint64_t>) {
			builder.EmitUInt(val);
		} else {
			builder.EmitInt(int64_t(val));
		}
	}

	static void VisitTime(dtime_t val, JsonoBuilder &builder) {
		EmitText(Time::ToString(val), builder);
	}

	static void VisitTimeNanos(dtime_ns_t val, JsonoBuilder &builder) {
		EmitText(Value::TIME_NS(val).ToString(), builder);
	}

	static void VisitTimeTZ(dtime_tz_t val, JsonoBuilder &builder) {
		EmitText(Value::TIMETZ(val).ToString(), builder);
	}

	static void VisitTimestampSec(timestamp_sec_t val, JsonoBuilder &builder) {
		EmitText(Value::TIMESTAMPSEC(val).ToString(), builder);
	}

	static void VisitTimestampMs(timestamp_ms_t val, JsonoBuilder &builder) {
		EmitText(Value::TIMESTAMPMS(val).ToString(), builder);
	}

	static void VisitTimestamp(timestamp_t val, JsonoBuilder &builder) {
		EmitText(Timestamp::ToString(val), builder);
	}

	static void VisitTimestampNanos(timestamp_ns_t val, JsonoBuilder &builder) {
		EmitText(Value::TIMESTAMPNS(val).ToString(), builder);
	}

	// Value::ToString renders through the default cast, in UTC under any session TimeZone.
	static void VisitTimestampTZ(timestamp_tz_t val, JsonoBuilder &builder) {
		EmitText(Value::TIMESTAMPTZ(val).ToString(), builder);
	}

	static void VisitTimestampTZNanos(timestamp_tz_ns_t val, JsonoBuilder &builder) {
		EmitText(Value::TIMESTAMPTZNS(val).ToString(), builder);
	}

	static void VisitFloat(float val, JsonoBuilder &builder) {
		builder.EmitDouble(double(val));
	}

	static void VisitDouble(double val, JsonoBuilder &builder) {
		builder.EmitDouble(val);
	}

	static void VisitUUID(hugeint_t val, JsonoBuilder &builder) {
		EmitText(Value::UUID(val).ToString(), builder);
	}

	static void VisitDate(date_t val, JsonoBuilder &builder) {
		EmitText(Date::ToString(val), builder);
	}

	static void VisitInterval(interval_t val, JsonoBuilder &builder) {
		EmitText(Value::INTERVAL(val).ToString(), builder);
	}

	static void VisitString(const string_t &str, JsonoBuilder &builder) {
		builder.EmitString(nonstd::string_view(str.GetData(), str.GetSize()));
	}

	static void VisitBlob(const string_t &str, JsonoBuilder &builder) {
		EmitText(Value::BLOB(const_data_ptr_cast(str.GetData()), str.GetSize()).ToString(), builder);
	}

	static void VisitBignum(const string_t &str, JsonoBuilder &builder) {
		EmitNumberFromText(Value::BIGNUM(const_data_ptr_cast(str.GetData()), str.GetSize()).ToString(), builder);
	}

	static void VisitGeometry(const string_t &str, JsonoBuilder &builder) {
		EmitText(Value::GEOMETRY(const_data_ptr_cast(str.GetData()), str.GetSize()).ToString(), builder);
	}

	static void VisitBitstring(const string_t &str, JsonoBuilder &builder) {
		EmitText(Value::BIT(const_data_ptr_cast(str.GetData()), str.GetSize()).ToString(), builder);
	}

	template <typename T>
	static void VisitDecimal(T val, uint32_t width, uint32_t scale, JsonoBuilder &builder) {
		hugeint_t mantissa;
		if constexpr (std::is_same_v<T, hugeint_t>) {
			mantissa = val;
		} else {
			mantissa = hugeint_t(int64_t(val));
		}
		EmitDecimalNumber(mantissa, uint8_t(width), uint8_t(scale), builder);
	}

	static void VisitDefault(VariantLogicalType type_id, const_data_ptr_t, JsonoBuilder &) {
		throw InternalException("jsono: unhandled VARIANT type %s", EnumUtil::ToString(type_id));
	}

	static void VisitArray(const VariantNode &array, JsonoBuilder &builder) {
		builder.EmitArrayStart();
		VariantVisitor<JsonoVariantEmitter>::VisitArrayItems(array, builder);
		builder.EmitArrayEnd();
	}

	// A jsono object stores its keys before its values, sorted byte-wise: the LEXICOGRAPHIC order compares keys as
	// string_t does, byte-wise. A VARIANT object holds each key once.
	static void VisitObject(const VariantNode &object, JsonoBuilder &builder) {
		auto children = object.GetObjectChildren(VariantIterationOrder::LEXICOGRAPHIC);
		idx_t key_count = 0;
		for (auto &child : children) {
			(void)child;
			key_count++;
		}
		builder.EmitObjectStart(key_count);
		for (auto &child : children) {
			builder.EmitKeySlot(nonstd::string_view(child.key.GetData(), child.key.GetSize()));
		}
		for (auto &child : children) {
			builder.EmitObjectChildStart();
			VariantVisitor<JsonoVariantEmitter>::Visit(child.value, builder);
		}
		builder.EmitObjectEnd();
	}
};

} // namespace

void EmitVariantValue(const VariantNode &node, JsonoBuilder &builder) {
	VariantVisitor<JsonoVariantEmitter>::Visit(node, builder);
}

} // namespace jsono
} // namespace duckdb
