#pragma once

#include "jsono_writer.hpp"

#include "duckdb/common/types/variant_iterator.hpp"

namespace duckdb {
namespace jsono {

// Write the document of a VARIANT value — the one jsono(v::json) gives (ADR 0007) — into `builder`, straight from the
// VARIANT, without its JSON text. A VARIANT_NULL, and a SQL NULL `node`, is JSON null here: the caller that takes
// `node` as the root of a value makes a SQL NULL row SQL NULL, as VARIANT -> JSON does. Throws InvalidInputException
// on a value jsono cannot store: a non-finite DOUBLE or FLOAT, a nesting or size limit.
void EmitVariantValue(const VariantNode &node, JsonoBuilder &builder);

} // namespace jsono
} // namespace duckdb
