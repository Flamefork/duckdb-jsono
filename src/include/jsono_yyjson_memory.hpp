#pragma once

// DuckDB's yyjson arena (JSONAllocator) and its holder of one mutable document (ConvertedJSONHolder). Its header uses
// ArenaAllocator and StringVector without including them.
#include "duckdb/common/allocator.hpp"
#include "duckdb/common/optional_ptr.hpp"
#include "duckdb/common/vector/string_vector.hpp"
#include "duckdb/execution/expression_executor_state.hpp"
#include "duckdb/storage/arena_allocator.hpp"

#include "yyjson.hpp"
#include "yyjson_memory.hpp"

namespace duckdb {
namespace jsono {

// The allocator under yyjson's memory: the buffer pool of `context`, as DuckDB's JSON functions take it, and the
// default allocator without a context, as DuckDB's JSON casts take it. A cast may run without one; an index expression
// always does.
inline Allocator &JsonoYyjsonAllocator(optional_ptr<ClientContext> context) {
	return context ? BufferAllocator::Get(*context) : Allocator::DefaultAllocator();
}

inline Allocator &JsonoYyjsonAllocator(ExpressionState &state) {
	return JsonoYyjsonAllocator(state.HasContext() ? &state.GetContext() : nullptr);
}

} // namespace jsono
} // namespace duckdb
