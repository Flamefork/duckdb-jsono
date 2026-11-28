#pragma once

#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"

namespace duckdb {

// Gives a window call of jsono_group_merge_max, jsono_group_merge_min or jsono_group_patch_max the keyed
// aggregate's incremental window path, on this call only, when its frame runs from the partition's first row to
// the current row, its peers or its peer group (ROWS / RANGE / GROUPS ... CURRENT ROW), with no EXCLUDE and no
// FILTER, and DuckDB would run the call on its custom window executor (no DISTINCT, no ORDER BY among the
// arguments, debug_window_mode below combine). The catalog function and every other call keep the executor
// DuckDB picks for them.
void JsonoUseKeyedRunningWindow(ClientContext &context, BoundWindowExpression &window);

} // namespace duckdb
