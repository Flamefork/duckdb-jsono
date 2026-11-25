#pragma once

#include "duckdb/common/types.hpp"

namespace duckdb {

class ScalarFunction;

// Native jsono extract functions, exposed so the optimizer can read a non-shred path
// straight off the shredded residual (a JSONO value) instead of routing it through
// core json's serialize-then-parse path.
ScalarFunction JsonoExtractStringFunction(const LogicalType &path_type);
ScalarFunction JsonoExtractFunction(const LogicalType &path_type);

// The read of an exact scalar lane off a shredded value, as the plain JSONO value at the path and as its
// jsono_type name. Arguments: the residual as plain JSONO with its shred manifest, the lane, and the
// shred-set marker. The optimizer binds both with a JsonoLaneReadBindData; neither is registered in the catalog.
ScalarFunction JsonoInternalLaneExtractFunction(const LogicalType &lane_type);
ScalarFunction JsonoInternalLaneTypeFunction(const LogicalType &lane_type);

} // namespace duckdb
