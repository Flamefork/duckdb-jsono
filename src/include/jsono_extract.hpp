#pragma once

#include "duckdb/common/types.hpp"

namespace duckdb {

class ScalarFunction;

// Native jsono extract functions, exposed so the optimizer can read a non-shred path
// straight off the shredded residual (a JSONO value) instead of routing it through
// core json's serialize-then-parse path.
ScalarFunction JsonoExtractStringFunction(const LogicalType &path_type);
ScalarFunction JsonoExtractFunction(const LogicalType &path_type);

// The read of an exact scalar lane off a shredded value: the plain JSONO value at the path, its jsono_type name, its
// `->>` text, and that text cast to the lane's type. Each answers as the read of the row's written document, so a lane
// DuckDB converted after the write reads the value the row wrote. Arguments: the residual as plain JSONO with its shred
// manifest, the lane, and the shred-set marker. The optimizer binds them with a JsonoLaneReadBindData; none is
// registered in the catalog.
ScalarFunction JsonoInternalLaneExtractFunction(const LogicalType &lane_type);
ScalarFunction JsonoInternalLaneTypeFunction(const LogicalType &lane_type);
ScalarFunction JsonoInternalLaneExtractStringFunction(const LogicalType &lane_type);
ScalarFunction JsonoInternalLaneCastFunction(const LogicalType &lane_type);

} // namespace duckdb
