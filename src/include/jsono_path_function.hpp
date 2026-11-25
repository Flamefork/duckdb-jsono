#pragma once

#include "jsono_locate.hpp"
#include "jsono_path_bind.hpp"

#include "duckdb/function/function.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

namespace duckdb {
namespace jsono {

struct JsonoSinglePathBindData : public FunctionData {
	explicit JsonoSinglePathBindData(JsonoPathSpec path_p) : path(std::move(path_p)) {
	}

	JsonoPathSpec path;

	unique_ptr<FunctionData> Copy() const override {
		return make_uniq<JsonoSinglePathBindData>(path);
	}

	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<JsonoSinglePathBindData>();
		return JsonoPathSpecEqual(path, other.path);
	}
};

inline unique_ptr<FunctionData> BindJsonoSinglePath(ClientContext &context, Expression &expr, const char *function_name,
                                                    JsonoPathDialect dialect) {
	return make_uniq<JsonoSinglePathBindData>(BindJsonoPathSpec(context, expr, function_name, dialect));
}

// The bind data of a read of one scalar lane: the path read, which is the lane's own path, the lane as
// the reading type carries it, in the manifest's framing, and the reading type's shred-set hash.
struct JsonoLaneReadBindData : public FunctionData {
	JsonoLaneReadBindData(JsonoPathSpec path_p, JsonoShredSignature lane_p, uint64_t layout_hash_p)
	    : path(std::move(path_p)), lane(std::move(lane_p)), layout_hash(layout_hash_p) {
	}

	JsonoPathSpec path;
	JsonoShredSignature lane;
	uint64_t layout_hash;

	unique_ptr<FunctionData> Copy() const override {
		return make_uniq<JsonoLaneReadBindData>(path, lane, layout_hash);
	}

	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<JsonoLaneReadBindData>();
		return JsonoPathSpecEqual(path, other.path) && lane.path == other.lane.path && lane.type == other.lane.type &&
		       layout_hash == other.layout_hash;
	}
};

struct JsonoSinglePathLocalState : public FunctionLocalState {
	JsonoPathLocateState locate_state;

	static unique_ptr<FunctionLocalState> Init(ExpressionState &state, const BoundFunctionExpression &expr,
	                                           FunctionData *bind_data) {
		(void)state;
		(void)expr;
		(void)bind_data;
		return make_uniq<JsonoSinglePathLocalState>();
	}
};

} // namespace jsono
} // namespace duckdb
