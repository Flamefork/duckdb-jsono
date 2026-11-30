#include "jsono.hpp"
#include "jsono_extension.hpp"
#include "jsono_extract.hpp"
#include "jsono_group_merge_keyed.hpp"
#include "jsono_locate.hpp"
#include "jsono_merge.hpp"
#include "jsono_number.hpp"
#include "jsono_path.hpp"
#include "jsono_path_bind.hpp"
#include "jsono_path_function.hpp"
#include "jsono_projection.hpp"
#include "jsono_reader.hpp"
#include "jsono_reconstruct.hpp"
#include "jsono_render.hpp"
#include "jsono_row_read.hpp"
#include "jsono_shred.hpp"
#include "jsono_struct_constructor.hpp"
#include "jsono_trie_shape_plan.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/scalar_function_catalog_entry.hpp"
#include "duckdb/common/constants.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/multi_file/multi_file_states.hpp"
#include "duckdb/common/serializer/binary_deserializer.hpp"
#include "duckdb/common/serializer/binary_serializer.hpp"
#include "duckdb/common/serializer/memory_stream.hpp"
#include "duckdb/common/type_visitor.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/list_vector.hpp"
#include "duckdb/common/vector/string_vector.hpp"
#include "duckdb/common/vector/struct_vector.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/aggregate_function.hpp"
#include "duckdb/function/cast/bound_cast_data.hpp"
#include "duckdb/function/function_binder.hpp"
#include "duckdb/function/lambda_functions.hpp"
#include "duckdb/function/scalar/struct_functions.hpp"
#include "duckdb/function/scalar/struct_utils.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/optimizer/cte_inlining.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/bound_statement.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_lambda_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/column_binding_map.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_window.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_create_table.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_delim_get.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_materialized_cte.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_set_operation.hpp"
#include "duckdb/planner/planner_extension.hpp"
#include "duckdb/storage/statistics/base_statistics.hpp"
#include "duckdb/storage/statistics/numeric_stats.hpp"
#include "duckdb/storage/statistics/struct_stats.hpp"

#include "string_view.hpp"

#include <algorithm>
#include <limits>
#include <vector>

namespace duckdb {

namespace {

using namespace jsono;

enum class JsonoCompiledPathKind { Generic, RootKey, RootKeyKey };

struct JsonoCompiledPath {
	JsonoCompiledPathKind kind = JsonoCompiledPathKind::Generic;
	string first_key;
	string second_key;
};

struct JsonoMatchPredicate {
	JsonoPathSpec path;
	JsonoCompiledPath compiled_path;
	// COMPARE_EQUAL is set membership over `values` (equality / IN / contains). The four range
	// comparisons carry a single bound in values[0] and compare the `->>` text in DuckDB's binary
	// VARCHAR order, so the fused result matches the unfused string comparison exactly.
	ExpressionType comparison = ExpressionType::COMPARE_EQUAL;
	vector<string> values;
	idx_t step_base = 0;
};

struct JsonoMatchBindData : public FunctionData {
	vector<JsonoMatchPredicate> predicates;

	unique_ptr<FunctionData> Copy() const override {
		auto result = make_uniq<JsonoMatchBindData>();
		result->predicates = predicates;
		return std::move(result);
	}

	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<JsonoMatchBindData>();
		if (predicates.size() != other.predicates.size()) {
			return false;
		}
		for (idx_t predicate_index = 0; predicate_index < predicates.size(); predicate_index++) {
			auto &left = predicates[predicate_index];
			auto &right = other.predicates[predicate_index];
			if (!JsonoPathSpecEqual(left.path, right.path) || left.step_base != right.step_base ||
			    left.comparison != right.comparison || left.values != right.values) {
				return false;
			}
		}
		return true;
	}
};

struct JsonoProjectField {
	string name;
	JsonoPathSpec path;
};

constexpr idx_t PROJECT_SHAPE_PLAN_MIN_FIELDS = 3;

struct JsonoProjectBindData : public FunctionData {
	vector<JsonoProjectField> fields;
	bool shape_plan_eligible = false;
	vector<JsonoTrieShapeCoverCandidate> shape_cover_nodes;
	// The trie the fused projector walks once per row. Built from `fields` after they are
	// finalized (BuildTrie), it is bind-time constant and shared by every row's walk.
	JsonoTrie trie;

	void BuildTrie();
	void BuildShapeCoverNodes();

	unique_ptr<FunctionData> Copy() const override {
		auto result = make_uniq<JsonoProjectBindData>();
		result->fields = fields;
		result->shape_plan_eligible = shape_plan_eligible;
		result->shape_cover_nodes = shape_cover_nodes;
		result->trie = trie;
		return std::move(result);
	}

	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<JsonoProjectBindData>();
		if (fields.size() != other.fields.size()) {
			return false;
		}
		for (idx_t field_index = 0; field_index < fields.size(); field_index++) {
			auto &left = fields[field_index];
			auto &right = other.fields[field_index];
			if (left.name != right.name || !JsonoPathSpecEqual(left.path, right.path)) {
				return false;
			}
		}
		return true;
	}
};

void JsonoProjectBindData::BuildShapeCoverNodes() {
	JsonoTrieShapePlanBuildScalarCoverNodes(trie, shape_cover_nodes);
}

void JsonoProjectBindData::BuildTrie() {
	BuildProjectTrie(trie, fields);
	shape_plan_eligible = fields.size() >= PROJECT_SHAPE_PLAN_MIN_FIELDS;
	BuildShapeCoverNodes();
}

struct JsonoPathLocalState : public FunctionLocalState {
	JsonoPathLocalState() : project_shape_plans("jsono project shape-plan") {
	}

	JsonoPathLocateState locate_state;
	std::string scratch;
	// Per-node rank cache for the fused projector's trie walk; sized lazily to the bind's trie on
	// first project execute (the matcher shares this local state but never touches it).
	JsonoTrieRankCache project_rank_cache;
	JsonoTrieShapePlanCache<JsonoTrieShapePlan> project_shape_plans;
	vector<uint64_t> project_shape_offsets;

	static unique_ptr<FunctionLocalState> Init(ExpressionState &state, const BoundFunctionExpression &expr,
	                                           FunctionData *bind_data) {
		(void)state;
		(void)expr;
		(void)bind_data;
		return make_uniq<JsonoPathLocalState>();
	}
};

struct JsonoMatchLocation {
	JsonoCursor cursor;
};

struct JsonoRewritePredicate {
	// The JSONO-typed value the extract reads. A bare column for a plain JSONO column, or the
	// residual reinterpret (a CASE over __jsono_internal_checked_residual) the shredded rewrite
	// produces for a non-shred path. Both are read once per row by the fused matcher.
	optional_ptr<Expression> source;
	JsonoMatchPredicate predicate;
	idx_t expression_index = 0;
};

struct JsonoRewriteGroup {
	optional_ptr<Expression> source;
	vector<JsonoMatchPredicate> predicates;
	vector<idx_t> expression_indexes;
};

// True if `prefix` is a proper prefix of the object-key path `full`. A json-valued read at
// `prefix` would return a subtree that holds `full`'s leaf — which the shredded writer may
// have stripped from the residual — so such a read must reconstruct rather than read the
// residual directly. Only object-key shreds are stripped, so a non-key `full` is ignored.
bool PathStepsObjectKeyPrefix(const vector<PathStep> &prefix, const vector<PathStep> &full) {
	if (prefix.size() >= full.size()) {
		return false;
	}
	for (auto &step : full) {
		if (step.kind != PathStepKind::Key) {
			return false;
		}
	}
	for (idx_t i = 0; i < prefix.size(); i++) {
		if (prefix[i].kind != PathStepKind::Key || prefix[i].key != full[i].key) {
			return false;
		}
	}
	return true;
}

// True if `read` descends INTO an array shred (object array or scalar array) — the shred's pure-key
// path is a strict prefix of `read` (e.g. read `$.products[0].category` for the array shred
// `$.products`, or `$.item_ids[0]` for the scalar array `$.item_ids`), whatever follows. The residual
// carries only the skeleton array — the lifted element subfields / scalars are stripped — so such a
// read cannot be served from the residual and must reconstruct.
bool ReadDescendsIntoArrayShred(const LogicalType &shred_type, const vector<PathStep> &shred_steps,
                                const vector<PathStep> &read) {
	if (!IsShredListType(shred_type) || shred_steps.size() >= read.size()) {
		return false;
	}
	for (idx_t i = 0; i < shred_steps.size(); i++) {
		if (shred_steps[i].kind != PathStepKind::Key || read[i].kind != PathStepKind::Key ||
		    shred_steps[i].key != read[i].key) {
			return false;
		}
	}
	return true;
}

JsonoCompiledPath CompileJsonoPath(const vector<PathStep> &steps) {
	JsonoCompiledPath compiled_path;
	if (steps.size() == 1 && steps[0].kind == PathStepKind::Key) {
		compiled_path.kind = JsonoCompiledPathKind::RootKey;
		compiled_path.first_key = steps[0].key;
		return compiled_path;
	}
	if (steps.size() == 2 && steps[0].kind == PathStepKind::Key && steps[1].kind == PathStepKind::Key) {
		compiled_path.kind = JsonoCompiledPathKind::RootKeyKey;
		compiled_path.first_key = steps[0].key;
		compiled_path.second_key = steps[1].key;
		return compiled_path;
	}
	return compiled_path;
}

bool TryReadFoldableValue(ClientContext &context, Expression &expr, Value &value) {
	if (expr.HasParameter() || !expr.IsFoldable()) {
		return false;
	}
	value = ExpressionExecutor::EvaluateScalar(context, expr);
	return !value.IsNull();
}

bool TryReadStringValue(ClientContext &context, Expression &expr, string &result) {
	Value value;
	if (!TryReadFoldableValue(context, expr, value)) {
		return false;
	}
	if (!value.DefaultTryCastAs(LogicalType::VARCHAR)) {
		return false;
	}
	result = StringValue::Get(value);
	return true;
}

bool TryReadStringListValue(ClientContext &context, Expression &expr, vector<string> &result) {
	Value value;
	if (!TryReadFoldableValue(context, expr, value) || value.type().id() != LogicalTypeId::LIST) {
		return false;
	}
	for (auto &child : ListValue::GetChildren(value)) {
		if (child.IsNull()) {
			return false;
		}
		auto string_child = child;
		if (!string_child.DefaultTryCastAs(LogicalType::VARCHAR)) {
			return false;
		}
		result.push_back(StringValue::Get(string_child));
	}
	return !result.empty();
}

// Read the constant path argument of the extract `extract`. A path the grammar refuses fails the
// query under the extract's own name: the user wrote that function, not the rewrite.
bool TryReadExtractPath(ClientContext &context, BoundFunctionExpression &extract, JsonoPathSpec &path) {
	auto function_name = extract.Function().GetName().GetIdentifierName();
	return TryReadJsonoPathSpec(context, *extract.GetChildren()[1], function_name.c_str(), JsonoPathDialect::Extract,
	                            path);
}

// Captures the JSONO-typed value an extract reads as an
// arbitrary expression rather than requiring a bare column ref. The matcher groups predicates by
// this source (column-equal for plain columns, Expression::Equals for the residual reinterpret
// the shredded rewrite emits), so K predicates over one shredded column fuse into a single
// __jsono_internal_match over one residual read with one manifest check, mirroring the projector.
bool TryReadJsonoExtractSource(ClientContext &context, Expression &expr, Expression *&source,
                               JsonoMatchPredicate &predicate) {
	if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
		return false;
	}
	auto &function = expr.Cast<BoundFunctionExpression>();
	if (function.Function().GetName() != "->>" && function.Function().GetName() != "jsono_extract_string") {
		return false;
	}
	if (function.GetChildren().size() != 2 || !IsJsonoType(function.GetChildren()[0]->GetReturnType())) {
		return false;
	}
	JsonoPathSpec path;
	if (!TryReadExtractPath(context, function, path)) {
		return false;
	}
	source = function.GetChildren()[0].get();
	predicate.path = std::move(path);
	predicate.compiled_path = CompileJsonoPath(predicate.path.steps);
	return true;
}

void SetPredicateSource(JsonoRewritePredicate &predicate, Expression &source, JsonoMatchPredicate match_predicate) {
	predicate.source = &source;
	predicate.predicate = std::move(match_predicate);
}

// Equality plus the four range comparisons over a `->>` extract and a constant. A range with the
// extract on the RIGHT flips its comparison (const < x  ==  x > const).
bool TryReadComparisonPredicate(ClientContext &context, BoundFunctionExpression &comparison,
                                JsonoRewritePredicate &predicate) {
	auto type = comparison.GetExpressionType();
	switch (type) {
	case ExpressionType::COMPARE_EQUAL:
	case ExpressionType::COMPARE_GREATERTHAN:
	case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
	case ExpressionType::COMPARE_LESSTHAN:
	case ExpressionType::COMPARE_LESSTHANOREQUALTO:
		break;
	default:
		return false;
	}
	Expression *source = nullptr;
	JsonoMatchPredicate match_predicate;
	string value;
	if (!TryReadJsonoExtractSource(context, *BoundComparisonExpression::LeftMutable(comparison), source,
	                               match_predicate) ||
	    !TryReadStringValue(context, *BoundComparisonExpression::RightMutable(comparison), value)) {
		source = nullptr;
		match_predicate = JsonoMatchPredicate();
		if (!TryReadJsonoExtractSource(context, *BoundComparisonExpression::RightMutable(comparison), source,
		                               match_predicate) ||
		    !TryReadStringValue(context, *BoundComparisonExpression::LeftMutable(comparison), value)) {
			return false;
		}
		type = FlipComparisonExpression(type);
	}
	match_predicate.comparison = type;
	match_predicate.values.push_back(std::move(value));
	SetPredicateSource(predicate, *source, std::move(match_predicate));
	return true;
}

bool TryReadInPredicate(ClientContext &context, BoundOperatorExpression &comparison, JsonoRewritePredicate &predicate) {
	if (comparison.GetExpressionType() != ExpressionType::COMPARE_IN || comparison.GetChildren().size() < 2) {
		return false;
	}
	Expression *source = nullptr;
	JsonoMatchPredicate match_predicate;
	if (!TryReadJsonoExtractSource(context, *comparison.GetChildren()[0], source, match_predicate)) {
		return false;
	}
	for (idx_t child_index = 1; child_index < comparison.GetChildren().size(); child_index++) {
		string value;
		if (!TryReadStringValue(context, *comparison.GetChildren()[child_index], value)) {
			return false;
		}
		match_predicate.values.push_back(std::move(value));
	}
	SetPredicateSource(predicate, *source, std::move(match_predicate));
	return true;
}

bool TryReadContainsPredicate(ClientContext &context, BoundFunctionExpression &function,
                              JsonoRewritePredicate &predicate) {
	if (function.Function().GetName() != "contains" || function.GetChildren().size() != 2) {
		return false;
	}
	vector<string> values;
	if (!TryReadStringListValue(context, *function.GetChildren()[0], values)) {
		return false;
	}
	Expression *source = nullptr;
	JsonoMatchPredicate match_predicate;
	if (!TryReadJsonoExtractSource(context, *function.GetChildren()[1], source, match_predicate)) {
		return false;
	}
	match_predicate.values = std::move(values);
	SetPredicateSource(predicate, *source, std::move(match_predicate));
	return true;
}

bool TryReadPredicate(ClientContext &context, Expression &expr, JsonoRewritePredicate &predicate) {
	if (BoundComparisonExpression::IsComparison(expr)) {
		return TryReadComparisonPredicate(context, expr.Cast<BoundFunctionExpression>(), predicate);
	}
	switch (expr.GetExpressionClass()) {
	case ExpressionClass::BOUND_FUNCTION:
		return TryReadContainsPredicate(context, expr.Cast<BoundFunctionExpression>(), predicate);
	case ExpressionClass::BOUND_OPERATOR:
		return TryReadInPredicate(context, expr.Cast<BoundOperatorExpression>(), predicate);
	default:
		return false;
	}
}

bool LocateOneStep(JsonoPathLocalState &lstate, idx_t step_index, const JsonoView &view, const PathStep &step,
                   JsonoCursor &cursor) {
	return LocatePathStep(lstate.locate_state, step_index, view, step, cursor);
}

bool LocateCompiledPath(JsonoPathLocalState &lstate, const JsonoCompiledPath &compiled_path, idx_t step_base,
                        const JsonoView &view, JsonoMatchLocation &location) {
	JsonoCursor cursor;
	switch (compiled_path.kind) {
	case JsonoCompiledPathKind::RootKey:
		if (!LocateObjectKeyCached(lstate.locate_state, step_base, view, compiled_path.first_key, cursor)) {
			return false;
		}
		break;
	case JsonoCompiledPathKind::RootKeyKey:
		if (!LocateObjectKeyCached(lstate.locate_state, step_base, view, compiled_path.first_key, cursor) ||
		    !LocateObjectKeyCached(lstate.locate_state, step_base + 1, view, compiled_path.second_key, cursor)) {
			return false;
		}
		break;
	case JsonoCompiledPathKind::Generic:
		return false;
	}
	location.cursor = cursor;
	return true;
}

bool LocateSteps(JsonoPathLocalState &lstate, idx_t step_base, const vector<PathStep> &steps, const JsonoView &view,
                 JsonoMatchLocation &location) {
	JsonoCursor cursor;
	for (idx_t step_index = 0; step_index < steps.size(); step_index++) {
		if (!LocateOneStep(lstate, step_base + step_index, view, steps[step_index], cursor)) {
			return false;
		}
	}
	location.cursor = cursor;
	return true;
}

bool LocateByCompiledPathOrSteps(JsonoPathLocalState &lstate, const JsonoCompiledPath &compiled_path, idx_t step_base,
                                 const vector<PathStep> &steps, const JsonoView &view, JsonoMatchLocation &location) {
	if (compiled_path.kind != JsonoCompiledPathKind::Generic) {
		return LocateCompiledPath(lstate, compiled_path, step_base, view, location);
	}
	return LocateSteps(lstate, step_base, steps, view, location);
}

bool ContainsExpectedValue(const vector<string> &values, nonstd::string_view candidate) {
	for (auto &value : values) {
		if (candidate == value) {
			return true;
		}
	}
	return false;
}

// DuckDB's default VARCHAR order (binary): bytewise, a strict prefix sorts first.
int CompareMatchText(nonstd::string_view a, nonstd::string_view b) {
	auto n = std::min(a.size(), b.size());
	if (n > 0) {
		auto c = std::memcmp(a.data(), b.data(), n);
		if (c != 0) {
			return c;
		}
	}
	return a.size() < b.size() ? -1 : (a.size() > b.size() ? 1 : 0);
}

bool MatchTextComparison(ExpressionType comparison, const vector<string> &values, nonstd::string_view candidate) {
	if (comparison == ExpressionType::COMPARE_EQUAL) {
		return ContainsExpectedValue(values, candidate);
	}
	// A range comparison carries exactly one bound (TryReadComparisonPredicate pushes a single value).
	D_ASSERT(!values.empty());
	auto c = CompareMatchText(candidate, values[0]);
	switch (comparison) {
	case ExpressionType::COMPARE_GREATERTHAN:
		return c > 0;
	case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
		return c >= 0;
	case ExpressionType::COMPARE_LESSTHAN:
		return c < 0;
	case ExpressionType::COMPARE_LESSTHANOREQUALTO:
		return c <= 0;
	default:
		throw InternalException("jsono match: unexpected comparison type");
	}
}

// EmitLocatedText sink for the filter matcher: a located value matches when its `->>` text satisfies
// the predicate's comparison — equality against one of the expected values, or an ordering (>, >=, <,
// <=) against values[0] in binary VARCHAR order; a JSON null (or an unlocatable miss) never matches.
struct JsonoMatchSink {
	const JsonoMatchPredicate &predicate;
	bool matched;

	void OnInlineText(nonstd::string_view text) {
		matched = MatchTextComparison(predicate.comparison, predicate.values, text);
	}
	void OnRenderedText(nonstd::string_view text) {
		matched = MatchTextComparison(predicate.comparison, predicate.values, text);
	}
	void OnNull() {
		matched = false;
	}
};

bool LocatedValueMatches(JsonoPathLocalState &lstate, JsonoRowReader &reader, const JsonoMatchPredicate &predicate,
                         const JsonoView &view, const JsonoMatchLocation &location) {
	JsonoMatchSink sink {predicate, false};
	EmitLocatedText(reader, view, predicate.path.steps, location.cursor, lstate.scratch, sink);
	return sink.matched;
}

bool PredicateMatches(JsonoPathLocalState &lstate, JsonoRowReader &reader, const JsonoMatchPredicate &predicate,
                      const JsonoView &view) {
	JsonoMatchLocation location;
	if (!LocateByCompiledPathOrSteps(lstate, predicate.compiled_path, predicate.step_base, predicate.path.steps, view,
	                                 location)) {
		// A miss covered by the row's shred manifest must not read as a silent non-match.
		reader.CheckPathMiss(view, predicate.path.steps);
		return false;
	}
	return LocatedValueMatches(lstate, reader, predicate, view, location);
}

void WriteLocatedExtractString(JsonoPathLocalState &lstate, JsonoRowReader &reader, const JsonoProjectField &field,
                               Vector &result, idx_t row, const JsonoView &view, const JsonoMatchLocation &location) {
	JsonoExtractStringSink sink {result, FlatVector::GetDataMutable<string_t>(result), row};
	EmitLocatedText(reader, view, field.path.steps, location.cursor, lstate.scratch, sink);
}

enum class JsonoExtremaKind : uint8_t { Min, Max };

struct JsonoExtremaAggregateBindData : public FunctionData {
	JsonoExtremaKind kind;

	explicit JsonoExtremaAggregateBindData(JsonoExtremaKind kind_p) : kind(kind_p) {
	}

	unique_ptr<FunctionData> Copy() const override {
		return make_uniq<JsonoExtremaAggregateBindData>(kind);
	}

	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<JsonoExtremaAggregateBindData>();
		return kind == other.kind;
	}
};

struct JsonoExtractExtremaState {
	bool has_value = false;
	bool numeric_mode = true;
	uint64_t numeric_value = 0;
	uint32_t numeric_width = 0;
	string_t text_value;
};

struct JsonoExtractExtremaFunction {
	static void Initialize(JsonoExtractExtremaState &state) {
		state.has_value = false;
		state.numeric_mode = true;
		state.numeric_value = 0;
		state.numeric_width = 0;
		// State memory is raw (StateInitialize never runs a constructor), so text_value must be put
		// into a valid, unowned form here. This holds the invariant that DestroyText only ever frees a
		// buffer AssignExtremaText allocated, never an uninitialized pointer.
		state.text_value = string_t(uint32_t(0));
	}

	template <class STATE>
	static void Destroy(STATE &state, AggregateInputData &) {
		DestroyText(state);
		state.has_value = false;
	}

	static void DestroyText(JsonoExtractExtremaState &state) {
		if (!state.numeric_mode && state.has_value && !state.text_value.IsInlined()) {
			delete[] state.text_value.GetData();
		}
	}
};

template <class T>
bool ExtremaCandidateWins(JsonoExtremaKind kind, const T &current, const T &candidate) {
	if (kind == JsonoExtremaKind::Min) {
		return candidate < current;
	}
	return candidate > current;
}

bool TryParseUnsignedIntegerText(nonstd::string_view text, uint64_t &value) {
	if (text.empty()) {
		return false;
	}
	uint64_t result = 0;
	for (auto c : text) {
		if (c < '0' || c > '9') {
			return false;
		}
		auto digit = uint64_t(c - '0');
		if (result > (std::numeric_limits<uint64_t>::max() - digit) / 10) {
			return false;
		}
		result = result * 10 + digit;
	}
	value = result;
	return true;
}

bool TryParseCanonicalUnsignedIntegerText(nonstd::string_view text, uint64_t &value) {
	if (text.size() > 1 && text[0] == '0') {
		return false;
	}
	return TryParseUnsignedIntegerText(text, value);
}

void AssignExtremaText(JsonoExtractExtremaState &state, nonstd::string_view candidate) {
	JsonoExtractExtremaFunction::DestroyText(state);
	if (candidate.size() <= string_t::INLINE_LENGTH) {
		state.text_value = string_t(candidate.data(), UnsafeNumericCast<uint32_t>(candidate.size()));
		return;
	}
	auto owned = new char[candidate.size()];
	memcpy(owned, candidate.data(), candidate.size());
	state.text_value = string_t(owned, UnsafeNumericCast<uint32_t>(candidate.size()));
}

void EnsureExtremaStringMode(JsonoExtractExtremaState &state) {
	if (!state.numeric_mode) {
		return;
	}
	auto rendered = std::to_string(state.numeric_value);
	// Assign while still in numeric mode so DestroyText inside stays a no-op
	// (text_value is empty-inlined until a string is assigned); the copy must own its buffer,
	// a string_t over the local rendering would dangle for >inline-length values.
	AssignExtremaText(state, nonstd::string_view(rendered.data(), rendered.size()));
	state.numeric_mode = false;
}

void FoldStringExtrema(JsonoExtractExtremaState &state, JsonoExtremaKind kind, nonstd::string_view candidate) {
	if (!state.has_value) {
		state.has_value = true;
		state.numeric_mode = false;
		AssignExtremaText(state, candidate);
		return;
	}
	EnsureExtremaStringMode(state);
	nonstd::string_view current(state.text_value.GetData(), state.text_value.GetSize());
	if (ExtremaCandidateWins(kind, current, candidate)) {
		AssignExtremaText(state, candidate);
	}
}

void FoldNumericExtrema(JsonoExtractExtremaState &state, JsonoExtremaKind kind, uint64_t candidate,
                        uint32_t candidate_width) {
	if (!state.has_value) {
		state.has_value = true;
		state.numeric_mode = true;
		state.numeric_value = candidate;
		state.numeric_width = candidate_width;
		return;
	}
	if (state.numeric_mode && state.numeric_width == candidate_width) {
		if (ExtremaCandidateWins(kind, state.numeric_value, candidate)) {
			state.numeric_value = candidate;
		}
		return;
	}
	auto candidate_text = std::to_string(candidate);
	FoldStringExtrema(state, kind, nonstd::string_view(candidate_text.data(), candidate_text.size()));
}

void FoldVarcharExtrema(JsonoExtractExtremaState &state, JsonoExtremaKind kind, nonstd::string_view candidate) {
	uint64_t numeric_value = 0;
	if (state.numeric_mode && TryParseCanonicalUnsignedIntegerText(candidate, numeric_value)) {
		FoldNumericExtrema(state, kind, numeric_value, uint32_t(candidate.size()));
		return;
	}
	FoldStringExtrema(state, kind, candidate);
}

void FoldStateExtrema(JsonoExtractExtremaState &target, const JsonoExtractExtremaState &source, JsonoExtremaKind kind) {
	if (!source.has_value) {
		return;
	}
	if (source.numeric_mode) {
		FoldNumericExtrema(target, kind, source.numeric_value, source.numeric_width);
		return;
	}
	FoldStringExtrema(target, kind, nonstd::string_view(source.text_value.GetData(), source.text_value.GetSize()));
}

void JsonoExtractExtremaCombine(Vector &source, Vector &target, AggregateInputData &aggr_input_data, idx_t count) {
	auto &bind_data = aggr_input_data.bind_data->Cast<JsonoExtremaAggregateBindData>();
	UnifiedVectorFormat source_fmt;
	source.ToUnifiedFormat(count, source_fmt);
	auto source_data = UnifiedVectorFormat::GetData<JsonoExtractExtremaState *>(source_fmt);
	auto target_data = FlatVector::GetData<JsonoExtractExtremaState *>(target);

	for (idx_t row = 0; row < count; row++) {
		auto &source_state = *source_data[RowIndex(source_fmt, row)];
		FoldStateExtrema(*target_data[row], source_state, bind_data.kind);
	}
}

void JsonoExtractExtremaFinalize(Vector &states, AggregateFinalizeInputData &aggr_input_data, Vector &result,
                                 idx_t count, idx_t offset) {
	(void)aggr_input_data;
	UnifiedVectorFormat state_fmt;
	states.ToUnifiedFormat(count, state_fmt);
	auto state_data = UnifiedVectorFormat::GetData<JsonoExtractExtremaState *>(state_fmt);

	result.SetVectorType(VectorType::FLAT_VECTOR);
	auto result_data = FlatVector::GetDataMutable<string_t>(result);
	for (idx_t i = 0; i < count; i++) {
		auto rid = i + offset;
		auto &state = *state_data[RowIndex(state_fmt, i)];
		if (!state.has_value) {
			FlatVector::SetNull(result, rid, true);
			continue;
		}
		FlatVector::ValidityMutable(result).SetValid(rid);
		if (state.numeric_mode) {
			auto rendered = std::to_string(state.numeric_value);
			result_data[rid] = StringVector::AddString(result, rendered.data(), rendered.size());
		} else {
			result_data[rid] = StringVector::AddString(result, state.text_value.GetData(), state.text_value.GetSize());
		}
	}
}

// The simple (single-state) and scattered (per-row state) updates differ only in how a row maps
// to its accumulator. state_for monomorphizes per call site to a fixed reference or the same
// scatter lookup the scattered path did inline, so the shared loop costs nothing extra.
template <class StateFor>
void JsonoVarcharExtremaFold(Vector inputs[], JsonoExtremaKind kind, idx_t count, StateFor state_for) {
	UnifiedVectorFormat input_fmt;
	inputs[0].ToUnifiedFormat(count, input_fmt);
	auto input_data = UnifiedVectorFormat::GetData<string_t>(input_fmt);
	for (idx_t row = 0; row < count; row++) {
		auto input_idx = RowIndex(input_fmt, row);
		if (!input_fmt.validity.RowIsValid(input_idx)) {
			continue;
		}
		auto value = input_data[input_idx];
		FoldVarcharExtrema(state_for(row), kind, nonstd::string_view(value.GetData(), value.GetSize()));
	}
}

void JsonoVarcharExtremaSimpleUpdate(Vector inputs[], AggregateInputData &aggr_input_data, idx_t input_count,
                                     data_ptr_t state_ptr, idx_t count) {
	(void)input_count;
	auto &bind_data = aggr_input_data.bind_data->Cast<JsonoExtremaAggregateBindData>();
	auto &state = *reinterpret_cast<JsonoExtractExtremaState *>(state_ptr);
	JsonoVarcharExtremaFold(inputs, bind_data.kind, count, [&](idx_t) -> JsonoExtractExtremaState & { return state; });
}

void JsonoVarcharExtremaUpdate(Vector inputs[], AggregateInputData &aggr_input_data, idx_t input_count, Vector &states,
                               idx_t count) {
	(void)input_count;
	auto &bind_data = aggr_input_data.bind_data->Cast<JsonoExtremaAggregateBindData>();
	UnifiedVectorFormat state_fmt;
	states.ToUnifiedFormat(count, state_fmt);
	auto state_data = UnifiedVectorFormat::GetData<JsonoExtractExtremaState *>(state_fmt);
	JsonoVarcharExtremaFold(inputs, bind_data.kind, count, [&](idx_t row) -> JsonoExtractExtremaState & {
		return *state_data[RowIndex(state_fmt, row)];
	});
}

// The optimizer injects these helpers fully bound: they are query-local artifacts
// that carry their bind data inline and are never reconstructed from the catalog.
// Declaring them non-serializable makes DuckDB's debug plan verification
// (LogicalOperator::Verify, and the verify_serializer round-trip) skip them via the
// NotImplementedException path instead of failing a catalog lookup for an
// unregistered name. They genuinely cannot round-trip, so refusing is honest.
template <class FUNC>
void JsonoInternalSerializeUnsupported(Serializer &serializer, const optional_ptr<FunctionData> bind_data,
                                       const FUNC &function) {
	throw NotImplementedException("JSONO optimizer-internal function '%s' cannot be serialized", function.GetName());
}

template <class FUNC>
unique_ptr<FunctionData> JsonoInternalDeserializeUnsupported(Deserializer &deserializer, FUNC &function) {
	throw NotImplementedException("JSONO optimizer-internal function '%s' cannot be deserialized", function.GetName());
}

AggregateFunction MakeJsonoVarcharExtremaAggregate(JsonoExtremaKind kind) {
	auto name =
	    kind == JsonoExtremaKind::Min ? "__jsono_internal_min_varchar_fast" : "__jsono_internal_max_varchar_fast";
	AggregateFunction fun(name, {LogicalType::VARCHAR}, LogicalType::VARCHAR,
	                      AggregateFunction::StateSize<JsonoExtractExtremaState>,
	                      AggregateFunction::StateInitialize<JsonoExtractExtremaState, JsonoExtractExtremaFunction>,
	                      JsonoVarcharExtremaUpdate, JsonoExtractExtremaCombine, JsonoExtractExtremaFinalize,
	                      FunctionNullHandling::DEFAULT_NULL_HANDLING, nullptr, nullptr,
	                      AggregateFunction::StateDestroy<JsonoExtractExtremaState, JsonoExtractExtremaFunction>);
	fun.SetOrderDependent(AggregateOrderDependent::NOT_ORDER_DEPENDENT);
	fun.SetDistinctDependent(AggregateDistinctDependent::NOT_DISTINCT_DEPENDENT);
	fun.SetFallible();
	fun.SetSerializeCallback(JsonoInternalSerializeUnsupported<BoundAggregateFunction>);
	fun.SetDeserializeCallback(JsonoInternalDeserializeUnsupported<BoundAggregateFunction>);
	return fun;
}

void SetProjectRowNull(Vector &result, vector<Vector> &children, idx_t row) {
	FlatVector::SetNull(result, row, true);
	for (auto &child : children) {
		FlatVector::SetNull(child, row, true);
	}
}

// The leaf output the projector's trie walk dispatches to: render the located value as `->>` text
// (WriteLocatedExtractString, the same renderer the old N-locate loop used), and on a miss apply
// the manifest-aware guard before nulling — byte-identical to the per-field locate loop, just one
// trie pass instead of N descents. The trie walk positions the cursor at a present leaf; a missing
// leaf reaches NullLeaf, which still owns the manifest CheckPathMiss the locate loop ran on a miss.
struct TextOutputPolicy {
	struct State {
		JsonoPathLocalState &lstate;
		JsonoRowReader &reader;
		const vector<JsonoProjectField> &fields;
		vector<Vector> &children;
	};

	static JSONO_ALWAYS_INLINE void WriteLeaf(State &state, idx_t field_index, const JsonoView &view,
	                                          const JsonoCursor &cursor, idx_t row) {
		WriteLocatedExtractString(state.lstate, state.reader, state.fields[field_index], state.children[field_index],
		                          row, view, JsonoMatchLocation {cursor});
	}

	static JSONO_ALWAYS_INLINE void NullLeaf(State &state, idx_t field_index, const JsonoView &view, idx_t row) {
		// A miss covered by the row's shred manifest must not project a silent NULL.
		state.reader.CheckPathMiss(view, state.fields[field_index].path.steps);
		FlatVector::SetNull(state.children[field_index], row, true);
	}
};

struct ProjectShapeFieldPolicy {
	const JsonoProjectBindData &bind_data;

	bool IncludeField(idx_t field_index) {
		(void)field_index;
		return true;
	}

	void Missing(JsonoTrieShapePlan &plan, idx_t field_index) {
		plan.null_fields.push_back(field_index);
	}

	void Found(JsonoTrieShapePlan &plan, const JsonoView &view, const JsonoCursor &cursor, idx_t field_index,
	           vector<idx_t> &walked_nodes) {
		(void)view;
		auto node_index = bind_data.trie.field_leaf_nodes[field_index];
		if (node_index == DConstants::INVALID_INDEX) {
			throw InternalException("jsono projector: missing trie leaf metadata");
		}
		if (std::find(walked_nodes.begin(), walked_nodes.end(), node_index) != walked_nodes.end()) {
			return;
		}
		walked_nodes.push_back(node_index);
		plan.walks.push_back(JsonoTrieShapeWalk {node_index, cursor.pos, cursor.length_cursor, cursor.num_cursor, 0});
	}
};

unique_ptr<JsonoTrieShapePlan> BuildProjectShapePlan(const JsonoProjectBindData &bind_data, const JsonoView &view) {
	auto plan = make_uniq<JsonoTrieShapePlan>();
	ProjectShapeFieldPolicy field_policy {bind_data};
	JsonoTrieShapePlanAddReads(*plan, bind_data.trie, bind_data.fields, bind_data.shape_cover_nodes, view,
	                           field_policy);
	JsonoTrieShapePlanFinalize(*plan);
	return plan;
}

void ApplyProjectShapePlan(JsonoPathLocalState &lstate, const JsonoProjectBindData &bind_data,
                           const JsonoTrieShapePlan &plan, TextOutputPolicy::State &policy_state, const JsonoView &view,
                           idx_t row) {
	JsonoTrieShapePlanScanLengthOffsets(plan, view, lstate.project_shape_offsets);
	auto &offsets = lstate.project_shape_offsets;
	for (auto field_index : plan.null_fields) {
		TextOutputPolicy::NullLeaf(policy_state, field_index, view, row);
	}

	using WalkPolicy = ProjectTrieWalkPolicy<TextOutputPolicy>;
	JsonoTrieShapePlanApplyNullSubtrees<WalkPolicy>(bind_data.trie.nodes, policy_state, plan, view, row);
	JsonoTrieShapePlanApplyWalks<WalkPolicy>(bind_data.trie.nodes, lstate.project_rank_cache, policy_state, plan, view,
	                                         offsets, row);
}

void JsonoInternalProjectExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &expr = state.expr.Cast<BoundFunctionExpression>();
	auto &bind_data = expr.BindInfo()->Cast<JsonoProjectBindData>();
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<JsonoPathLocalState>();
	auto count = args.size();

	if (lstate.project_rank_cache.entries.empty()) {
		lstate.project_rank_cache.Init(bind_data.trie.nodes);
	}

	JsonoRowReader reader;
	reader.InitPointRead(args.data[0], count);

	result.SetVectorType(VectorType::FLAT_VECTOR);
	auto &children = StructVector::GetEntries(result);
	for (auto &child : children) {
		child.SetVectorType(VectorType::FLAT_VECTOR);
		// Zero-copy text values point into the input string_heap; keep its buffer alive per child.
		StringVector::AddHeapReference(child, reader.StringHeapVector());
	}

	TextOutputPolicy::State policy_state {lstate, reader, bind_data.fields, children};
	JsonoView view;
	for (idx_t row = 0; row < count; row++) {
		JsonoBlobRow blob;
		if (reader.Read(row, blob, view) != JsonoRowState::Value) {
			SetProjectRowNull(result, children, row);
			continue;
		}
		FlatVector::ValidityMutable(result).SetValid(row);
		// The window check runs before the lookup: a disable clears the entries, which would
		// dangle a plan pointer handed out for this row.
		lstate.project_shape_plans.EndOfWindowCheck();
		const JsonoTrieShapePlan *plan = nullptr;
		if (bind_data.shape_plan_eligible &&
		    blob.slots.GetSize() + blob.key_heap.GetSize() <= JSONO_TRIE_SHAPE_PLAN_MAX_SHAPE_BYTES) {
			uint64_t hash;
			if (lstate.project_shape_plans.CanLookup(blob, hash)) {
				plan = lstate.project_shape_plans.Find(hash, blob);
				if (!plan) {
					plan = lstate.project_shape_plans.Insert(hash, blob, BuildProjectShapePlan(bind_data, view));
				}
			}
		}
		if (plan) {
			ApplyProjectShapePlan(lstate, bind_data, *plan, policy_state, view, row);
		} else {
			WalkProjectTrie<TextOutputPolicy>(bind_data.trie, lstate.project_rank_cache, policy_state, view, row);
		}
	}
}

ScalarFunction MakeJsonoInternalProjectFunction(const LogicalType &return_type) {
	ScalarFunction fun("__jsono_internal_project", {JsonoType()}, return_type, JsonoInternalProjectExecute, nullptr,
	                   nullptr, JsonoPathLocalState::Init);
	fun.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	fun.SetFallible();
	fun.SetSerializeCallback(JsonoInternalSerializeUnsupported<BoundScalarFunction>);
	fun.SetDeserializeCallback(JsonoInternalDeserializeUnsupported<BoundScalarFunction>);
	return fun;
}

// Render a DOUBLE through jsono's own formatter — the shortest round-trippable decimal yyjson emits,
// byte-identical to to_json and a plain `->>`. A typed DOUBLE shred read by `->>` must use this, not
// DuckDB's native DOUBLE->VARCHAR cast: the cast switches to scientific notation at a different
// threshold (1e+16, 1e-07, 1e+308), which would make a double shred's `->>` text disagree with
// to_json for the same value. NULL propagates so the shred-read COALESCE falls back to a residual
// read for a row whose value stayed in the residual.
void JsonoInternalDoubleTextExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	(void)state;
	auto count = args.size();
	UnifiedVectorFormat in;
	args.data[0].ToUnifiedFormat(count, in);
	auto in_data = UnifiedVectorFormat::GetData<double>(in);
	result.SetVectorType(VectorType::FLAT_VECTOR);
	auto result_data = FlatVector::GetDataMutable<string_t>(result);
	auto &result_validity = FlatVector::ValidityMutable(result);
	std::string buf;
	for (idx_t row = 0; row < count; row++) {
		auto idx = in.sel->get_index(row);
		if (!in.validity.RowIsValid(idx)) {
			result_validity.SetInvalid(row);
			continue;
		}
		buf.clear();
		EmitDouble(in_data[idx], buf);
		result_data[row] = StringVector::AddString(result, buf.data(), buf.size());
	}
}

ScalarFunction MakeJsonoInternalDoubleTextFunction() {
	ScalarFunction fun("__jsono_internal_double_text", {LogicalType::DOUBLE}, LogicalType::VARCHAR,
	                   JsonoInternalDoubleTextExecute);
	fun.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	fun.SetFallible();
	fun.SetSerializeCallback(JsonoInternalSerializeUnsupported<BoundScalarFunction>);
	fun.SetDeserializeCallback(JsonoInternalDeserializeUnsupported<BoundScalarFunction>);
	return fun;
}

// __jsono_reconstruct(shredded) -> plain JSONO: the explicit, named form of the shredded->plain
// reconstruct a bind would otherwise hide inside an anonymous cast. The executor delegates to the
// shared JsonoReconstructToPlain overlay. The declared argument type is the exact shredded type of
// the wrapped expression, so no inner cast is added; the executor reads the actual vector type.
void JsonoReconstructInternalExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	(void)state;
	JsonoReconstructToPlain(args.data[0], args.size(), result);
}

ScalarFunction MakeJsonoReconstructFunction(const LogicalType &input_type) {
	ScalarFunction fun("__jsono_reconstruct", {input_type}, JsonoType(), JsonoReconstructInternalExecute);
	fun.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	fun.SetFallible();
	fun.SetSerializeCallback(JsonoInternalSerializeUnsupported<BoundScalarFunction>);
	fun.SetDeserializeCallback(JsonoInternalDeserializeUnsupported<BoundScalarFunction>);
	return fun;
}

void JsonoShreddedListsToJsonExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	(void)state;
	JsonoRenderShreddedListsToJson(args.data[0], args.size(), result);
}

ScalarFunction MakeJsonoShreddedListsToJsonFunction(const LogicalType &input_type) {
	ScalarFunction fun("__jsono_shredded_lists_to_json", {input_type}, LogicalType::JSON(),
	                   JsonoShreddedListsToJsonExecute);
	fun.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	fun.SetFallible();
	fun.SetSerializeCallback(JsonoInternalSerializeUnsupported<BoundScalarFunction>);
	fun.SetDeserializeCallback(JsonoInternalDeserializeUnsupported<BoundScalarFunction>);
	return fun;
}

void JsonoRestoreWrittenLanesExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	(void)state;
	JsonoRestoreWrittenLanes(args.data[0], args.size());
	result.Reference(args.data[0]);
}

// The shredded value with every lane holding the value its row wrote (JsonoRestoreWrittenLanes), for a plan that reads
// lane values as the column carries them over a column the statistics do not prove free of converted lanes.
ScalarFunction MakeJsonoRestoreWrittenLanesFunction(const LogicalType &input_type) {
	ScalarFunction fun("__jsono_internal_restore_written_lanes", {input_type}, input_type,
	                   JsonoRestoreWrittenLanesExecute);
	fun.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	fun.SetFallible();
	fun.SetSerializeCallback(JsonoInternalSerializeUnsupported<BoundScalarFunction>);
	fun.SetDeserializeCallback(JsonoInternalDeserializeUnsupported<BoundScalarFunction>);
	return fun;
}

idx_t ConservativePredicateRank(const JsonoMatchPredicate &predicate) {
	auto root_path = predicate.path.steps.size() <= 1;
	// A range comparison keeps a value interval, so it ranks with multi-value sets: less selective
	// than a point equality, evaluated later.
	auto wide_match = predicate.values.size() > 1 || predicate.comparison != ExpressionType::COMPARE_EQUAL;
	if (!root_path && !wide_match) {
		return 0;
	}
	if (!root_path) {
		return 1;
	}
	if (!wide_match) {
		return 2;
	}
	return 3;
}

void ApplyConservativePredicateOrder(vector<JsonoMatchPredicate> &predicates) {
	if (predicates.size() < 3) {
		return;
	}
	std::stable_sort(predicates.begin(), predicates.end(),
	                 [](const JsonoMatchPredicate &left, const JsonoMatchPredicate &right) {
		                 auto left_rank = ConservativePredicateRank(left);
		                 auto right_rank = ConservativePredicateRank(right);
		                 if (left_rank != right_rank) {
			                 return left_rank < right_rank;
		                 }
		                 if (left.path.steps.size() != right.path.steps.size()) {
			                 return left.path.steps.size() > right.path.steps.size();
		                 }
		                 return left.path.text < right.path.text;
	                 });
}

void JsonoInternalMatchExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &expr = state.expr.Cast<BoundFunctionExpression>();
	auto &bind_data = expr.BindInfo()->Cast<JsonoMatchBindData>();
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<JsonoPathLocalState>();
	auto count = args.size();

	JsonoRowReader reader;
	reader.InitPointRead(args.data[0], count);

	result.SetVectorType(VectorType::FLAT_VECTOR);
	auto result_data = FlatVector::GetDataMutable<bool>(result);
	JsonoView view;
	for (idx_t row = 0; row < count; row++) {
		lstate.locate_state.NextRow();
		result_data[row] = false;
		JsonoBlobRow blob;
		if (reader.Read(row, blob, view) != JsonoRowState::Value) {
			continue;
		}
		auto matches = true;
		for (auto &predicate : bind_data.predicates) {
			if (!PredicateMatches(lstate, reader, predicate, view)) {
				matches = false;
				break;
			}
		}
		result_data[row] = matches;
	}
}

ScalarFunction MakeJsonoInternalMatchFunction() {
	ScalarFunction fun("__jsono_internal_match", {JsonoType()}, LogicalType::BOOLEAN, JsonoInternalMatchExecute,
	                   nullptr, nullptr, JsonoPathLocalState::Init);
	fun.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	fun.SetFallible();
	fun.SetSerializeCallback(JsonoInternalSerializeUnsupported<BoundScalarFunction>);
	fun.SetDeserializeCallback(JsonoInternalDeserializeUnsupported<BoundScalarFunction>);
	return fun;
}

unique_ptr<Expression> MakeJsonoInternalMatchExpression(const JsonoRewriteGroup &group) {
	auto bind_data = make_uniq<JsonoMatchBindData>();
	auto predicates = group.predicates;
	ApplyConservativePredicateOrder(predicates);
	idx_t step_base = 0;
	for (auto predicate : predicates) {
		predicate.step_base = step_base;
		step_base += predicate.path.steps.size();
		bind_data->predicates.push_back(std::move(predicate));
	}
	vector<unique_ptr<Expression>> children;
	children.push_back(group.source->Copy());
	BoundScalarFunction bound_function(MakeJsonoInternalMatchFunction());
	bound_function.SetReturnType(LogicalType::BOOLEAN);
	return make_uniq<BoundFunctionExpression>(std::move(bound_function), std::move(children), std::move(bind_data));
}

idx_t FindRewriteGroup(vector<JsonoRewriteGroup> &groups, const Expression &source) {
	for (idx_t group_index = 0; group_index < groups.size(); group_index++) {
		if (groups[group_index].source->Equals(source)) {
			return group_index;
		}
	}
	return DConstants::INVALID_INDEX;
}

void RewriteFilter(ClientContext &context, LogicalFilter &filter) {
	vector<JsonoRewriteGroup> groups;
	for (idx_t expression_index = 0; expression_index < filter.expressions.size(); expression_index++) {
		JsonoRewritePredicate predicate;
		if (!TryReadPredicate(context, *filter.expressions[expression_index], predicate)) {
			continue;
		}
		predicate.expression_index = expression_index;
		auto group_index = FindRewriteGroup(groups, *predicate.source);
		if (group_index == DConstants::INVALID_INDEX) {
			JsonoRewriteGroup group;
			group.source = predicate.source;
			groups.push_back(std::move(group));
			group_index = groups.size() - 1;
		}
		groups[group_index].predicates.push_back(std::move(predicate.predicate));
		groups[group_index].expression_indexes.push_back(expression_index);
	}

	vector<reference<JsonoRewriteGroup>> rewrite_groups;
	vector<bool> replaced(filter.expressions.size(), false);
	for (auto &group : groups) {
		if (group.predicates.size() < 2) {
			continue;
		}
		rewrite_groups.push_back(group);
		for (auto expression_index : group.expression_indexes) {
			replaced[expression_index] = true;
		}
	}
	if (rewrite_groups.empty()) {
		return;
	}

	vector<unique_ptr<Expression>> expressions;
	for (idx_t expression_index = 0; expression_index < filter.expressions.size(); expression_index++) {
		if (!replaced[expression_index]) {
			expressions.push_back(std::move(filter.expressions[expression_index]));
		}
	}
	for (auto &group : rewrite_groups) {
		expressions.push_back(MakeJsonoInternalMatchExpression(group.get()));
	}
	filter.expressions = std::move(expressions);
}

idx_t FindProjectField(const vector<JsonoProjectField> &fields, const JsonoPathSpec &path) {
	for (idx_t field_index = 0; field_index < fields.size(); field_index++) {
		if (JsonoPathSpecEqual(fields[field_index].path, path)) {
			return field_index;
		}
	}
	return DConstants::INVALID_INDEX;
}

// A JSONO column read by constant-path extracts in the parent's expression lists, with the
// distinct paths collected in first-appearance order. The projector fuse fires when one
// column accumulates >=2 distinct paths.
struct JsonoProjectSource {
	ColumnBinding binding;
	LogicalType type;
	Identifier alias;
	vector<JsonoProjectField> fields;
};

void CollectProjectSources(ClientContext &context, Expression &expr, vector<JsonoProjectSource> &sources) {
	Expression *extract_source = nullptr;
	JsonoMatchPredicate predicate;
	if (TryReadJsonoExtractSource(context, expr, extract_source, predicate) &&
	    extract_source->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
		auto &column_ref = extract_source->Cast<BoundColumnRefExpression>();
		JsonoProjectSource *source = nullptr;
		for (auto &candidate : sources) {
			if (candidate.binding == column_ref.Binding()) {
				source = &candidate;
				break;
			}
		}
		if (!source) {
			sources.push_back(
			    JsonoProjectSource {column_ref.Binding(), column_ref.GetReturnType(), column_ref.GetAlias(), {}});
			source = &sources.back();
		}
		if (FindProjectField(source->fields, predicate.path) == DConstants::INVALID_INDEX) {
			JsonoProjectField field;
			field.name = "p" + std::to_string(source->fields.size());
			field.path = std::move(predicate.path);
			source->fields.push_back(std::move(field));
		}
		return;
	}
	ExpressionIterator::EnumerateChildren(expr,
	                                      [&](Expression &child) { CollectProjectSources(context, child, sources); });
}

idx_t FindBindingIndex(const vector<ColumnBinding> &bindings, const ColumnBinding &binding) {
	for (idx_t binding_index = 0; binding_index < bindings.size(); binding_index++) {
		if (bindings[binding_index] == binding) {
			return binding_index;
		}
	}
	return DConstants::INVALID_INDEX;
}

bool TryRewriteExtractExtremaAggregate(ClientContext &context, unique_ptr<Expression> &expr) {
	if (expr->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
		return false;
	}
	auto &aggregate = expr->Cast<BoundAggregateExpression>();
	if (aggregate.GetChildren().size() != 1 || aggregate.IsDistinct() || aggregate.GetFilter() ||
	    aggregate.GetOrderBys()) {
		return false;
	}
	JsonoExtremaKind kind;
	if (aggregate.Function().GetName() == "min") {
		kind = JsonoExtremaKind::Min;
	} else if (aggregate.Function().GetName() == "max") {
		kind = JsonoExtremaKind::Max;
	} else {
		return false;
	}
	if (aggregate.GetReturnType().id() != LogicalTypeId::VARCHAR) {
		return false;
	}
	Expression *extract_source = nullptr;
	JsonoMatchPredicate predicate;
	if (!TryReadJsonoExtractSource(context, *aggregate.GetChildren()[0], extract_source, predicate) ||
	    extract_source->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
		return false;
	}

	auto alias = expr->GetAlias();
	vector<unique_ptr<Expression>> children;
	children.push_back(std::move(aggregate.GetChildrenMutable()[0]));
	auto replacement = make_uniq<BoundAggregateExpression>(
	    BoundAggregateFunction(MakeJsonoVarcharExtremaAggregate(kind)), std::move(children), nullptr,
	    make_uniq<JsonoExtremaAggregateBindData>(kind), AggregateType::NON_DISTINCT);
	replacement->SetAlias(std::move(alias));
	expr = std::move(replacement);
	return true;
}

bool RewriteExtractExtremaAggregates(ClientContext &context, LogicalAggregate &aggregate) {
	auto rewritten = false;
	for (auto &expr : aggregate.expressions) {
		if (TryRewriteExtractExtremaAggregate(context, expr)) {
			rewritten = true;
		}
	}
	if (rewritten) {
		aggregate.ResolveOperatorTypes();
	}
	return rewritten;
}

struct JsonoProjectRewriteState {
	ClientContext &context;
	ColumnBinding source_binding;
	LogicalType source_type;
	Identifier source_alias;
	vector<ColumnBinding> child_bindings;
	vector<LogicalType> child_types;
	vector<JsonoProjectField> fields;
	LogicalType struct_type;
	ColumnBinding struct_binding;
	TableIndex projection_index;
};

unique_ptr<Expression> MakeStructExtractAtExpression(JsonoProjectRewriteState &state, idx_t field_index,
                                                     const Identifier &alias) {
	vector<unique_ptr<Expression>> children;
	children.push_back(
	    make_uniq<BoundColumnRefExpression>("__jsono_internal_project", state.struct_type, state.struct_binding));
	children.push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(int64_t(field_index + 1))));
	FunctionBinder function_binder(state.context);
	auto result = function_binder.BindScalarFunction(StructExtractAtFun::GetFunction(), std::move(children));
	result->SetAlias(alias);
	return result;
}

void RewriteProjectExpression(unique_ptr<Expression> &expr, JsonoProjectRewriteState &state) {
	Expression *extract_source = nullptr;
	JsonoMatchPredicate predicate;
	if (TryReadJsonoExtractSource(state.context, *expr, extract_source, predicate) &&
	    extract_source->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
	    extract_source->Cast<BoundColumnRefExpression>().Binding() == state.source_binding) {
		auto field_index = FindProjectField(state.fields, predicate.path);
		if (field_index == DConstants::INVALID_INDEX) {
			throw InternalException("JSONO projector rewrite missing collected field for path '%s'",
			                        predicate.path.text);
		}
		auto alias = expr->GetAlias();
		expr = MakeStructExtractAtExpression(state, field_index, alias);
		return;
	}
	if (expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
		auto &bound_column_ref = expr->Cast<BoundColumnRefExpression>();
		auto binding_index = FindBindingIndex(state.child_bindings, bound_column_ref.Binding());
		if (binding_index != DConstants::INVALID_INDEX) {
			bound_column_ref.BindingMutable() = ColumnBinding(state.projection_index, ProjectionIndex(binding_index));
			bound_column_ref.SetReturnType(state.child_types[binding_index]);
		}
		return;
	}
	ExpressionIterator::EnumerateChildren(
	    *expr, [&](unique_ptr<Expression> &child) { RewriteProjectExpression(child, state); });
}

unique_ptr<Expression> MakeJsonoInternalProjectExpression(JsonoProjectRewriteState &state) {
	auto bind_data = make_uniq<JsonoProjectBindData>();
	for (auto field : state.fields) {
		bind_data->fields.push_back(std::move(field));
	}
	bind_data->BuildTrie();
	child_list_t<LogicalType> child_types;
	for (auto &field : bind_data->fields) {
		child_types.push_back(make_pair(Identifier(field.name), LogicalType::VARCHAR));
	}
	state.struct_type = LogicalType::STRUCT(child_types);

	vector<unique_ptr<Expression>> children;
	children.push_back(
	    make_uniq<BoundColumnRefExpression>(state.source_alias, state.source_type, state.source_binding));
	BoundScalarFunction bound_function(MakeJsonoInternalProjectFunction(state.struct_type));
	bound_function.SetReturnType(state.struct_type);
	return make_uniq<BoundFunctionExpression>(std::move(bound_function), std::move(children), std::move(bind_data));
}

// Insert one __jsono_internal_project STRUCT projection between `parent` and its child, then
// rewrite every JSONO `->>` in the parent's expression lists to a cheap struct_extract over
// that single shared pass: the shared header-parse/root-layout read is paid once per row
// instead of once per extracted path. Fires for any parent that reads >=2 distinct constant
// `->>` paths off the same JSONO column: a grouped aggregate (groups + aggregate args) or a
// plain projection (select/order-after-filter or bare filterless multi-extract). When the
// child is a filter the struct sits above it, so it materializes only surviving rows.
bool RewriteJsonoProjector(OptimizerExtensionInput &input, LogicalOperator &parent,
                           const vector<vector<unique_ptr<Expression>> *> &expression_lists) {
	if (parent.children.size() != 1) {
		return false;
	}
	vector<JsonoProjectSource> sources;
	for (auto *expression_list : expression_lists) {
		for (auto &expression : *expression_list) {
			CollectProjectSources(input.context, *expression, sources);
		}
	}
	JsonoProjectSource *source = nullptr;
	for (auto &candidate : sources) {
		if (candidate.fields.size() >= 2) {
			source = &candidate;
			break;
		}
	}
	if (!source) {
		return false;
	}

	auto &child = *parent.children[0];
	child.ResolveOperatorTypes();
	auto child_bindings = child.GetColumnBindings();
	if (FindBindingIndex(child_bindings, source->binding) == DConstants::INVALID_INDEX) {
		return false;
	}
	JsonoProjectRewriteState state {input.context,
	                                source->binding,
	                                source->type,
	                                source->alias,
	                                std::move(child_bindings),
	                                child.types,
	                                std::move(source->fields),
	                                LogicalType::INVALID,
	                                ColumnBinding(),
	                                input.optimizer.binder.GenerateTableIndex()};
	if (state.child_bindings.size() != state.child_types.size()) {
		throw InternalException("JSONO projector rewrite saw mismatched child bindings and types");
	}

	vector<unique_ptr<Expression>> projection_expressions;
	projection_expressions.reserve(state.child_bindings.size() + 1);
	for (idx_t column_index = 0; column_index < state.child_bindings.size(); column_index++) {
		projection_expressions.push_back(
		    make_uniq<BoundColumnRefExpression>(state.child_types[column_index], state.child_bindings[column_index]));
	}
	state.struct_binding = ColumnBinding(state.projection_index, ProjectionIndex(projection_expressions.size()));
	projection_expressions.push_back(MakeJsonoInternalProjectExpression(state));

	for (auto *expression_list : expression_lists) {
		for (auto &expression : *expression_list) {
			RewriteProjectExpression(expression, state);
		}
	}

	auto projection = make_uniq<LogicalProjection>(state.projection_index, std::move(projection_expressions));
	if (child.has_estimated_cardinality) {
		projection->SetEstimatedCardinality(child.estimated_cardinality);
	}
	projection->children.push_back(std::move(parent.children[0]));
	projection->ResolveOperatorTypes();
	parent.children[0] = std::move(projection);
	parent.ResolveOperatorTypes();
	return true;
}

bool RewriteAggregateProjector(OptimizerExtensionInput &input, LogicalAggregate &aggregate) {
	return RewriteJsonoProjector(input, aggregate, {&aggregate.groups, &aggregate.expressions});
}

bool RewriteProjectionProjector(OptimizerExtensionInput &input, LogicalProjection &projection) {
	return RewriteJsonoProjector(input, projection, {&projection.expressions});
}

//===--------------------------------------------------------------------===//
// Lambda bodies
//
// ExpressionIterator does not enter a lambda body, so a walk over the plan's expressions misses what a lambda function
// evaluates per element or per row. The body that runs is a copy in the function's bind data; the
// BoundLambdaExpression among its arguments holds another, which plan serialization writes too, so a change to the
// body reaches both. References in a body index the lambda's input chunk rather than an operator's columns, so no
// statistics proof keyed by column binding applies inside it.
//===--------------------------------------------------------------------===//

// Whether `function` serializes its bind data with the callback of the system function `name`, read off its catalog
// entry: the callbacks live in core_functions, which jsono does not link.
bool SerializesLike(ClientContext &context, const BoundFunctionExpression &function, const char *name) {
	auto &catalog = Catalog::GetSystemCatalog(context);
	auto entry =
	    catalog.GetEntry<ScalarFunctionCatalogEntry>(context, DEFAULT_SCHEMA, name, OnEntryNotFound::RETURN_NULL);
	return entry && function.Function().GetSerializeCallback() ==
	                    entry->functions.GetFunctionByOffset(0)->GetSerializeCallback();
}

// A call of list_transform, list_filter, list_reduce or an alias: its bind data is a ListLambdaBindData, which its
// serialize callback reads. The copy in the bind data is the body that runs, and the argument gets a copy of it.
void VisitListLambdaBody(BoundFunctionExpression &function,
                         const std::function<void(unique_ptr<Expression> &body)> &callback) {
	auto &binding = function.BindInfoMutable()->Cast<ListLambdaBindData>();
	// A NULL list argument binds no body.
	if (!binding.lambda_expr) {
		return;
	}
	callback(binding.lambda_expr);
	for (auto &child : function.GetChildrenMutable()) {
		if (child->GetExpressionClass() == ExpressionClass::BOUND_LAMBDA) {
			child->Cast<BoundLambdaExpression>().LambdaExprMutable() = binding.lambda_expr->Copy();
		}
	}
}

// A call of invoke: its bind data is private to DuckDB, and binding builds it from the BoundLambdaExpression argument,
// so the body is visited there and the call bound again. After binding a call, the binder appends the parameters of
// the enclosing lambdas and the values the body captures behind the SQL arguments, whose count the bound function
// keeps as its logical arguments; the appended ones are set aside around the rebind, which counts the arguments.
void VisitInvokeBody(ClientContext &context, BoundFunctionExpression &function,
                     const std::function<void(unique_ptr<Expression> &body)> &callback) {
	auto &children = function.GetChildrenMutable();
	callback(children[0]->Cast<BoundLambdaExpression>().LambdaExprMutable());
	auto sql_count = function.Function().GetLogicalArguments().size();
	vector<unique_ptr<Expression>> arguments;
	for (idx_t i = 0; i < sql_count; i++) {
		arguments.push_back(std::move(children[i]));
	}
	auto rebound = FunctionBinder(context).BindScalarFunction(function.Function().GetDefinition(), std::move(arguments),
	                                                          function.IsOperator());
	auto &rebound_function = rebound->Cast<BoundFunctionExpression>();
	for (idx_t i = 0; i < sql_count; i++) {
		children[i] = std::move(rebound_function.GetChildrenMutable()[i]);
	}
	function.FunctionMutable() = rebound_function.Function();
	function.BindInfoMutable() = std::move(rebound_function.BindInfoMutable());
}

bool HoldsJsono(const LogicalType &type) {
	return TypeVisitor::Contains(
	    type, [](const LogicalType &child) { return IsJsonoType(child) || IsShreddedJsonoType(child); });
}

// Whether `expr`, the bodies of lambdas within it included, has a value of a JSONO type anywhere, or of a type that
// carries the layout anchor with a malformed lane name, whose reads the rewrites refuse.
bool HasJsonoValue(const Expression &expr) {
	auto jsono_or_malformed = [](const LogicalType &type) {
		JsonoLayoutType layout;
		return MatchJsonoLayoutType(type, layout) == JsonoLayoutMatch::Current || layout.lane_name_malformed;
	};
	if (TypeVisitor::Contains(expr.GetReturnType(), jsono_or_malformed)) {
		return true;
	}
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_LAMBDA) {
		return HasJsonoValue(*expr.Cast<BoundLambdaExpression>().LambdaExpr());
	}
	bool found = false;
	ExpressionIterator::EnumerateChildren(expr,
	                                      [&](const Expression &child) { found = found || HasJsonoValue(child); });
	return found;
}

// Calls `callback` on the body of `expr` when it calls list_transform, list_filter, list_reduce, an alias of one of
// them or invoke, and keeps the call's copies of the body in step; another lambda function's bind data is unknown, so
// its call is left alone. The passes
// over a body change only expressions over such values, and keeping the copies in step costs a copy of the body or a
// rebind, so a call with no JSONO value in it is left alone.
void VisitLambdaBody(ClientContext &context, Expression &expr,
                     const std::function<void(unique_ptr<Expression> &body)> &callback) {
	if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
		return;
	}
	auto &function = expr.Cast<BoundFunctionExpression>();
	if (!function.Function().HasBindLambdaCallback()) {
		return;
	}
	// The body's own types decide: the binder appends the enclosing lambdas' parameters to every call within them.
	bool has_jsono_value = false;
	for (auto &child : function.GetChildren()) {
		has_jsono_value =
		    has_jsono_value || (child->GetExpressionClass() == ExpressionClass::BOUND_LAMBDA && HasJsonoValue(*child));
	}
	if (!has_jsono_value) {
		return;
	}
	if (SerializesLike(context, function, "list_transform")) {
		VisitListLambdaBody(function, callback);
	} else if (SerializesLike(context, function, "invoke")) {
		VisitInvokeBody(context, function, callback);
	}
}

void EnumerateChildrenAndLambdaBody(ClientContext &context, Expression &expr,
                                    const std::function<void(unique_ptr<Expression> &child)> &callback) {
	ExpressionIterator::EnumerateChildren(expr, callback);
	VisitLambdaBody(context, expr, callback);
}

//===--------------------------------------------------------------------===//
// Shredded JSONO transparency
//
// A shredded JSONO column reaches the binder as a plain STRUCT: a `jsono` layout field wrapping a
// six-blob `body$2` and a sibling `shreds$2` struct of typed columns, each named by the encoding of
// its path (each a bare scalar lane or a LIST, with the per-row divert bits in the spill bitmap). No implicit cast
// turns that struct into JSONO, so a bare `j->>'path'` / `to_json(j)` binds to core json's STRUCT->JSON path, which
// serializes the raw struct (wrong: leaks the blobs, never reads the value). This pre-optimize pass rewrites those
// bound expressions off the shred manifest carried in the column type itself:
//   - `->>`/json_extract_string on a shred path -> struct_extract of the shred column.
//     The shred already holds the extracted text, so this skips the JSONO parse and
//     lets projection/row-group pruning act on the shred column directly.
//   - any CAST(shredded->JSON) and to_json(shredded) -> reconstruct(col->JSONO)::JSON,
//     which reconstructs the authoritative value from the residual and shreds. Because
//     a non-shred extract's inner cast is rewritten too, correctness never depends on a
//     path being shredded; shreds are purely a fast path.
//   - a container cast with a shredded value where the target puts JSON -> the same cast through
//     plain JSONO at that place (PlainAtJsonPlaces).
//   - a value that core json serializes itself (a container cast to JSON, an argument of to_json, json_array, ...)
//     with a JSONO value inside, plain or shredded -> the value cast to JSON at those places first
//     (JsonAtJsonoPlaces): core json's own type walk never asks the cast registry, so it would render the layout.
// The pass rewrites lambda bodies too, without the statistics proofs.
//===--------------------------------------------------------------------===//

bool IsJsonTextType(const LogicalType &type) {
	return type == LogicalType::JSON();
}

LogicalType PlainAtJsonPlaces(ClientContext &context, const LogicalType &source, const LogicalType &target);

// The member of the UNION `target` that DuckDB casts a whole value of type `source` into, as BindToUnionMemberCast
// picks it: the member with the lowest implicit cast cost. Unset when no member qualifies or several share the lowest
// cost.
optional_idx UnionMemberOf(ClientContext &context, const LogicalType &source, const LogicalType &target) {
	auto &casts = CastFunctionSet::Get(context);
	optional_idx best;
	int64_t best_cost = NumericLimits<int64_t>::Maximum();
	bool ambiguous = false;
	for (idx_t i = 0; i < UnionType::GetMemberCount(target); i++) {
		auto cost = casts.ImplicitCastCost(nullptr, source, UnionType::GetMemberType(target, i));
		if (cost < 0 || cost > best_cost) {
			continue;
		}
		ambiguous = cost == best_cost;
		best_cost = cost;
		best = i;
	}
	return ambiguous ? optional_idx() : best;
}

// A whole value of type `source` cast into the UNION `target`. DuckDB picks the member again for the plain type, by its
// own implicit cast costs, so the plain type is kept only where it picks the same member: plain JSONO casts to JSON
// only explicitly, and a value cast whole into a JSON member keeps core json's conversion.
LogicalType PlainAtUnionMember(ClientContext &context, const LogicalType &source, const LogicalType &target) {
	auto member = UnionMemberOf(context, source, target);
	if (!member.IsValid()) {
		return source;
	}
	auto plain = PlainAtJsonPlaces(context, source, UnionType::GetMemberType(target, member.GetIndex()));
	return UnionMemberOf(context, plain, target) == member ? plain : source;
}

// The container `source` with each child type replaced by PlainAtJsonPlaces against its target, given as (source
// child, target child) pairs; `rebuild` makes the container from child types.
template <class REBUILD>
LogicalType PlainAtJsonPlacesOfChildren(ClientContext &context, const LogicalType &source,
                                        const vector<pair<LogicalType, LogicalType>> &children, REBUILD &&rebuild) {
	vector<LogicalType> plain;
	bool changed = false;
	for (auto &child : children) {
		plain.push_back(PlainAtJsonPlaces(context, child.first, child.second));
		changed = changed || plain.back() != child.first;
	}
	return changed ? rebuild(std::move(plain)) : source;
}

// `source` with plain JSONO at each place where it holds a shredded value and a cast to `target` puts JSON. Places pair
// up as DuckDB's default casts pair them: LIST and ARRAY element with element; MAP key with key and value with value;
// STRUCT and TUPLE fields as StructBoundCastData::GetFieldMapping matches them; each STRUCT field with the value of a
// MAP; UNION members by name when the target names every source member; and a whole value cast into a UNION, a UNION
// missing a member included, with the member UnionMemberOf picks (PlainAtUnionMember). A STRUCT laid out as the target
// UNION, which DuckDB casts as its tag and members, has no such place.
LogicalType PlainAtJsonPlaces(ClientContext &context, const LogicalType &source, const LogicalType &target) {
	if (target.id() == LogicalTypeId::UNION && source.id() != LogicalTypeId::UNION &&
	    source.id() != LogicalTypeId::SQLNULL && source.id() != LogicalTypeId::VARIANT &&
	    !StructToUnionCast::AllowImplicitCastFromStruct(source, target)) {
		return PlainAtUnionMember(context, source, target);
	}
	if (IsShreddedJsonoType(source)) {
		return IsJsonTextType(target) ? JsonoType() : source;
	}
	switch (source.id()) {
	case LogicalTypeId::LIST:
	case LogicalTypeId::ARRAY: {
		if (target.id() != LogicalTypeId::LIST && target.id() != LogicalTypeId::ARRAY) {
			return source;
		}
		auto element_type = [](const LogicalType &type) -> const LogicalType & {
			return type.id() == LogicalTypeId::LIST ? ListType::GetChildType(type) : ArrayType::GetChildType(type);
		};
		return PlainAtJsonPlacesOfChildren(
		    context, source, {{element_type(source), element_type(target)}}, [&](vector<LogicalType> types) {
			    return source.id() == LogicalTypeId::LIST ? LogicalType::LIST(types[0])
			                                              : LogicalType::ARRAY(types[0], ArrayType::GetSize(source));
		    });
	}
	case LogicalTypeId::MAP: {
		if (target.id() != LogicalTypeId::MAP) {
			return source;
		}
		return PlainAtJsonPlacesOfChildren(
		    context, source,
		    {{MapType::KeyType(source), MapType::KeyType(target)},
		     {MapType::ValueType(source), MapType::ValueType(target)}},
		    [](vector<LogicalType> types) { return LogicalType::MAP(types[0], types[1]); });
	}
	case LogicalTypeId::STRUCT:
	case LogicalTypeId::TUPLE: {
		auto &fields = StructType::GetChildTypes(source);
		vector<idx_t> source_indexes;
		vector<pair<LogicalType, LogicalType>> children;
		if (StructType::IsStruct(target)) {
			auto mapping = StructBoundCastData::GetFieldMapping(source, target);
			if (mapping.kind != StructCastFieldMapping::MatchKind::VALID) {
				return source;
			}
			auto &target_fields = StructType::GetChildTypes(target);
			for (idx_t i = 0; i < mapping.source_indexes.size(); i++) {
				source_indexes.push_back(mapping.source_indexes[i]);
				children.emplace_back(fields[mapping.source_indexes[i]].second,
				                      target_fields[mapping.target_indexes[i]].second);
			}
		} else if (target.id() == LogicalTypeId::MAP && source.id() == LogicalTypeId::STRUCT) {
			for (idx_t i = 0; i < fields.size(); i++) {
				source_indexes.push_back(i);
				children.emplace_back(fields[i].second, MapType::ValueType(target));
			}
		} else {
			return source;
		}
		// LogicalType::STRUCT makes a TUPLE of unnamed fields, so the source's kind is kept.
		return PlainAtJsonPlacesOfChildren(context, source, children, [&](vector<LogicalType> types) {
			auto rebuilt = fields;
			for (idx_t i = 0; i < source_indexes.size(); i++) {
				rebuilt[source_indexes[i]].second = std::move(types[i]);
			}
			return LogicalType::STRUCT(std::move(rebuilt));
		});
	}
	case LogicalTypeId::UNION: {
		if (target.id() != LogicalTypeId::UNION) {
			return source;
		}
		auto members = UnionType::CopyMemberTypes(source);
		vector<pair<LogicalType, LogicalType>> children;
		for (auto &member : members) {
			optional_idx target_member;
			for (idx_t i = 0; i < UnionType::GetMemberCount(target); i++) {
				if (UnionType::GetMemberName(target, i) == member.first) {
					target_member = i;
					break;
				}
			}
			if (!target_member.IsValid()) {
				// DuckDB casts the whole value into one member instead.
				return PlainAtUnionMember(context, source, target);
			}
			children.emplace_back(member.second, UnionType::GetMemberType(target, target_member.GetIndex()));
		}
		return PlainAtJsonPlacesOfChildren(context, source, children, [&](vector<LogicalType> types) {
			auto rebuilt = members;
			for (idx_t i = 0; i < rebuilt.size(); i++) {
				rebuilt[i].second = std::move(types[i]);
			}
			return LogicalType::UNION(std::move(rebuilt));
		});
	}
	default:
		return source;
	}
}

// `type` with JSON at each place that holds a JSONO value, plain or shredded.
LogicalType JsonAtJsonoPlaces(const LogicalType &type) {
	return TypeVisitor::VisitReplace(type, [](const LogicalType &place) {
		JsonoLayoutType layout;
		return TryParseJsonoLayoutType(place, layout) ? LogicalType::JSON() : place;
	});
}

// The overload of core json behind the system function `name`: the one whose first parameter takes ANY. jsono's own
// overloads take its type, and registration refuses a second overload with the signature of an existing one.
shared_ptr<const ScalarFunction> CoreJsonOverload(ClientContext &context, const Identifier &name) {
	auto &catalog = Catalog::GetSystemCatalog(context);
	auto entry = catalog.GetEntry<ScalarFunctionCatalogEntry>(
	    context, QualifiedName(catalog.GetName(), DEFAULT_SCHEMA, name), OnEntryNotFound::RETURN_NULL);
	if (!entry) {
		return nullptr;
	}
	for (auto &overload : entry->functions.functions) {
		auto &signature = overload->GetSignature();
		if (signature.GetParameterCount() > 0 && signature.GetParameter(0).GetType().id() == LogicalTypeId::ANY) {
			return overload;
		}
	}
	return nullptr;
}

// Whether `function` calls a core json function that serializes an argument of any type, recognized by the bind
// callback of its core json overload: jsono's own `to_json` and `json_quote` overloads have none.
// `__internal_json_copy_to_json` and `__internal_json_copy_to_geojson` carry the rows of COPY ... (FORMAT JSON) and
// (FORMAT GEOJSON); COPY builds their calls outside the catalog, from the same function.
bool IsCoreJsonSerializer(ClientContext &context, const BoundFunctionExpression &function) {
	auto &name = function.Function().GetName().GetIdentifierName();
	auto bind = function.Function().GetBindCallback();
	if (!bind || !(name == "to_json" || name == "json_quote" || name == "json_array" || name == "json_object" ||
	               name == "array_to_json" || name == "row_to_json" || name == "__internal_json_copy_to_json" ||
	               name == "__internal_json_copy_to_geojson")) {
		return false;
	}
	auto overload = CoreJsonOverload(context, function.Function().GetName());
	return overload && overload->GetBindCallback() == bind;
}

struct JsonoShred {
	idx_t child_index; // index inside the layout's `.shreds` struct
	LogicalType type;
	vector<PathStep> steps;
};

// The shreds of a shredded layout, each named by the encoding of its path. A shred may be typed (a hot
// number stored as BIGINT/DOUBLE), so the type is carried: the `->>` text contract reads the shred
// and casts it to VARCHAR, while reconstruction injects it back at its JSON type. child_index is the
// shred's 0-based position over the shred set (`shreds` struct field 1 + child_index, after the
// marker; see ShredExtract).
vector<JsonoShred> CollectShreddedShreds(const LogicalType &shredded) {
	vector<JsonoShred> shreds;
	JsonoLayoutType layout;
	if (!TryParseJsonoLayoutType(shredded, layout)) {
		return shreds;
	}
	for (idx_t i = 0; i < layout.shreds.size(); i++) {
		auto &name = layout.shreds[i].first.GetIdentifierName();
		vector<PathStep> steps = ShredNamePath(name, "__jsono_shredded_shred");
		// The premise EmitShredRead's soft-residual fallback and the per-lane no-NULL totality proof
		// both rest on: a lane in the type carries the values of ITS OWN path, so a path that IS a lane
		// cannot have been narrowed away. The codec is what makes that structural rather than a
		// convention — encode and decode are inverse, so a name cannot name one path and hold another.
		// Assert the bijection here, at the one bind-time gate the whole rewrite layer reads its lanes
		// through, so a codec regression surfaces in the relassert build instead of as a silently
		// misfiled value. No runtime gate: every honest read would pay for it.
		D_ASSERT(JsonoEncodeLaneName(steps) == name);
		shreds.push_back(JsonoShred {i, layout.shreds[i].second, std::move(steps)});
	}
	return shreds;
}

struct JsonoShreddedKeysEntry {
	idx_t signature_index;
	string key;
};

struct JsonoShreddedArrayLengthBindData : public FunctionData {
	shared_ptr<const vector<JsonoShredSignature>> signatures;
	unique_ptr<JsonoPathSpec> path;

	unique_ptr<FunctionData> Copy() const override {
		auto result = make_uniq<JsonoShreddedArrayLengthBindData>();
		result->signatures = signatures;
		if (path) {
			result->path = make_uniq<JsonoPathSpec>(*path);
		}
		return std::move(result);
	}

	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<JsonoShreddedArrayLengthBindData>();
		if (bool(path) != bool(other.path)) {
			return false;
		}
		if (path && !JsonoPathSpecEqual(*path, *other.path)) {
			return false;
		}
		if (signatures->size() != other.signatures->size()) {
			return false;
		}
		for (idx_t i = 0; i < signatures->size(); i++) {
			auto &left = (*signatures)[i];
			auto &right = (*other.signatures)[i];
			if (left.path != right.path || left.type != right.type || left.subfields != right.subfields) {
				return false;
			}
		}
		return true;
	}
};

struct JsonoShreddedKeysBindData : public FunctionData {
	shared_ptr<const vector<JsonoShredSignature>> signatures;
	vector<JsonoShreddedKeysEntry> top_level_scalar_shreds;
	vector<idx_t> manifest_order;
	vector<idx_t> key_order;

	unique_ptr<FunctionData> Copy() const override {
		auto result = make_uniq<JsonoShreddedKeysBindData>();
		result->signatures = signatures;
		result->top_level_scalar_shreds = top_level_scalar_shreds;
		result->manifest_order = manifest_order;
		result->key_order = key_order;
		return std::move(result);
	}

	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<JsonoShreddedKeysBindData>();
		if ((signatures == nullptr) != (other.signatures == nullptr)) {
			return false;
		}
		if (top_level_scalar_shreds.size() != other.top_level_scalar_shreds.size() ||
		    manifest_order != other.manifest_order || key_order != other.key_order) {
			return false;
		}
		for (idx_t i = 0; i < top_level_scalar_shreds.size(); i++) {
			if (top_level_scalar_shreds[i].signature_index != other.top_level_scalar_shreds[i].signature_index ||
			    top_level_scalar_shreds[i].key != other.top_level_scalar_shreds[i].key) {
				return false;
			}
		}
		if (signatures == nullptr) {
			return true;
		}
		if (signatures->size() != other.signatures->size()) {
			return false;
		}
		for (idx_t i = 0; i < signatures->size(); i++) {
			auto &left = (*signatures)[i];
			auto &right = (*other.signatures)[i];
			if (left.path != right.path || left.type != right.type || left.subfields != right.subfields) {
				return false;
			}
		}
		return true;
	}
};

unique_ptr<JsonoShreddedKeysBindData> BuildJsonoShreddedKeysBindData(const LogicalType &shredded) {
	auto result = make_uniq<JsonoShreddedKeysBindData>();
	auto signatures = make_shared_ptr<vector<JsonoShredSignature>>();
	JsonoBuildShredSignatures(shredded, *signatures);
	result->signatures = std::move(signatures);
	for (auto &shred : CollectShreddedShreds(shredded)) {
		if (shred.steps.size() == 1 && shred.steps[0].kind == PathStepKind::Key && !IsShredListType(shred.type)) {
			result->top_level_scalar_shreds.push_back(JsonoShreddedKeysEntry {shred.child_index, shred.steps[0].key});
		}
	}
	result->manifest_order.resize(result->top_level_scalar_shreds.size());
	result->key_order.resize(result->top_level_scalar_shreds.size());
	for (idx_t i = 0; i < result->top_level_scalar_shreds.size(); i++) {
		result->manifest_order[i] = i;
		result->key_order[i] = i;
	}
	std::sort(result->manifest_order.begin(), result->manifest_order.end(), [&](idx_t left, idx_t right) {
		auto &left_path = (*result->signatures)[result->top_level_scalar_shreds[left].signature_index].path;
		auto &right_path = (*result->signatures)[result->top_level_scalar_shreds[right].signature_index].path;
		return CompareJsonoKeys(nonstd::string_view(left_path.data(), left_path.size()),
		                        nonstd::string_view(right_path.data(), right_path.size())) < 0;
	});
	std::sort(result->key_order.begin(), result->key_order.end(), [&](idx_t left, idx_t right) {
		auto &left_key = result->top_level_scalar_shreds[left].key;
		auto &right_key = result->top_level_scalar_shreds[right].key;
		return CompareJsonoKeys(nonstd::string_view(left_key.data(), left_key.size()),
		                        nonstd::string_view(right_key.data(), right_key.size())) < 0;
	});
	return result;
}

void AppendJsonoShreddedKey(Vector &result, idx_t &length, nonstd::string_view key) {
	auto child_row = ListVector::GetListSize(result) + length;
	EnsureListCapacity(result, child_row + 1);
	auto &child = ListVector::GetEntry(result);
	FlatVector::GetDataMutable<string_t>(child)[child_row] = StringVector::AddString(child, key.data(), key.size());
	length++;
}

void JsonoInternalShreddedKeysExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &expr = state.expr.Cast<BoundFunctionExpression>();
	auto &bind_data = expr.BindInfo()->Cast<JsonoShreddedKeysBindData>();
	auto count = args.size();
	// The key list does not depend on lane values, so a lane DuckDB converted after the write passes.
	JsonoRowReader reader;
	reader.InitRetyped(args.data[0], count, bind_data.signatures);

	result.SetVectorType(VectorType::FLAT_VECTOR);
	ListVector::SetListSize(result, 0);
	vector<bool> active(bind_data.top_level_scalar_shreds.size());
	JsonoView view;
	for (idx_t row = 0; row < count; row++) {
		JsonoBlobRow blob;
		if (reader.Read(row, blob, view) != JsonoRowState::Value) {
			SetListRowNull(result, row);
			continue;
		}
		if (SlotTag(view.SlotAt(0)) != tag::OBJ_START) {
			SetListRowNull(result, row);
			continue;
		}

		std::fill(active.begin(), active.end(), false);
		auto &manifest = reader.RowManifest(view);
		for (auto &entry : manifest) {
			auto position = std::lower_bound(
			    bind_data.manifest_order.begin(), bind_data.manifest_order.end(), entry.path,
			    [&](idx_t index, nonstd::string_view path) {
				    auto &candidate =
				        (*bind_data.signatures)[bind_data.top_level_scalar_shreds[index].signature_index].path;
				    return CompareJsonoKeys(nonstd::string_view(candidate.data(), candidate.size()), path) < 0;
			    });
			if (position != bind_data.manifest_order.end()) {
				auto index = *position;
				auto &candidate =
				    (*bind_data.signatures)[bind_data.top_level_scalar_shreds[index].signature_index].path;
				if (entry.path == nonstd::string_view(candidate.data(), candidate.size())) {
					active[index] = true;
				}
			}
		}

		auto layout = ReadObjectLayout(view, 0);
		auto start = ListVector::GetListSize(result);
		idx_t length = 0;
		idx_t residual_index = 0;
		idx_t shred_index = 0;
		while (residual_index < layout.key_count || shred_index < bind_data.key_order.size()) {
			while (shred_index < bind_data.key_order.size() && !active[bind_data.key_order[shred_index]]) {
				shred_index++;
			}
			if (residual_index == layout.key_count && shred_index == bind_data.key_order.size()) {
				break;
			}
			nonstd::string_view residual_key;
			if (residual_index < layout.key_count) {
				auto key_slot = view.SlotAt(layout.key_start + residual_index);
				if (SlotTag(key_slot) != tag::KEY) {
					throw InvalidInputException("malformed JSONO: object key slot expected");
				}
				residual_key = view.KeyAt(SlotPayload(key_slot));
			}
			nonstd::string_view shred_key;
			if (shred_index < bind_data.key_order.size()) {
				auto &key = bind_data.top_level_scalar_shreds[bind_data.key_order[shred_index]].key;
				shred_key = nonstd::string_view(key.data(), key.size());
			}
			if (residual_index == layout.key_count ||
			    (shred_index < bind_data.key_order.size() && CompareJsonoKeys(shred_key, residual_key) < 0)) {
				AppendJsonoShreddedKey(result, length, shred_key);
				shred_index++;
			} else {
				AppendJsonoShreddedKey(result, length, residual_key);
				residual_index++;
				if (shred_index < bind_data.key_order.size() && CompareJsonoKeys(shred_key, residual_key) == 0) {
					shred_index++;
				}
			}
		}
		FinishListRow(result, row, start, length);
	}
}

ScalarFunction MakeJsonoInternalShreddedKeysFunction() {
	ScalarFunction fun("__jsono_internal_shredded_keys", {JsonoType()}, LogicalType::LIST(LogicalType::VARCHAR),
	                   JsonoInternalShreddedKeysExecute);
	fun.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	fun.SetFallible();
	fun.SetSerializeCallback(JsonoInternalSerializeUnsupported<BoundScalarFunction>);
	fun.SetDeserializeCallback(JsonoInternalDeserializeUnsupported<BoundScalarFunction>);
	return fun;
}

void JsonoInternalShreddedArrayLengthExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &expr = state.expr.Cast<BoundFunctionExpression>();
	auto &bind_data = expr.BindInfo()->Cast<JsonoShreddedArrayLengthBindData>();
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<JsonoSinglePathLocalState>();
	auto count = args.size();
	// The skeleton's element count does not depend on lane values, so a lane DuckDB converted after the write passes.
	JsonoRowReader reader;
	reader.InitRetyped(args.data[0], count, bind_data.signatures);

	result.SetVectorType(VectorType::FLAT_VECTOR);
	auto result_data = FlatVector::GetDataMutable<int64_t>(result);
	JsonoView view;
	for (idx_t row = 0; row < count; row++) {
		lstate.locate_state.NextRow();
		JsonoBlobRow blob;
		if (reader.Read(row, blob, view) != JsonoRowState::Value) {
			FlatVector::SetNull(result, row, true);
			continue;
		}
		JsonoCursor cursor;
		if (bind_data.path && !LocatePathSteps(lstate.locate_state, 0, bind_data.path->steps, view, cursor)) {
			FlatVector::SetNull(result, row, true);
			continue;
		}
		if (SlotTag(view.SlotAt(cursor.pos)) != tag::ARR_START) {
			FlatVector::SetNull(result, row, true);
			continue;
		}
		result_data[row] = CountArrayElements(view, cursor);
	}
}

ScalarFunction MakeJsonoInternalShreddedArrayLengthFunction() {
	ScalarFunction fun("__jsono_internal_shredded_array_length", {JsonoType()}, LogicalType::BIGINT,
	                   JsonoInternalShreddedArrayLengthExecute, nullptr, nullptr, JsonoSinglePathLocalState::Init);
	fun.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	fun.SetFallible();
	fun.SetSerializeCallback(JsonoInternalSerializeUnsupported<BoundScalarFunction>);
	fun.SetDeserializeCallback(JsonoInternalDeserializeUnsupported<BoundScalarFunction>);
	return fun;
}

// True when an extract `read` cannot be served against `shred` from the residual and must reconstruct:
//   - an exact array shred (whose LIST<STRUCT>/LIST<scalar> column is not the JSON array a read expects);
//     an exact scalar shred is read off its lane;
//   - a read of a subtree holding a stripped shred leaf, which would miss it in the residual (a stripped
//     scalar leaf is itself a shred, caught by the exact case);
//   - a read descending into a shredded array ($.products[i].subfield), whose lifted element subfields
//     are stripped from the skeleton residual.
bool ReadNeedsReconstruct(const vector<PathStep> &read, const JsonoShred &shred) {
	if (PathStepsEqual(shred.steps, read)) {
		return IsShredListType(shred.type);
	}
	return PathStepsObjectKeyPrefix(read, shred.steps) || ReadDescendsIntoArrayShred(shred.type, shred.steps, read);
}

// Align a per-file statistics object to the (merged) read type by struct-child NAME, recursively:
// a child the file lacks — or whose type diverges from the read type — contributes fully unknown
// stats ("may contain NULLs"), while a matching subtree is copied verbatim. The result always has
// exactly the read type, so aligned per-file stats can be merged with BaseStatistics::Merge.
BaseStatistics AlignStatsToReadType(const LogicalType &read_type, optional_ptr<const BaseStatistics> source) {
	if (source && source->GetType() == read_type) {
		return source->Copy();
	}
	if (!source || read_type.id() != LogicalTypeId::STRUCT || source->GetType().id() != LogicalTypeId::STRUCT) {
		auto result = BaseStatistics::CreateUnknown(read_type);
		if (source) {
			// A type-divergent leaf (union_by_name widened this file's lane) keeps its VALUE stats
			// unknown, but its null-validity flags describe the same rows regardless of the value
			// type — carrying them over is what lets the per-lane no-NULL totality proof survive a
			// lane widened across files. It proves the value is in the lane, not that the lane holds
			// the value the row wrote: that takes the per-file lane types (ShredProof::written).
			result.CopyValidity(*source);
		}
		return result;
	}
	auto result = BaseStatistics::CreateUnknown(read_type);
	auto &read_children = StructType::GetChildTypes(read_type);
	auto &source_children = StructType::GetChildTypes(source->GetType());
	for (idx_t i = 0; i < read_children.size(); i++) {
		for (idx_t j = 0; j < source_children.size(); j++) {
			if (source_children[j].first.GetIdentifierName() == read_children[i].first.GetIdentifierName()) {
				StructStats::SetChildStats(
				    result, i, AlignStatsToReadType(read_children[i].second, StructStats::GetChildStats(*source, j)));
				break;
			}
		}
	}
	// This level describes the same rows in both shapes, so its own null flags carry over.
	result.CopyValidity(*source);
	return result;
}

// Recover column statistics for a union_by_name multi-file scan whose per-file column types
// diverge. The engine's own merge (MultiFileScanStats in
// duckdb/src/include/duckdb/common/multi_file/multi_file_function.hpp) bails to nullptr as soon as
// two files disagree on the column TYPE — which is exactly what differing per-file shred sets do —
// losing the statistics for every lane, including lanes present in all files. Recover per-file
// stats through the core-public union readers (populated only under union_by_name; the virtual
// GetStatistics dispatches into the parquet reader with no parquet headers included here), align
// each to the read type by name and merge. Fail-safe: any doubt yields conservative unknowns.
// Deletable shadow of the eventual upstream fix (relaxing the type gate to this name-based merge);
// re-check the MultiFileBindData / union_readers contract on every duckdb submodule bump.
unique_ptr<BaseStatistics> TryRecoverMultiFileColumnStats(ClientContext &context, const LogicalGet &get,
                                                          idx_t column_index, const LogicalType &read_type) {
	if (!get.bind_data) {
		return nullptr;
	}
	auto multi_file = dynamic_cast<MultiFileBindData *>(get.bind_data.get());
	if (!multi_file || !multi_file->initial_reader || multi_file->union_readers.empty() ||
	    column_index >= multi_file->names.size()) {
		return nullptr;
	}
	// Resolve the name off the same source MultiFileScanStats uses (`bind_data.names`), not
	// `get.names`, so the mirror of the engine iteration stays exact across a submodule bump.
	auto &column_name = multi_file->names[column_index];
	// Mirror MultiFileScanStats' iteration: the first file is served by the initial reader, the
	// remaining files by their union readers.
	auto merged =
	    AlignStatsToReadType(read_type, multi_file->initial_reader->GetStatistics(context, column_name).get());
	for (idx_t i = 1; i < multi_file->union_readers.size(); i++) {
		auto &union_data = multi_file->union_readers[i];
		if (!union_data) {
			return nullptr;
		}
		merged.Merge(AlignStatsToReadType(read_type, union_data->GetStatistics(context, column_name).get()));
	}
	return merged.ToUnique();
}

// Decode one shredded-jsono statistics object against `type`'s own layout into the set of scalar
// shred LANE NAMES (the type's encoded field names, the key every rank is derived from) proven
// spill-clean by the two-valued marker + the spill-column statistics: every lane
// under marker min==max==clean-hash, per-bit decodes under identity-with-dirt (uniform mask word /
// high bound — see CollectShredTotality). Shared by the scan-wide proof and the per-file proof (a
// multi-file scan whose merged marker stats fail identity may still prove a lane by ANDing each
// file's own decode under the file's own hash and rank numbering). Fail-safe: missing stats,
// foreign hashes and out-of-domain masks prove nothing.
// The statistics of a shredded column's `shreds` struct, or nothing when `stats` is not shaped like a shredded value's.
optional_ptr<const BaseStatistics> ShredsStructStats(const BaseStatistics &stats) {
	if (stats.GetType().id() != LogicalTypeId::STRUCT || StructType::GetChildCount(stats.GetType()) < 1) {
		return nullptr;
	}
	auto &layout_stats = StructStats::GetChildStats(stats, 0);
	if (layout_stats.GetType().id() != LogicalTypeId::STRUCT || StructType::GetChildCount(layout_stats.GetType()) < 2) {
		return nullptr;
	}
	auto &shreds_stats = StructStats::GetChildStats(layout_stats, 1);
	if (shreds_stats.GetType().id() != LogicalTypeId::STRUCT || StructType::GetChildCount(shreds_stats.GetType()) < 2) {
		return nullptr;
	}
	return &shreds_stats;
}

// What the two-valued marker proves about the shred set the rows were written under: identity — min and max are both
// `type`'s clean or dirty hash, so every row was written under exactly `type`'s set — and, within it, that no row is
// dirty.
struct ShredSetIdentity {
	bool identity = false;
	bool all_clean = false;
};

ShredSetIdentity MarkerStatsIdentity(const BaseStatistics &shreds_stats, const LogicalType &type) {
	ShredSetIdentity result;
	auto marker_index = JsonoFindShredsFieldIndex(shreds_stats.GetType(), JsonoShredSetName());
	if (marker_index == DConstants::INVALID_INDEX) {
		return result; // no marker field: not a shreds struct any writer or merge produced
	}
	auto clean_hash = int64_t(JsonoLayoutHashOf(type));
	auto dirty_hash = int64_t(uint64_t(clean_hash) ^ JSONO_DIRTY_HASH_FLIP);
	auto &set_stats = StructStats::GetChildStats(shreds_stats, marker_index);
	if (NumericStats::HasMinMax(set_stats)) {
		auto marker_min = NumericStats::Min(set_stats).GetValue<int64_t>();
		auto marker_max = NumericStats::Max(set_stats).GetValue<int64_t>();
		result.all_clean = marker_min == clean_hash && marker_max == clean_hash;
		result.identity = (marker_min == clean_hash || marker_min == dirty_hash) &&
		                  (marker_max == clean_hash || marker_max == dirty_hash);
	}
	return result;
}

void CollectSpillProvenPaths(const BaseStatistics &stats, const LogicalType &type, unordered_set<string> &proven) {
	JsonoLayoutType layout;
	if (!TryParseJsonoLayoutType(type, layout) || layout.kind != JsonoLayoutKind::Shredded) {
		return;
	}
	auto shreds_stats_ptr = ShredsStructStats(stats);
	if (!shreds_stats_ptr) {
		return;
	}
	auto &shreds_stats = *shreds_stats_ptr;
	auto &shreds_type = shreds_stats.GetType();
	auto set_identity = MarkerStatsIdentity(shreds_stats, type);
	bool all_clean = set_identity.all_clean;
	bool identity = set_identity.identity;
	auto spill_words = layout.spill_columns;
	vector<bool> exact_mask(spill_words, false);
	vector<uint64_t> mask(spill_words, 0);
	vector<bool> high_bound(spill_words, false);
	vector<uint64_t> mask_max(spill_words, 0);
	if (identity && !all_clean) {
		for (idx_t word = 0; word < spill_words; word++) {
			auto spill_index = JsonoFindShredsFieldIndex(shreds_type, JsonoShredSpillName(word));
			if (spill_index == DConstants::INVALID_INDEX) {
				continue;
			}
			auto &spill_stats = StructStats::GetChildStats(shreds_stats, spill_index);
			if (!NumericStats::HasMinMax(spill_stats)) {
				continue;
			}
			auto spill_min = NumericStats::Min(spill_stats).GetValue<int64_t>();
			auto spill_max = NumericStats::Max(spill_stats).GetValue<int64_t>();
			if (spill_min < 0 || spill_max < 0) {
				continue;
			}
			idx_t word_bits = MinValue<idx_t>(JSONO_SPILL_BITS, layout.shreds.size() - word * JSONO_SPILL_BITS);
			if (spill_min == spill_max && (uint64_t(spill_min) >> word_bits) == 0) {
				exact_mask[word] = true;
				mask[word] = uint64_t(spill_min);
			} else {
				high_bound[word] = true;
				mask_max[word] = uint64_t(spill_max);
			}
		}
	}
	// Canonical spill-bit rank of each shred: its position in the byte-wise sorted name list
	// (== field index for canonically-ordered types; a reorder-only cast permutes fields while the
	// order-independent set hash still matches).
	vector<string> shred_names;
	shred_names.reserve(layout.shreds.size());
	for (auto &shred : layout.shreds) {
		shred_names.push_back(shred.first.GetIdentifierName());
	}
	auto spill_ranks = JsonoRanksInByteOrder(shred_names);
	for (idx_t k = 0; k < layout.shreds.size(); k++) {
		if (IsShredListType(layout.shreds[k].second)) {
			continue; // array shreds are always reconstructed, never bare-read
		}
		auto rank = spill_ranks[k];
		auto word = rank / JSONO_SPILL_BITS;
		auto bit = rank % JSONO_SPILL_BITS;
		if (all_clean || (word < spill_words && ((exact_mask[word] && ((mask[word] >> bit) & 1) == 0) ||
		                                         (high_bound[word] && (mask_max[word] >> bit) == 0)))) {
			proven.insert(layout.shreds[k].first.GetIdentifierName());
		}
	}
}

// What the statistics prove about one shred of a scanned column. Every field starts at "nothing proven", and each is
// a property of every scanned row, so it survives whatever only moves or drops rows.
struct ShredProof {
	// Whether a bare lane read may miss the shred's value on some row: a value spilled to the residual, or a row of a
	// set without the lane. False — the shred is total — lets the rewriter drop the residual COALESCE arm so a plain
	// typed struct_extract is emitted, which the planner pushes MIN/MAX/filter into the scan's zone-map statistics.
	bool may_miss = true;
	// The scalar types the rows may have written a scalar lane as, one bit per JsonoScalarPrimitive; 0 is unknown.
	// DuckDB converts a lane to the column's type, so a type here other than the lane's is a conversion the read
	// answers through (docs/adr/0004-retyped-lane-reads-as-written.md).
	uint8_t written = 0;
	// No row wrote the lane — scalar, scalar-array or object-array — as another type than the column carries.
	bool retype_free = false;

	// What holds for a column read from two sources (a set operation's branches, a binding scanned twice).
	void Meet(const ShredProof &other) {
		may_miss = may_miss || other.may_miss;
		written = written && other.written ? uint8_t(written | other.written) : uint8_t(0);
		retype_free = retype_free && other.retype_free;
	}
};

inline uint8_t WrittenBit(JsonoScalarPrimitive primitive) {
	return uint8_t(1u << uint8_t(primitive));
}

// Per shredded jsono column (keyed by its base table ColumnBinding), the proof of each shred by child index. Absent
// means nothing is proven.
using ShredTotalityMap = column_binding_map_t<vector<ShredProof>>;

// Positional per-output-column totality of an operator that re-bases bindings (a materialized
// CTE's definition side, a delim join's duplicate-eliminated columns); an empty inner vector
// means "unknown" for that column.
using ShredTotalityColumns = vector<vector<ShredProof>>;

// Walk the plan bottom-up. At LogicalGet leaves, decide each exposed shredded jsono column's
// totality from statistics pulled through the table function's statistics_extended pointer (the
// same one DuckDB's own StatisticsPropagator uses; native tables and Parquet both register it).
// Propagate that proof through projection outputs that forward a bare column reference unchanged.
// Descend the returned StructStats: top struct child 0 is the layout, layout child 1 is the `shreds`
// struct (child 0 the shred-set marker, children 1..k the spill bitmap columns). A shred is total iff
// the marker proves schema identity (min==max==the read type's clean hash) AND its own spill bit is
// proven clear by the bitmap statistics — see CollectSpillProvenPaths. Fail-safe: no statistics
// function, nullptr stats, a missing min/max, or a hash/spill mismatch leaves the shred non-total (true).
// CTEs are planned materialized and only inlined by the built-in pipeline AFTER this pre-optimize
// pass, so the proof is also bridged across them: the definition side's per-output-column totality is
// snapshotted under the cte index (cte_totality) and replayed onto each CTE_SCAN's bindings.
// Materialization is row-for-row, so totality (a per-row property of every scanned row) survives it.
// Recursive CTEs are never registered — their refs stay non-total (fail-safe).
// Flattened correlated subqueries are bridged the same way: a delim join duplicate-eliminates outer
// columns into its delim side, where DELIM_GET leaves re-expose them under fresh bindings. The
// snapshot of the duplicate-eliminated columns' totality is stacked (delim_totality) so nested delim
// joins scope to the nearest enclosing one — the same association the physical planner's delim-scan
// gather uses. Duplicate elimination only drops rows, so per-row totality survives it.
void CollectShredTotality(ClientContext &context, LogicalOperator &op, ShredTotalityMap &totality,
                          unordered_map<idx_t, ShredTotalityColumns> &cte_totality,
                          vector<ShredTotalityColumns> &delim_totality) {
	if (op.type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE) {
		auto &cte = op.Cast<LogicalMaterializedCTE>();
		CollectShredTotality(context, *op.children[0], totality, cte_totality, delim_totality);
		auto cte_bindings = op.children[0]->GetColumnBindings();
		ShredTotalityColumns per_column(cte_bindings.size());
		for (idx_t i = 0; i < cte_bindings.size(); i++) {
			auto entry = totality.find(cte_bindings[i]);
			if (entry != totality.end()) {
				per_column[i] = entry->second;
			}
		}
		cte_totality.emplace(cte.table_index.index, std::move(per_column));
		CollectShredTotality(context, *op.children[1], totality, cte_totality, delim_totality);
		return;
	}
	if (op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
		auto &join = op.Cast<LogicalComparisonJoin>();
		CollectShredTotality(context, *op.children[0], totality, cte_totality, delim_totality);
		ShredTotalityColumns per_column(join.duplicate_eliminated_columns.size());
		// delim_flipped is only ever set by the later BuildProbeSideOptimizer, so the LHS resolved
		// above is the duplicate-eliminated source here; the guard keeps the snapshot fail-safe
		// (all-unknown) should a flipped join ever reach this pass.
		if (!join.delim_flipped) {
			for (idx_t i = 0; i < join.duplicate_eliminated_columns.size(); i++) {
				auto &expr = *join.duplicate_eliminated_columns[i];
				if (expr.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
					continue;
				}
				auto entry = totality.find(expr.Cast<BoundColumnRefExpression>().Binding());
				if (entry != totality.end()) {
					per_column[i] = entry->second;
				}
			}
		}
		delim_totality.push_back(std::move(per_column));
		CollectShredTotality(context, *op.children[1], totality, cte_totality, delim_totality);
		delim_totality.pop_back();
		return;
	}
	for (auto &child : op.children) {
		CollectShredTotality(context, *child, totality, cte_totality, delim_totality);
	}
	if (op.type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
		// A grouping key's output value is one of its input values, so a per-row proof about the input
		// column holds for the group representative. Only a bare column reference qualifies: any
		// computed key is a different value. This is the path a flattened correlated subquery takes in
		// DuckDB v2.0, where the duplicate elimination that DELIM_GET used to expose is a GROUP BY over
		// the delim CTE scan.
		auto &aggregate = op.Cast<LogicalAggregate>();
		for (idx_t i = 0; i < aggregate.groups.size(); i++) {
			auto &group = *aggregate.groups[i];
			if (group.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
				continue;
			}
			auto entry = totality.find(group.Cast<BoundColumnRefExpression>().Binding());
			if (entry != totality.end()) {
				totality.emplace(ColumnBinding(aggregate.group_index, ProjectionIndex(i)), entry->second);
			}
		}
		return;
	}
	if (op.type == LogicalOperatorType::LOGICAL_CTE_REF) {
		auto &cte_ref = op.Cast<LogicalCTERef>();
		auto entry = cte_totality.find(cte_ref.cte_index.index);
		if (entry == cte_totality.end()) {
			return;
		}
		for (idx_t i = 0; i < entry->second.size(); i++) {
			if (!entry->second[i].empty()) {
				totality.emplace(ColumnBinding(cte_ref.table_index, ProjectionIndex(i)), entry->second[i]);
			}
		}
		return;
	}
	if (op.type == LogicalOperatorType::LOGICAL_DELIM_GET) {
		if (delim_totality.empty()) {
			return;
		}
		auto &delim_get = op.Cast<LogicalDelimGet>();
		auto &per_column = delim_totality.back();
		if (per_column.size() != delim_get.chunk_types.size()) {
			return;
		}
		for (idx_t i = 0; i < per_column.size(); i++) {
			if (!per_column[i].empty()) {
				totality.emplace(ColumnBinding(delim_get.table_index, ProjectionIndex(i)), per_column[i]);
			}
		}
		return;
	}
	if (op.type == LogicalOperatorType::LOGICAL_UNION || op.type == LogicalOperatorType::LOGICAL_EXCEPT ||
	    op.type == LogicalOperatorType::LOGICAL_INTERSECT) {
		// A set operation only concatenates or drops branch rows, so per-row totality survives it:
		// a column is total iff it is total in EVERY branch (positional AND — stored as OR of the
		// non-total flags). Only same-shredded branches can all prove totality: a reconciling
		// branch reaches here as a cast projection, which the projection forward above skips, so
		// differently-shredded unions stay unknown and remain with the pushdown facade.
		auto &setop = op.Cast<LogicalSetOperation>();
		for (idx_t col = 0; col < setop.column_count; col++) {
			vector<ShredProof> merged;
			bool known = true;
			for (auto &child : op.children) {
				auto bindings = child->GetColumnBindings();
				if (col >= bindings.size()) {
					known = false;
					break;
				}
				auto entry = totality.find(bindings[col]);
				if (entry == totality.end()) {
					known = false;
					break;
				}
				if (merged.empty()) {
					merged = entry->second;
					continue;
				}
				if (merged.size() != entry->second.size()) {
					known = false;
					break;
				}
				for (idx_t k = 0; k < merged.size(); k++) {
					merged[k].Meet(entry->second[k]);
				}
			}
			if (known && !merged.empty()) {
				totality.emplace(ColumnBinding(setop.table_index, ProjectionIndex(col)), std::move(merged));
			}
		}
		return;
	}
	if (op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
		auto &projection = op.Cast<LogicalProjection>();
		for (idx_t i = 0; i < projection.expressions.size(); i++) {
			auto &expression = projection.expressions[i];
			if (expression->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
				continue;
			}
			auto &column_ref = expression->Cast<BoundColumnRefExpression>();
			auto source = totality.find(column_ref.Binding());
			if (source != totality.end()) {
				totality.emplace(ColumnBinding(projection.table_index, ProjectionIndex(i)), source->second);
			}
		}
		return;
	}
	if (op.type != LogicalOperatorType::LOGICAL_GET) {
		return;
	}
	auto &get = op.Cast<LogicalGet>();
	if (!get.function.statistics_extended && !get.function.statistics) {
		return;
	}
	auto &column_ids = get.GetColumnIds();
	auto &returned_types = get.returned_types;
	for (idx_t i = 0; i < column_ids.size(); i++) {
		auto table_index = column_ids[i].GetPrimaryIndex();
		if (table_index >= returned_types.size()) {
			continue; // virtual column (rowid etc.); no shredded jsono payload
		}
		auto shreds = CollectShreddedShreds(returned_types[table_index]);
		if (shreds.empty()) {
			continue;
		}
		unique_ptr<BaseStatistics> stats;
		if (get.function.statistics_extended) {
			TableFunctionGetStatisticsInput input(get.bind_data.get(), column_ids[i]);
			stats = get.function.statistics_extended(context, input);
		} else {
			stats = get.function.statistics(context, get.bind_data.get(), table_index);
		}
		if (!stats) {
			stats = TryRecoverMultiFileColumnStats(context, get, table_index, returned_types[table_index]);
		}
		vector<ShredProof> per_shred(shreds.size());
		JsonoLayoutType read_layout;
		TryParseJsonoLayoutType(returned_types[table_index], read_layout);
		if (stats) {
			// Scan-wide spill proof: the two-valued marker (min==max==clean-hash = the dominant
			// all-clean case; values within the {clean, dirty} pair = identity with some dirty rows)
			// plus the per-column dirty-mask decode, all plain min/max questions — see
			// CollectSpillProvenPaths.
			unordered_set<string> proven;
			CollectSpillProvenPaths(*stats, returned_types[table_index], proven);
			for (auto &shred : shreds) {
				if (proven.count(read_layout.shreds[shred.child_index].first.GetIdentifierName())) {
					per_shred[shred.child_index].may_miss = false;
				}
			}
			auto shreds_stats = ShredsStructStats(*stats);
			// Under set identity every row was written under the column's own set, so it wrote each lane as the
			// column carries it.
			if (shreds_stats && MarkerStatsIdentity(*shreds_stats, returned_types[table_index]).identity) {
				for (auto &shred : shreds) {
					per_shred[shred.child_index].retype_free = true;
					JsonoScalarPrimitive primitive;
					if (TypeToJsonoScalarPrimitive(shred.type, primitive)) {
						per_shred[shred.child_index].written = WrittenBit(primitive);
					}
				}
			}
			// Per-lane no-NULL proof, independent of identity: the lane has no NULL at all, so
			// nothing can be hiding behind it — no divert, no absent path, and no reconciliation
			// NULL-fill (which is how a row written under a set LACKING this lane would look).
			// Survives shred-set evolution for dense non-null lanes where the merged marker stats
			// break identity (union_by_name / DuckLake evolution). It proves the value is in the lane, not that the
			// lane holds it as the row wrote it: that is `written`.
			if (shreds_stats) {
				auto &shreds_stats_type = shreds_stats->GetType();
				for (auto &shred : shreds) {
					if (!per_shred[shred.child_index].may_miss || IsShredListType(shred.type)) {
						continue;
					}
					auto lane_child = JsonoFindShredsFieldIndex(
					    shreds_stats_type, read_layout.shreds[shred.child_index].first.GetIdentifierName());
					if (lane_child == DConstants::INVALID_INDEX) {
						continue;
					}
					auto &lane_stats = StructStats::GetChildStats(*shreds_stats, lane_child);
					if (!lane_stats.CanHaveNull()) {
						per_shred[shred.child_index].may_miss = false;
					}
				}
			}
		}
		// Per-file proofs for what the scan-wide statistics left open: a union_by_name multi-file scan whose per-file
		// shred sets diverge fails the merged-marker identity (each file carries an unrelated hash) and, for a sparse
		// lane, the no-NULL proof too — yet every file may prove identity under ITS OWN hash and rank numbering. Each
		// file then wrote its lanes as its own type says, and DuckDB converts them to the read type: the lane types of
		// the files are the types the rows wrote. A lane is total iff every file carries it at the read type AND proves
		// it spill-clean by its own statistics. Files translate their local ranks to paths inside
		// CollectSpillProvenPaths, so no cross-file numbering is needed. Fail-safe: a missing union reader, a file
		// lacking the column, or a file without identity proves nothing; a file lacking the lane leaves it unproven
		// total, and a retyped lane is left to the no-NULL proof for totality.
		bool any_open = false;
		for (auto &shred : shreds) {
			auto &proof = per_shred[shred.child_index];
			any_open |= !proof.retype_free || (proof.may_miss && !IsShredListType(shred.type));
		}
		if (any_open && get.bind_data) {
			auto multi_file = dynamic_cast<MultiFileBindData *>(get.bind_data.get());
			if (multi_file && !multi_file->union_readers.empty() && table_index < multi_file->names.size()) {
				auto &column_name = multi_file->names[table_index];
				vector<unordered_set<string>> file_proven;
				vector<JsonoLayoutType> file_layouts(multi_file->union_readers.size());
				bool per_file_usable = true;
				bool every_file_identity = true;
				for (idx_t file_idx = 0; file_idx < multi_file->union_readers.size() && per_file_usable; file_idx++) {
					auto &union_data = multi_file->union_readers[file_idx];
					if (!union_data) {
						per_file_usable = false;
						break;
					}
					// The file's own column type: per-file hash + rank numbering come from here.
					optional_idx column_pos;
					for (idx_t c = 0; c < union_data->names.size(); c++) {
						if (union_data->names[c] == column_name) {
							column_pos = c;
							break;
						}
					}
					if (!column_pos.IsValid() ||
					    !TryParseJsonoLayoutType(union_data->types[column_pos.GetIndex()], file_layouts[file_idx]) ||
					    file_layouts[file_idx].kind != JsonoLayoutKind::Shredded) {
						per_file_usable = false;
						break;
					}
					auto &file_type = union_data->types[column_pos.GetIndex()];
					auto file_stats = file_idx == 0 && multi_file->initial_reader
					                      ? multi_file->initial_reader->GetStatistics(context, column_name)
					                      : union_data->GetStatistics(context, column_name);
					unordered_set<string> proven;
					bool identity = false;
					if (file_stats) {
						CollectSpillProvenPaths(*file_stats, file_type, proven);
						auto file_shreds_stats = ShredsStructStats(*file_stats);
						identity = file_shreds_stats && MarkerStatsIdentity(*file_shreds_stats, file_type).identity;
					}
					every_file_identity = every_file_identity && identity;
					file_proven.push_back(std::move(proven));
				}
				if (per_file_usable) {
					for (auto &shred : shreds) {
						auto &proof = per_shred[shred.child_index];
						auto &lane_name = read_layout.shreds[shred.child_index].first.GetIdentifierName();
						auto &read_type = read_layout.shreds[shred.child_index].second;
						bool every_file_total = true;
						bool retype_free = every_file_identity;
						uint8_t written = 0;
						bool written_known = every_file_identity;
						for (idx_t file_idx = 0; file_idx < file_proven.size(); file_idx++) {
							const LogicalType *file_lane_type = nullptr;
							for (auto &file_shred : file_layouts[file_idx].shreds) {
								if (file_shred.first.GetIdentifierName() == lane_name) {
									file_lane_type = &file_shred.second;
									break;
								}
							}
							every_file_total = every_file_total && file_lane_type && *file_lane_type == read_type &&
							                   file_proven[file_idx].count(lane_name);
							if (!file_lane_type) {
								continue; // no row of this file stripped the path into the lane
							}
							retype_free = retype_free && *file_lane_type == read_type;
							JsonoScalarPrimitive file_primitive;
							if (TypeToJsonoScalarPrimitive(*file_lane_type, file_primitive)) {
								written |= WrittenBit(file_primitive);
							} else {
								written_known = false;
							}
						}
						if (every_file_total && !IsShredListType(shred.type)) {
							proof.may_miss = false;
						}
						if (retype_free) {
							proof.retype_free = true;
						}
						JsonoScalarPrimitive read_primitive;
						if (proof.written == 0 && written_known &&
						    TypeToJsonoScalarPrimitive(read_type, read_primitive)) {
							proof.written = written ? written : WrittenBit(read_primitive);
						}
					}
				}
			}
		}
		// The same binding can recur across plan leaves (self-join); keep the conservative view —
		// a shred is total only when every occurrence proves it total.
		auto binding = ColumnBinding(get.table_index, ProjectionIndex(i));
		auto existing = totality.find(binding);
		if (existing == totality.end()) {
			totality.emplace(binding, std::move(per_shred));
		} else {
			for (idx_t k = 0; k < existing->second.size() && k < per_shred.size(); k++) {
				existing->second[k].Meet(per_shred[k]);
			}
		}
	}
}

void CollectShredTotality(ClientContext &context, LogicalOperator &op, ShredTotalityMap &totality) {
	unordered_map<idx_t, ShredTotalityColumns> cte_totality;
	vector<ShredTotalityColumns> delim_totality;
	CollectShredTotality(context, op, totality, cte_totality, delim_totality);
}

bool IsExtractFunction(const string &name) {
	return name == "->>" || name == "json_extract_string" || name == "->" || name == "json_extract" ||
	       name == "jsono_extract" || name == "jsono_extract_string";
}

// The string-valued SUBSET of IsExtractFunction: these render a scalar leaf to text, while the
// superset also covers the json-valued `->`/json_extract. Kept distinct on purpose — do not merge.
bool IsStringExtractFunction(const string &name) {
	return name == "->>" || name == "json_extract_string" || name == "jsono_extract_string";
}

// Bind a native jsono extract of the original path over `source` (a plain-JSONO expression: a
// residual reinterpret, a full reconstruct, or a set-op branch column). Keeps `->>`/json_extract on
// jsono's own renderer — text-preserving numbers, lowercase \u escapes — instead of core json's
// STRUCT->JSON->extract path, which re-renders numbers and uppercases escapes (a visible
// to_json-vs-extract divergence).
unique_ptr<Expression> MakeNativeExtractOver(ClientContext &context, unique_ptr<Expression> source,
                                             unique_ptr<Expression> path, const LogicalType &value_type, bool string_fn,
                                             const Identifier &alias) {
	auto path_type = path->GetReturnType();
	vector<unique_ptr<Expression>> children;
	children.push_back(std::move(source));
	children.push_back(std::move(path));
	FunctionBinder function_binder(context);
	auto shred_path_type = path_type.IsIntegral() ? LogicalType::BIGINT : LogicalType::VARCHAR;
	if (string_fn) {
		auto result =
		    function_binder.BindScalarFunction(JsonoExtractStringFunction(shred_path_type), std::move(children));
		result->SetAlias(alias);
		return result;
	}
	// json-valued extract returns JSONO natively; cast back to the type the original extract
	// produced — JSON for core `->`/json_extract, JSONO (a no-op) for jsono_extract.
	auto extracted = function_binder.BindScalarFunction(JsonoExtractFunction(shred_path_type), std::move(children));
	auto result = BoundCastExpression::AddCastToType(context, std::move(extracted), value_type);
	result->SetAlias(alias);
	return result;
}

// struct_pack names its fields by keyword argument; a positional child's alias does not reach the binder.
unique_ptr<Expression> BindStructPack(FunctionBinder &function_binder, vector<unique_ptr<Expression>> fields) {
	vector<pair<Identifier, unique_ptr<Expression>>> named_fields;
	for (auto &field : fields) {
		auto name = field->GetAlias();
		named_fields.emplace_back(std::move(name), std::move(field));
	}
	return function_binder.BindScalarFunction(StructPackFun::GetFunction(), vector<unique_ptr<Expression>>(),
	                                          std::move(named_fields));
}

class JsonoShreddedRewriter : public LogicalOperatorVisitor {
public:
	explicit JsonoShreddedRewriter(ClientContext &context, const ShredTotalityMap &totality)
	    : context(context), totality(totality) {
	}

	using LogicalOperatorVisitor::VisitOperator;

	void VisitOperator(LogicalOperator &op) override {
		LogicalOperatorVisitor::EnumerateExpressions(
		    op, [&](unique_ptr<Expression> *expr) { RewriteLambdaBodies(**expr); });
		LogicalOperatorVisitor::VisitOperator(op);
	}

protected:
	unique_ptr<Expression> VisitReplace(BoundFunctionExpression &expr, unique_ptr<Expression> *expr_ptr) override {
		(void)expr_ptr;
		if (BoundCastExpression::IsCast(expr)) {
			return RewriteShreddedCast(expr);
		}
		// Whole-value conversion: reconstruct the full value from residual + shreds.
		if ((expr.Function().GetName() == "to_json" || expr.Function().GetName() == "json_quote") &&
		    expr.GetChildren().size() == 1) {
			if (IsShreddedJsonoType(expr.GetChildren()[0]->GetReturnType())) {
				auto alias = expr.GetAlias();
				auto rewritten = ReconstructShreddedToJson(std::move(expr.GetChildrenMutable()[0]));
				rewritten->SetAlias(alias);
				return rewritten;
			}
			JsonoRejectMalformedAnchoredRead(expr.GetChildren()[0]->GetReturnType());
		}
		if (IsCoreJsonSerializer(context, expr)) {
			return RewriteCoreJsonSerializer(expr);
		}
		// Path extraction off a shredded value.
		if (IsExtractFunction(expr.Function().GetName().GetIdentifierName()) && expr.GetChildren().size() == 2) {
			auto shredded_cast = ShreddedJsonCast(*expr.GetChildren()[0]);
			if (shredded_cast) {
				return RewriteShreddedExtract(expr, *shredded_cast);
			}
			// Chained navigation `(shredded -> k1) -> ... ->> kN`: the outer extract's arg0 is a chain
			// of json-valued extracts over a shredded value. Fuse it to one deep-path extract so the
			// leaf reads its shred lane instead of each `->` reconstructing a parent subtree. This also
			// fixes a constant chain: without the fuse the leaf binds to core json's extract over the
			// optimizer-only STRUCT->JSON reconstruct cast, which const-folds (raw struct dump) to a
			// silent NULL; the fused native jsono extract folds to the correct value.
			vector<PathStep> steps;
			auto chain_base = ShreddedExtractChain(*expr.GetChildren()[0], steps);
			if (chain_base) {
				JsonoPathSpec leaf;
				string text;
				if (TryReadExtractPath(context, expr, leaf)) {
					for (auto &s : leaf.steps) {
						steps.push_back(s);
					}
					if (TryStepsToJsonPath(steps, text)) {
						JsonoPathSpec combined(text, std::move(steps));
						auto path = make_uniq<BoundConstantExpression>(Value(combined.text));
						bool string_fn = IsStringExtractFunction(expr.Function().GetName().GetIdentifierName());
						return BuildShreddedPathExtract(*chain_base, std::move(path), combined, expr.GetReturnType(),
						                                string_fn, expr.GetAlias());
					}
				}
			}
		}
		// Introspection (jsono_type / jsono_keys) off a shredded value: feed the residual natively
		// instead of reconstructing when that is value-equivalent (mutates the argument in place).
		if (expr.Function().GetName() == "jsono_type" || expr.Function().GetName() == "jsono_keys") {
			auto rewritten = ResidualizeIntrospect(expr);
			if (rewritten) {
				return rewritten;
			}
		}
		if (expr.Function().GetName() == "jsono_array_length") {
			return ResidualizeShreddedArrayLength(expr);
		}
		return nullptr;
	}

	unique_ptr<Expression> RewriteShreddedCast(BoundFunctionExpression &expr) {
		// Fold CAST(shred string extract AS T) where the shred is itself typed T: read the
		// typed shred directly, skipping the BIGINT->VARCHAR->BIGINT round-trip and giving
		// the planner the shred's typed column statistics.
		auto folded = TryFoldTypedShredCast(expr);
		if (folded) {
			return folded;
		}
		// Whole-value -> JSON: reconstruct from residual + shreds.
		if (IsJsonTextType(expr.GetReturnType())) {
			if (IsShreddedJsonoType(BoundCastExpression::Child(expr).GetReturnType())) {
				auto alias = expr.GetAlias();
				auto rewritten = ReconstructShreddedToJson(std::move(BoundCastExpression::ChildMutable(expr)));
				rewritten->SetAlias(alias);
				return rewritten;
			}
			// The `->>`/`->` operators over such a type reach here too: the binder routes them through
			// core json's CAST(struct AS JSON), which this visit sees.
			JsonoRejectMalformedAnchoredRead(BoundCastExpression::Child(expr).GetReturnType());
			return RewriteContainerToJson(expr);
		}
		// A container cast with a shredded value at a place the target types JSON: DuckDB binds the cast of that place
		// from the cast registry, where STRUCT -> JSON belongs to core json and renders the raw layout. Cast the
		// container to plain JSONO at those places first; the registry's shredded -> JSONO and JSONO -> JSON are
		// jsono's.
		auto &source_type = BoundCastExpression::Child(expr).GetReturnType();
		auto plain_type = PlainAtJsonPlaces(context, source_type, expr.GetReturnType());
		if (plain_type != source_type) {
			// The visitor does not descend into a replacement, so the operand is visited before it moves into one.
			auto &operand = BoundCastExpression::ChildMutable(expr);
			VisitExpression(&operand);
			auto try_cast = BoundCastExpression::IsTryCast(expr);
			auto plain = BoundCastExpression::AddCastToType(context, std::move(operand), plain_type, try_cast);
			auto result = BoundCastExpression::AddCastToType(context, std::move(plain), expr.GetReturnType(), try_cast);
			result->SetAlias(expr.GetAlias());
			return result;
		}
		return nullptr;
	}

	// A container cast to JSON with a JSONO value inside: core json serializes the container, so the container is cast
	// to JSON at those places first and serialized by to_json.
	unique_ptr<Expression> RewriteContainerToJson(BoundFunctionExpression &expr) {
		auto &operand = BoundCastExpression::ChildMutable(expr);
		auto &source_type = operand->GetReturnType();
		auto json_type = JsonAtJsonoPlaces(source_type);
		// A plain value cast whole is the registry's JSONO -> JSON.
		if (json_type == source_type || json_type == LogicalType::JSON()) {
			return nullptr;
		}
		auto try_cast = BoundCastExpression::IsTryCast(expr);
		// Visiting the inner cast rewrites its shredded places and visits the operand, which the visitor would not
		// reach inside the replacement.
		auto json_places = BoundCastExpression::AddCastToType(context, std::move(operand), json_type, try_cast);
		VisitExpression(&json_places);
		// Serialized by to_json rather than cast: core json's own JSON[] -> JSON cast writes a SQL NULL element as the
		// text NULL, which is no JSON. to_json is bound over a column reference of the same type: its bind data follows
		// the argument type alone, and its bind refuses an argument with a parameter, which a prepared statement leaves
		// in the plan here.
		vector<unique_ptr<Expression>> arguments;
		arguments.push_back(make_uniq<BoundReferenceExpression>(json_type, 0ULL));
		auto result =
		    FunctionBinder(context).BindScalarFunction(CoreJsonOverload(context, "to_json"), std::move(arguments));
		result->Cast<BoundFunctionExpression>().GetChildrenMutable()[0] = std::move(json_places);
		result->SetAlias(expr.GetAlias());
		return result;
	}

	// A core json function that serializes an argument of any type, with a JSONO value inside an argument: its bind
	// data follows the argument types, so the call is made again over the arguments cast to JSON at those places.
	// Its bind data is rebuilt the way plan deserialization rebuilds it: by the function's deserialize callback when it
	// has one, else by binding the call. The function behind COPY ... (FORMAT JSON) with a date or timestamp format
	// has one, and its bind refuses any call but the one COPY builds.
	unique_ptr<Expression> RewriteCoreJsonSerializer(BoundFunctionExpression &expr) {
		auto &children = expr.GetChildrenMutable();
		bool changed = false;
		for (auto &child : children) {
			auto json_type = JsonAtJsonoPlaces(child->GetReturnType());
			if (json_type != child->GetReturnType()) {
				child = BoundCastExpression::AddCastToType(context, std::move(child), json_type);
				changed = true;
			}
		}
		if (!changed) {
			return nullptr;
		}
		// The visitor does not descend into a replacement.
		for (auto &child : children) {
			VisitExpression(&child);
		}
		unique_ptr<Expression> result;
		if (expr.Function().GetDeserializeCallback()) {
			auto function = expr.Function();
			auto &arguments = function.GetArguments();
			for (idx_t i = 0; i < children.size(); i++) {
				arguments[i] = children[i]->GetReturnType();
			}
			auto bind_info = DeserializeBindInfo(expr, function);
			result = make_uniq<BoundFunctionExpression>(std::move(function), std::move(children), std::move(bind_info));
		} else {
			result = FunctionBinder(context).BindScalarFunction(expr.Function().GetDefinition(), std::move(children),
			                                                    expr.IsOperator());
		}
		result->SetAlias(expr.GetAlias());
		return result;
	}

	// The bind data of `expr` written by its function's serialize callback and read back by the deserialize callback
	// of `function`, the same function with the new argument types.
	unique_ptr<FunctionData> DeserializeBindInfo(BoundFunctionExpression &expr, BoundScalarFunction &function) {
		MemoryStream stream;
		BinarySerializer serializer(stream);
		serializer.Begin();
		expr.Function().GetSerializeCallback()(serializer, expr.BindInfo().get(), expr.Function());
		serializer.End();
		stream.Rewind();
		BinaryDeserializer deserializer(stream);
		deserializer.Set<ClientContext &>(context);
		deserializer.Begin();
		auto bind_info = function.GetDeserializeCallback()(deserializer, function);
		deserializer.End();
		return bind_info;
	}

private:
	// The shredded rewrites in every lambda body within `expr`, a nested body before the body holding it. The
	// visitor's own walk enters no body.
	void RewriteLambdaBodies(Expression &expr) {
		ExpressionIterator::EnumerateChildren(expr,
		                                      [&](unique_ptr<Expression> &child) { RewriteLambdaBodies(*child); });
		VisitLambdaBody(context, expr, [&](unique_ptr<Expression> &body) {
			RewriteLambdaBodies(*body);
			VisitExpression(&body);
		});
	}

	// The extract argument is a CAST whose child is a shredded JSONO struct: either
	// `CAST(shredded->JSON)` from core json's STRUCT->JSON path (the core-named extracts), or
	// `CAST(shredded->JSONO)` from the jsono-named extracts' bind-time reconstruct cast. Return that
	// cast so the extract reads shreds/residual directly instead of reconstructing per row.
	optional_ptr<BoundFunctionExpression> ShreddedJsonCast(Expression &arg) {
		if (!BoundCastExpression::IsCast(arg)) {
			return nullptr;
		}
		auto &cast = arg.Cast<BoundFunctionExpression>();
		if ((IsJsonTextType(cast.GetReturnType()) || IsJsonoType(cast.GetReturnType())) &&
		    IsShreddedJsonoType(BoundCastExpression::Child(cast).GetReturnType())) {
			return &cast;
		}
		return nullptr;
	}

	// Recognize `arg` (an extract's arg0) as a chain of one or more json-valued extracts over a
	// shredded value, bottoming out at a shredded cast. Fills `prefix` with the accumulated path steps
	// (deepest first) and returns the base shredded cast, or null when `arg` is not such a chain. This
	// is the deforestation hook behind fusing `shredded -> 'a' ->> 'b'`: each json-valued `-> 'k'`
	// materializes its parent subtree only to have the next step index into it, so the chain reads as
	// one deep path off the shred lanes instead. A link is a json-valued extract function
	// (`->`/json_extract, which core json binds over `CAST(shredded AS JSON)`), optionally already
	// wrapped in a CAST-to-JSON/JSONO by an earlier rewrite of an inner link — we run top-down, so the
	// outer sees links raw, but the unwrap keeps recursion robust to either order.
	optional_ptr<BoundFunctionExpression> ShreddedExtractChain(Expression &arg, vector<PathStep> &prefix) {
		Expression *node = &arg;
		if (BoundCastExpression::IsCast(*node)) {
			auto &cast = node->Cast<BoundFunctionExpression>();
			if (IsJsonTextType(cast.GetReturnType()) || IsJsonoType(cast.GetReturnType())) {
				node = BoundCastExpression::ChildMutable(cast).get();
			}
		}
		if (node->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
			return nullptr;
		}
		auto &fn = node->Cast<BoundFunctionExpression>();
		// Only json-valued extract links form the chain: a string-valued extract is the leaf, not a
		// link (it can only sit at the top, handled by the caller).
		if (!IsExtractFunction(fn.Function().GetName().GetIdentifierName()) ||
		    IsStringExtractFunction(fn.Function().GetName().GetIdentifierName()) || fn.GetChildren().size() != 2) {
			return nullptr;
		}
		// The chain must end at a shredded value before its paths are read: over any other JSON, a path
		// jsono refuses (`$.*`) is core json's to read, not an error.
		auto base = ShreddedJsonCast(*fn.GetChildren()[0]);
		if (!base) {
			base = ShreddedExtractChain(*fn.GetChildren()[0], prefix);
			if (!base) {
				return nullptr;
			}
		}
		JsonoPathSpec step;
		if (!TryReadExtractPath(context, fn, step)) {
			return nullptr;
		}
		for (auto &s : step.steps) {
			prefix.push_back(s);
		}
		return base;
	}

	// A constant-path read off a shredded value. A string extract of a shred reads the shred
	// column directly. A non-shred path reads the residual natively (cheap): only shred leaves
	// are stripped, so a non-shred path keeps its own value there. A json-valued extract of a scalar
	// shred reads the lane and the residual together. Any extract of a subtree that contains a stripped
	// shred leaf reconstructs instead — string extracts serialize containers, so they need the leaf as
	// much as json-valued ones — and so does an extract at or inside an array shred.
	unique_ptr<Expression> RewriteShreddedExtract(BoundFunctionExpression &expr,
	                                              BoundFunctionExpression &shredded_cast) {
		bool string_fn = IsStringExtractFunction(expr.Function().GetName().GetIdentifierName());
		// Batch/list path overload: decompose a constant list of paths into a list_value of native
		// per-path extracts, so each element reads its shred lane (with row-group pruning) instead of
		// the whole value being reconstructed + reserialized + reparsed once per row by core json's list
		// overload. A non-decomposable list is left to that overload, whose STRUCT->JSON argument cast
		// the cast visitor reconstructs independently.
		if (expr.GetChildren()[1]->GetReturnType().id() == LogicalTypeId::LIST) {
			return RewriteShreddedListExtract(expr, shredded_cast, string_fn);
		}
		JsonoPathSpec path;
		if (!TryReadExtractPath(context, expr, path)) {
			// Non-constant (or otherwise unreadable) path: leave the plan untouched. The
			// core-named extracts support per-row paths over the reconstruct cast, and the
			// jsono-named extracts already refused such a path at their own bind.
			return nullptr;
		}
		return BuildShreddedPathExtract(shredded_cast, std::move(expr.GetChildrenMutable()[1]), path,
		                                expr.GetReturnType(), string_fn, expr.GetAlias());
	}

	// Build a native single-path extract over a shredded value: read a scalar shred lane directly, or
	// fall back to a native residual / full-reconstruct extract. `path` is consumed and `path_spec` is
	// its parsed form; `value_type` is the extract's result type (VARCHAR for ->>/json_extract_string,
	// JSON/JSONO for the json-valued ->/json_extract). Used once per scalar extract and once per element
	// of a decomposed list extract.
	unique_ptr<Expression> BuildShreddedPathExtract(BoundFunctionExpression &shredded_cast, unique_ptr<Expression> path,
	                                                const JsonoPathSpec &path_spec, const LogicalType &value_type,
	                                                bool string_fn, const Identifier &alias) {
		auto shreds = CollectShreddedShreds(BoundCastExpression::Child(shredded_cast).GetReturnType());
		// Reconstruct-needed reads first, so a container read with a shred living strictly inside the
		// read path (stripped from the residual) reconstructs rather than bare-reading the lane — a
		// bare read would miss the nested shred, and the residual alone misses it too. This also covers
		// an array shred and a read of a subtree holding a stripped leaf. The exact-scalar read below is
		// then reached only when no shred forces reconstruct.
		for (auto &shred : shreds) {
			if (ReadNeedsReconstruct(path_spec.steps, shred)) {
				return MakeReconstructExtract(shredded_cast, std::move(path), value_type, string_fn, alias);
			}
		}
		// An exact match on a scalar (non-list) shred reads the shred lane directly. A string-valued extract
		// reads it bare, with the residual COALESCE fallback dropped when the shred is total, where the
		// statistics prove every row wrote the lane as a type whose conversion keeps the text; elsewhere it
		// goes through the lane read, like a json-valued one: the lane read checks the row's set against the
		// manifest and answers with the value the row wrote.
		for (auto &shred : shreds) {
			if (!PathStepsEqual(shred.steps, path_spec.steps)) {
				continue;
			}
			auto &column = BoundCastExpression::Child(shredded_cast);
			if (string_fn && ShredRetypeKeeps(column, shred, RetypeKeepsExtractText)) {
				return MakeShredRead(column.Copy(), shred, std::move(path), alias);
			}
			if (string_fn && !column.IsVolatile()) {
				auto text = MakeLaneRead(column, shred, path_spec, JsonoInternalLaneExtractStringFunction(shred.type));
				text->SetAlias(alias);
				return text;
			}
			if (column.IsVolatile()) {
				// The lane read names the value several times; the reconstruct evaluates it once.
				return MakeReconstructExtract(shredded_cast, std::move(path), value_type, string_fn, alias);
			}
			auto value = MakeLaneRead(column, shred, path_spec, JsonoInternalLaneExtractFunction(shred.type));
			auto result = BoundCastExpression::AddCastToType(context, std::move(value), value_type);
			result->SetAlias(alias);
			return result;
		}
		// No shred touched this read: serve it natively from the residual.
		return MakeResidualExtract(shredded_cast, std::move(path), value_type, string_fn, alias);
	}

	// Decompose json_extract(_string)(shredded, list_value(p1..pN)) into
	// list_value(extract(p1), ..., extract(pN)) of native per-path reads, matching the cost of N scalar
	// extracts. All-or-nothing: if any element is not a constant readable path, decline so core json's
	// list overload serves the whole list (correct, but reconstructs the whole value per row).
	unique_ptr<Expression> RewriteShreddedListExtract(BoundFunctionExpression &expr,
	                                                  BoundFunctionExpression &shredded_cast, bool string_fn) {
		if (ListType::GetChildType(expr.GetChildren()[1]->GetReturnType()).id() != LogicalTypeId::VARCHAR) {
			return nullptr;
		}
		vector<string> paths;
		if (!TryReadStringListValue(context, *expr.GetChildren()[1], paths)) {
			return nullptr;
		}
		auto element_type = ListType::GetChildType(expr.GetReturnType());
		auto function_name = expr.Function().GetName().GetIdentifierName();
		vector<unique_ptr<Expression>> elements;
		elements.reserve(paths.size());
		for (auto &path_text : paths) {
			auto path_expr = make_uniq<BoundConstantExpression>(Value(path_text));
			JsonoPathSpec path_spec;
			if (!TryReadJsonoPathSpec(context, *path_expr, function_name.c_str(), JsonoPathDialect::Extract,
			                          path_spec)) {
				return nullptr;
			}
			elements.push_back(
			    BuildShreddedPathExtract(shredded_cast, std::move(path_expr), path_spec, element_type, string_fn, ""));
		}
		auto result = BindListValue(std::move(elements), element_type);
		// Match the original list type exactly (JSON aliases VARCHAR; a no-op cast when already equal).
		result = BoundCastExpression::AddCastToType(context, std::move(result), expr.GetReturnType());
		result->SetAlias(expr.GetAlias());
		return result;
	}

	// Bind core's list_value over N same-typed elements. Resolved from the system catalog because jsono
	// does not link core_functions, where list_value lives.
	unique_ptr<Expression> BindListValue(vector<unique_ptr<Expression>> elements, const LogicalType &element_type) {
		auto &catalog = Catalog::GetSystemCatalog(context);
		auto &entry = catalog.GetEntry<ScalarFunctionCatalogEntry>(context, DEFAULT_SCHEMA, "list_value");
		vector<LogicalType> arg_types(elements.size(), element_type);
		auto fun = entry.functions.GetFunctionByArguments(context, arg_types);
		FunctionBinder function_binder(context);
		return function_binder.BindScalarFunction(fun, std::move(elements));
	}

	// jsono_type / jsono_keys over a shredded value: replace the reconstruct cast on the argument
	// with a native residual read when that is value-equivalent, so the scan reads the residual
	// blobs instead of materializing the whole document per row.
	//   - jsono_type/jsono_keys(shredded): the root container type and keys are read from the residual
	//     and verified shred manifest.
	//   - jsono_type/jsono_keys(shredded, path): residual-equivalent when the path resolves to no
	//     shred and holds no shred beneath it, since only shred leaves are stripped from the residual.
	//   - jsono_type(shredded, path) of a scalar shred with no shred beneath it: read off the lane and the
	//     residual together.
	unique_ptr<Expression> ResidualizeIntrospect(BoundFunctionExpression &expr) {
		auto shredded_cast = ShreddedJsonCast(*expr.GetChildren()[0]);
		if (!shredded_cast) {
			return nullptr;
		}
		if (expr.GetChildren().size() == 1) {
			if (expr.Function().GetName() == "jsono_type") {
				expr.GetChildrenMutable()[0] = ResidualReinterpret(BoundCastExpression::Child(*shredded_cast),
				                                                   ResidualPolicy::Checked, NullDocument::WholeValue);
			} else if (expr.Function().GetName() == "jsono_keys") {
				auto bind_data =
				    BuildJsonoShreddedKeysBindData(BoundCastExpression::Child(*shredded_cast).GetReturnType());
				vector<unique_ptr<Expression>> children;
				children.push_back(ResidualReinterpret(BoundCastExpression::Child(*shredded_cast),
				                                       ResidualPolicy::PathScoped, NullDocument::WholeValue));
				BoundScalarFunction bound_function(MakeJsonoInternalShreddedKeysFunction());
				bound_function.SetReturnType(expr.GetReturnType());
				auto result = make_uniq<BoundFunctionExpression>(std::move(bound_function), std::move(children),
				                                                 std::move(bind_data));
				result->SetAlias(expr.GetAlias());
				return result;
			}
			return nullptr;
		}
		JsonoPathSpec path;
		if (!TryReadExtractPath(context, expr, path)) {
			return nullptr;
		}
		auto &column = BoundCastExpression::Child(*shredded_cast);
		auto shreds = CollectShreddedShreds(column.GetReturnType());
		for (auto &shred : shreds) {
			if (ReadNeedsReconstruct(path.steps, shred)) {
				return nullptr;
			}
		}
		for (auto &shred : shreds) {
			if (!PathStepsEqual(shred.steps, path.steps)) {
				continue;
			}
			if (expr.Function().GetName() != "jsono_type" || column.IsVolatile()) {
				return nullptr;
			}
			auto result = MakeLaneRead(column, shred, path, JsonoInternalLaneTypeFunction(shred.type));
			result->SetAlias(expr.GetAlias());
			return result;
		}
		expr.GetChildrenMutable()[0] =
		    ResidualReinterpret(column, ResidualPolicy::PathScoped, NullDocument::BodyAndMarker);
		return nullptr;
	}

	unique_ptr<Expression> ResidualizeShreddedArrayLength(BoundFunctionExpression &expr) {
		auto shredded_cast = ShreddedJsonCast(*expr.GetChildren()[0]);
		if (!shredded_cast) {
			return nullptr;
		}
		auto bind_data = make_uniq<JsonoShreddedArrayLengthBindData>();
		auto signatures = make_shared_ptr<vector<JsonoShredSignature>>();
		JsonoBuildShredSignatures(BoundCastExpression::Child(*shredded_cast).GetReturnType(), *signatures);
		bind_data->signatures = std::move(signatures);
		if (expr.GetChildren().size() == 2) {
			bind_data->path = make_uniq<JsonoPathSpec>(expr.BindInfo()->Cast<JsonoSinglePathBindData>().path);
		}
		vector<unique_ptr<Expression>> children;
		children.push_back(
		    ResidualReinterpret(BoundCastExpression::Child(*shredded_cast), ResidualPolicy::PathScoped,
		                        bind_data->path ? NullDocument::BodyAndMarker : NullDocument::WholeValue));
		BoundScalarFunction bound_function(MakeJsonoInternalShreddedArrayLengthFunction());
		bound_function.SetReturnType(expr.GetReturnType());
		auto result =
		    make_uniq<BoundFunctionExpression>(std::move(bound_function), std::move(children), std::move(bind_data));
		result->SetAlias(expr.GetAlias());
		return result;
	}

	// struct_extract_at(child, one_based): 1-based positional struct field read.
	unique_ptr<Expression> StructExtractAt(unique_ptr<Expression> child, int64_t one_based) {
		FunctionBinder function_binder(context);
		vector<unique_ptr<Expression>> se_children;
		se_children.push_back(std::move(child));
		se_children.push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(one_based)));
		return function_binder.BindScalarFunction(StructExtractAtFun::GetFunction(), std::move(se_children));
	}

	// Scalar shred `child_index` (0-based over the shred set) of a shredded column, navigated to its
	// bare lane: column -> [1] jsono -> [2] shreds -> [<path> field, found BY NAME]. The `shreds`
	// struct's field order is not fixed — a set-op merge of a narrow and a wide shred set
	// (CombineStructTypes) can push the marker/spill columns and shreds out of their canonical
	// relative positions (see MatchJsonoLayoutField) — so the shred's actual struct position is
	// looked up by name rather than computed from spill_columns. Only ever called for scalar shreds
	// (every reconstruct/read site gates list shreds out before reaching here).
	unique_ptr<Expression> ShredExtract(const Expression &column, idx_t child_index) {
		JsonoLayoutType layout;
		TryParseJsonoLayoutType(column.GetReturnType(), layout);
		auto &layout_type = StructType::GetChildTypes(column.GetReturnType())[0].second;
		auto &shreds_type = StructType::GetChildTypes(layout_type)[1].second;
		auto field_index = JsonoFindShredsFieldIndex(shreds_type, layout.shreds[child_index].first.GetIdentifierName());
		if (field_index == DConstants::INVALID_INDEX) {
			// The name came from this very type's parsed layout, so it is always there. Refusing loudly
			// rather than asserting keeps a release build (where D_ASSERT is stripped) from folding
			// INVALID_INDEX into a positional read of some unrelated field.
			throw InternalException("jsono: shred '%s' is absent from the shreds struct it was parsed from",
			                        layout.shreds[child_index].first);
		}
		auto shreds = StructExtractAt(StructExtractAt(column.Copy(), 1), 2);
		return StructExtractAt(std::move(shreds), int64_t(field_index + 1));
	}

	// True when statistics proved this shred carries no SQL NULL anywhere in the table: NULL-shred
	// <=> value-in-residual, so a null-free shred means no row was narrowed for this path and the
	// residual COALESCE fallback is provably dead. The shred read can then be a plain struct_extract,
	// which the planner pushes MIN/MAX/filter into the scan zone-map. Fail-safe: a column that is not
	// a bare base-table reference (a projection-wrapped value, a CTE, an expression result) is absent
	// from the map and stays non-total, so the COALESCE form is kept.
	bool ShredIsTotal(const Expression &column, idx_t child_index) {
		return !ShredProofOf(column, child_index).may_miss;
	}

	// The statistics' proof of one shred of `column`; nothing is proven for a column that is not a bare base-table
	// reference.
	ShredProof ShredProofOf(const Expression &column, idx_t child_index) {
		if (column.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
			return ShredProof();
		}
		auto &column_ref = column.Cast<BoundColumnRefExpression>();
		auto entry = totality.find(column_ref.Binding());
		if (entry == totality.end() || child_index >= entry->second.size()) {
			return ShredProof();
		}
		return entry->second[child_index];
	}

	// Whether every row of `column` wrote the shred as a type whose conversion to the lane's leaves `keeps` true —
	// RetypeKeepsExtractText for the bare `->>` read, RetypeKeepsTypedCast for the folded CAST of it.
	template <class KEEPS>
	bool ShredRetypeKeeps(const Expression &column, const JsonoShred &shred, KEEPS keeps) {
		auto written = ShredProofOf(column, shred.child_index).written;
		auto carried = JsonoScalarPrimitiveFromType(shred.type, "jsono shred read plan");
		if (written == 0) {
			return false;
		}
		for (auto primitive :
		     {JsonoScalarPrimitive::Varchar, JsonoScalarPrimitive::Bigint, JsonoScalarPrimitive::Ubigint,
		      JsonoScalarPrimitive::Double, JsonoScalarPrimitive::Boolean}) {
			if ((written & WrittenBit(primitive)) && !keeps(primitive, carried)) {
				return false;
			}
		}
		return true;
	}

	// Whether no row of `column` wrote any lane as another type than the column carries it.
	bool ColumnRetypeFree(const Expression &column) {
		for (auto &shred : CollectShreddedShreds(column.GetReturnType())) {
			if (!ShredProofOf(column, shred.child_index).retype_free) {
				return false;
			}
		}
		return true;
	}

	// Rebuild the body struct (STRUCT(slots,key_heap,string_heap,skips,lengths,nums)) with the
	// per-row shred manifest stripped out of its skips blob, so downstream reads see a manifest-free
	// residual. Used only by the soft residual reinterpret (the shred-lane read fallback).
	unique_ptr<Expression> StripManifestBody(const Expression &body_struct) {
		FunctionBinder function_binder(context);
		auto body_type = JsonoBodyStructType();
		vector<unique_ptr<Expression>> body_children;
		idx_t i = 0;
		for (auto &body_field : StructType::GetChildTypes(body_type)) {
			auto field = StructExtractAt(body_struct.Copy(), int64_t(++i));
			if (body_field.first.GetIdentifierName() == "skips") {
				vector<unique_ptr<Expression>> strip_children;
				strip_children.push_back(std::move(field));
				field = function_binder.BindScalarFunction(JsonoStripManifestFunction(), std::move(strip_children));
			}
			field->SetAlias(body_field.first);
			body_children.push_back(std::move(field));
		}
		return BindStructPack(function_binder, std::move(body_children));
	}

	// Read only the residual body of a shredded column as plain JSONO: extract its `body$2` struct
	// (layout field [1] -> body [1], already STRUCT(slots,key_heap,string_heap,skips,...)) and wrap it
	// back into the plain layout STRUCT("jsono" STRUCT("body$2" ...)). The result type IS plain JSONO, so
	// the cast is a no-op reinterpret rather than a reconstruction.
	//
	// `policy` selects which manifest discipline the residual carries.
	//
	// Checked wraps the reinterpret in __jsono_internal_checked_residual against the column type's
	// shreds, so a row narrowed by a raw struct cast fails loud on every residual read instead of
	// silently reading an incomplete residual. It is the policy for whole-value reads, which consume
	// the whole document and are wrong about it the moment any path was stripped.
	//
	// PathScoped keeps the manifest in the residual but leaves the verdict to the reader's own
	// point-read guard (CheckPathMiss / CheckContainerRead), which throws exactly when the narrowing
	// reaches the path being read. A path read is answered correctly whenever the loss is elsewhere in
	// the document, so verifying the whole manifest per row rejects reads whose answer is right — and
	// pays the manifest walk on every row of every scan to do it. This is what makes an optimizer-
	// rewritten `->>` agree with the same read spelled as jsono_extract_string, which was always
	// point-read.
	//
	// Stripped removes the per-row manifest: it backs the COALESCE fallback of a shred-lane read,
	// where the path IS a lane in the type (so narrowing is impossible) and an absent residual path
	// must read as plain NULL — the lane holds the value. Stripping makes the fallback safe under
	// EAGER evaluation (the projector fuse, any hoist out of the COALESCE), which the point-read guard
	// would otherwise turn into a narrowing throw on every row whose value lives in its lane.
	enum class ResidualPolicy : uint8_t { Checked, PathScoped, Stripped };

	// Which rows the residual reads as a SQL NULL document.
	//
	// WholeValue asks the column itself, which reads every lane off the disk: a Parquet or DuckLake scan
	// assembles the struct's validity from all of its leaves. It belongs to reads of the whole document.
	//
	// BodyAndMarker is the rule of a path read (docs/jsono_format.md): the document is absent when its
	// body and its shred-set marker are both NULL. A lost body under a live marker stays a document and
	// fails loud in the row reader; a plain document widened to the shredded type has a body and no
	// marker and stays a document too. The marker goes first: its statistics let the planner drop the
	// test from a scan that has no NULL document.
	enum class NullDocument : uint8_t { WholeValue, BodyAndMarker };

	unique_ptr<Expression> MakeIsNull(unique_ptr<Expression> value) {
		auto is_null = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_IS_NULL, LogicalType::BOOLEAN);
		is_null->GetChildrenMutable().push_back(std::move(value));
		return std::move(is_null);
	}

	unique_ptr<Expression> ShredSetMarker(const Expression &column) {
		auto &layout_type = StructType::GetChildTypes(column.GetReturnType())[0].second;
		auto marker_index =
		    JsonoFindShredsFieldIndex(StructType::GetChildTypes(layout_type)[1].second, JsonoShredSetName());
		return StructExtractAt(StructExtractAt(StructExtractAt(column.Copy(), 1), 2), int64_t(marker_index + 1));
	}

	unique_ptr<Expression> IsNullDocument(const Expression &column, NullDocument null_document) {
		switch (null_document) {
		case NullDocument::WholeValue:
			return MakeIsNull(column.Copy());
		case NullDocument::BodyAndMarker: {
			return make_uniq<BoundConjunctionExpression>(
			    ExpressionType::CONJUNCTION_AND, MakeIsNull(ShredSetMarker(column)),
			    MakeIsNull(StructExtractAt(StructExtractAt(column.Copy(), 1), 1)));
		}
		}
		throw InternalException("jsono: unhandled null-document rule");
	}

	unique_ptr<Expression> ResidualReinterpret(const Expression &column, ResidualPolicy policy,
	                                           NullDocument null_document) {
		FunctionBinder function_binder(context);
		auto body_struct = StructExtractAt(StructExtractAt(column.Copy(), 1), 1);
		auto body = policy == ResidualPolicy::Stripped ? StripManifestBody(*body_struct) : std::move(body_struct);
		body->SetAlias(Identifier(JsonoBodyName()));
		vector<unique_ptr<Expression>> inner_children;
		inner_children.push_back(std::move(body));
		auto inner = BindStructPack(function_binder, std::move(inner_children));
		inner->SetAlias(Identifier(JsonoLayoutName()));
		vector<unique_ptr<Expression>> outer_children;
		outer_children.push_back(std::move(inner));
		auto outer = BindStructPack(function_binder, std::move(outer_children));
		auto residual = BoundCastExpression::AddCastToType(context, std::move(outer), JsonoType());
		JsonoLayoutType layout;
		if (policy == ResidualPolicy::Checked && TryParseJsonoLayoutType(column.GetReturnType(), layout) &&
		    !layout.shreds.empty()) {
			// The signatures the residual check verifies each row's manifest against, derived from the
			// column's own type through the one builder every other reader uses.
			std::vector<JsonoShredSignature> signatures;
			jsono::JsonoBuildShredSignatures(column.GetReturnType(), signatures);
			auto shreds = make_uniq<BoundConstantExpression>(JsonoShredSignaturesToValue(signatures));
			vector<unique_ptr<Expression>> check_children;
			check_children.push_back(std::move(residual));
			check_children.push_back(std::move(shreds));
			residual = function_binder.BindScalarFunction(JsonoCheckedResidualFunction(), std::move(check_children));
		}
		auto null_jsono = make_uniq<BoundConstantExpression>(Value(JsonoType()));
		return make_uniq<BoundCaseExpression>(IsNullDocument(column, null_document), std::move(null_jsono),
		                                      std::move(residual));
	}

	// Read an exact scalar shred (`function` picks the JSON value, its type name, its `->>` text or that
	// text cast to the lane's type): the lane where it carries the value, the residual everywhere else.
	// One function over both instead of the COALESCE: a lane DuckDB converted after the write holds
	// another value than the row wrote, so the row's set is checked against its manifest on the rows the
	// lane answers too, and the read answers with the written value.
	unique_ptr<Expression> MakeLaneRead(const Expression &column, const JsonoShred &shred, const JsonoPathSpec &path,
	                                    ScalarFunction function, bool try_cast = false) {
		std::vector<JsonoShredSignature> signatures;
		JsonoBuildShredSignatures(column.GetReturnType(), signatures);
		auto bind_data = make_uniq<JsonoLaneReadBindData>(path, std::move(signatures[shred.child_index]),
		                                                  JsonoLayoutHashOf(column.GetReturnType()), try_cast);
		vector<unique_ptr<Expression>> children;
		children.push_back(ResidualReinterpret(column, ResidualPolicy::PathScoped, NullDocument::BodyAndMarker));
		children.push_back(ShredExtract(column, shred.child_index));
		// The grammar takes a marker of any integer type (a generic write can retype it); one that is no hash
		// of ours names no set, which reads as unknown.
		children.push_back(
		    BoundCastExpression::AddCastToType(context, ShredSetMarker(column), LogicalType::BIGINT, true));
		function.SetSerializeCallback(JsonoInternalSerializeUnsupported<BoundScalarFunction>);
		function.SetDeserializeCallback(JsonoInternalDeserializeUnsupported<BoundScalarFunction>);
		auto return_type = function.GetReturnType();
		BoundScalarFunction bound_function(std::move(function));
		bound_function.SetReturnType(return_type);
		return make_uniq<BoundFunctionExpression>(std::move(bound_function), std::move(children), std::move(bind_data));
	}

	// Extract a non-shred path natively from the residual JSONO, matching a
	// non-shredded column's extract cost — no serialize/parse round-trip through core
	// json. Correct because only shred leaves are stripped: a non-shred scalar keeps its
	// value, and a json-valued read overlapping a stripped shred already reconstructed.
	unique_ptr<Expression> MakeResidualExtract(BoundFunctionExpression &shredded_cast, unique_ptr<Expression> path,
	                                           const LogicalType &value_type, bool string_fn, const Identifier &alias) {
		return MakeNativeExtractOver(context,
		                             ResidualReinterpret(BoundCastExpression::Child(shredded_cast),
		                                                 ResidualPolicy::PathScoped, NullDocument::BodyAndMarker),
		                             std::move(path), value_type, string_fn, alias);
	}

	// A shredded read whose value the residual alone cannot serve — a leaf of it is stripped into a
	// shred, or the read is at or inside a shredded array:
	// reconstruct the full plain JSONO value (the array-aware reconstruct cast) and extract natively.
	// This keeps the result on jsono's own renderer, so it is byte-identical to to_json and a plain
	// read instead of diverging through core json's normalizing/uppercasing `->>`.
	unique_ptr<Expression> MakeReconstructExtract(BoundFunctionExpression &shredded_cast, unique_ptr<Expression> path,
	                                              const LogicalType &value_type, bool string_fn,
	                                              const Identifier &alias) {
		auto reconstruct =
		    BoundCastExpression::AddCastToType(context, BoundCastExpression::Child(shredded_cast).Copy(), JsonoType());
		return MakeNativeExtractOver(context, std::move(reconstruct), std::move(path), value_type, string_fn, alias);
	}

	// Detect CAST(string-shred-extract AS T) where the shred's own type is exactly T, and
	// fold it to a direct typed read so the cast no longer round-trips through VARCHAR.
	unique_ptr<Expression> TryFoldTypedShredCast(BoundFunctionExpression &expr) {
		auto &target = expr.GetReturnType();
		if (target.id() == LogicalTypeId::VARCHAR || IsJsonTextType(target) ||
		    BoundCastExpression::Child(expr).GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
			return nullptr;
		}
		auto &fn = BoundCastExpression::ChildMutable(expr)->Cast<BoundFunctionExpression>();
		if (!IsStringExtractFunction(fn.Function().GetName().GetIdentifierName()) || fn.GetChildren().size() != 2) {
			return nullptr;
		}
		auto shredded_cast = ShreddedJsonCast(*fn.GetChildren()[0]);
		if (!shredded_cast) {
			return nullptr;
		}
		JsonoPathSpec path;
		if (!TryReadExtractPath(context, fn, path)) {
			return nullptr;
		}
		for (auto &shred : CollectShreddedShreds(BoundCastExpression::Child(*shredded_cast).GetReturnType())) {
			// MakeTypedShredRead reads a bare scalar lane via ShredExtract; a list shred is reconstructed
			// element-wise instead, so folding it crashes the extract. Leave the inner
			// `->>` to RewriteShreddedExtract (which reconstructs for list shreds) and the cast on top.
			if (!PathStepsEqual(shred.steps, path.steps) || shred.type != target || IsShredListType(shred.type)) {
				continue;
			}
			// The bare typed read holds where the statistics prove every row wrote the lane as a type whose
			// conversion keeps the cast; elsewhere the lane read casts the text of the value the row wrote.
			auto &column = BoundCastExpression::Child(*shredded_cast);
			if (ShredRetypeKeeps(column, shred, RetypeKeepsTypedCast)) {
				return MakeTypedShredRead(std::move(BoundCastExpression::ChildMutable(*shredded_cast)), shred,
				                          std::move(fn.GetChildrenMutable()[1]), target,
				                          BoundCastExpression::IsTryCast(expr), expr.GetAlias());
			}
			if (column.IsVolatile()) {
				return nullptr;
			}
			auto typed = MakeLaneRead(column, shred, path, JsonoInternalLaneCastFunction(shred.type),
			                          BoundCastExpression::IsTryCast(expr));
			typed->SetAlias(expr.GetAlias());
			return typed;
		}
		return nullptr;
	}

	// Wrap a shred's primary read in a residual-fallback COALESCE — unless statistics prove the
	// shred total, in which case the primary reads bare so the planner pushes it into the scan
	// zone-map. `primary` is the already-rendered shred read (the typed value, or its text);
	// `finish_fallback` adapts the native residual text extract to the COALESCE result type (a cast
	// to the target for a typed read, identity for a text read).
	template <class FinishFallback>
	unique_ptr<Expression> EmitShredRead(const Expression &column, const JsonoShred &shred,
	                                     unique_ptr<Expression> primary, unique_ptr<Expression> path,
	                                     const LogicalType &result_type, FinishFallback finish_fallback,
	                                     const Identifier &alias) {
		if (ShredIsTotal(column, shred.child_index)) {
			primary->SetAlias(alias);
			return primary;
		}
		FunctionBinder function_binder(context);
		auto path_type = path->GetReturnType().IsIntegral() ? LogicalType::BIGINT : LogicalType::VARCHAR;
		// Soft residual: this fallback only runs for rows whose value diverted into the residual (the
		// lane is NULL). A non-diverted row's lane already won the COALESCE, so a residual miss here
		// must read as NULL, not a narrowing throw — see ResidualReinterpret.
		auto residual = ResidualReinterpret(column, ResidualPolicy::Stripped, NullDocument::BodyAndMarker);
		vector<unique_ptr<Expression>> ext_children;
		ext_children.push_back(std::move(residual));
		ext_children.push_back(std::move(path));
		auto fallback_text =
		    function_binder.BindScalarFunction(JsonoExtractStringFunction(path_type), std::move(ext_children));
		auto coalesce = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_COALESCE, result_type);
		coalesce->GetChildrenMutable().push_back(std::move(primary));
		coalesce->GetChildrenMutable().push_back(finish_fallback(std::move(fallback_text)));
		coalesce->SetAlias(alias);
		return std::move(coalesce);
	}

	// Read a typed shred directly as its own type T. The fallback re-extracts from the residual as
	// text and casts to T, matching the original CAST's try/strict mode, so a value kept in the
	// residual still resolves; COALESCE short-circuits so a homogeneous shred stays a plain typed
	// struct_extract (with column statistics), and a provably total shred drops the fallback to a
	// bare struct_extract the planner pushes into the scan.
	unique_ptr<Expression> MakeTypedShredRead(unique_ptr<Expression> column, const JsonoShred &shred,
	                                          unique_ptr<Expression> path, const LogicalType &target, bool try_cast,
	                                          const Identifier &alias) {
		auto primary = ShredExtract(*column, shred.child_index);
		return EmitShredRead(
		    *column, shred, std::move(primary), std::move(path), target,
		    [&](unique_ptr<Expression> fallback_text) {
			    return BoundCastExpression::AddCastToType(context, std::move(fallback_text), target, try_cast);
		    },
		    alias);
	}

	// Read a string-extracted shred (the `->>` text form). A VARCHAR shred already holds that text;
	// a DOUBLE shred renders through jsono's own EmitDouble (DuckDB's DOUBLE->VARCHAR cast diverges);
	// any other typed shred casts to VARCHAR. Each falls back to a native residual text extract for
	// its NULL-lane rows (EmitShredRead), and COALESCE short-circuits per row.
	unique_ptr<Expression> MakeShredRead(unique_ptr<Expression> column, const JsonoShred &shred,
	                                     unique_ptr<Expression> path, const Identifier &alias) {
		auto shred_value = ShredExtract(*column, shred.child_index);
		unique_ptr<Expression> primary;
		if (shred.type.id() == LogicalTypeId::VARCHAR) {
			// A VARCHAR shred holds the `->>` text whenever the lane carries the value.
			primary = std::move(shred_value);
		} else if (shred.type.id() == LogicalTypeId::DOUBLE) {
			// DuckDB's native DOUBLE->VARCHAR cast (1e+16) diverges from jsono's canonical JSON number
			// text (10000000000000000.0, == to_json and a plain `->>`). A typed DOUBLE shred only ever
			// holds a binary double (a text number fails the kind gate and stays in the residual), so
			// its sole canonical text is jsono's own EmitDouble — render through that.
			vector<unique_ptr<Expression>> double_text_children;
			double_text_children.push_back(std::move(shred_value));
			BoundScalarFunction bound_function(MakeJsonoInternalDoubleTextFunction());
			bound_function.SetReturnType(LogicalType::VARCHAR);
			primary =
			    make_uniq<BoundFunctionExpression>(std::move(bound_function), std::move(double_text_children), nullptr);
		} else {
			primary = BoundCastExpression::AddCastToType(context, std::move(shred_value), LogicalType::VARCHAR);
		}
		// The fallback is a native residual text extract, already VARCHAR, so the finisher is identity.
		// A non-total shred keeps it — including a multi-file read that unioned a narrower shred set
		// (union_by_name / DuckLake schema evolution) and NULL-filled this lane while the value stays in
		// the residual: ShredIsTotal's per-file shred-set coverage check keeps the fallback so the
		// residual value is read instead of a silent NULL.
		return EmitShredRead(
		    *column, shred, std::move(primary), std::move(path), LogicalType::VARCHAR,
		    [](unique_ptr<Expression> fallback_text) { return fallback_text; }, alias);
	}

	// Reconstruct with a constant-size expression tree. The patch function receives the shredded
	// column once and executes the bind-time typed constructor plan internally; list and
	// prefix-overlapping shapes use the general reconstruct cast.
	unique_ptr<Expression> ReconstructShreddedToJson(unique_ptr<Expression> column) {
		auto alias = column->GetAlias();
		auto shreds = CollectShreddedShreds(column->GetReturnType());
		bool needs_full_reconstruct = false;
		bool has_list_shreds = false;
		bool direct_list_render = true;
		for (idx_t i = 0; i < shreds.size() && !needs_full_reconstruct; i++) {
			for (auto &step : shreds[i].steps) {
				// An empty-key lane cannot ride the patch tree: the patch carries keys as STRUCT field
				// names, and a STRUCT with an empty field name is an unnamed struct to DuckDB. The full
				// reconstruct overlays lanes by path bytes, so it renders such a lane correctly.
				if (step.key.empty()) {
					needs_full_reconstruct = true;
					break;
				}
			}
			if (needs_full_reconstruct) {
				break;
			}
			if (IsShredListType(shreds[i].type)) {
				has_list_shreds = true;
				if (shreds[i].steps.size() != 1) {
					direct_list_render = false;
				}
			}
			for (idx_t j = i + 1; j < shreds.size(); j++) {
				if (!ShredPathsOverlap(shreds[i].steps, shreds[j].steps)) {
					continue;
				}
				if (IsShredListType(shreds[i].type) || IsShredListType(shreds[j].type)) {
					direct_list_render = false;
				}
				if (shreds[i].steps.size() != shreds[j].steps.size()) {
					needs_full_reconstruct = true;
					break;
				}
			}
		}
		if (has_list_shreds && direct_list_render && !needs_full_reconstruct) {
			auto function = MakeJsonoShreddedListsToJsonFunction(column->GetReturnType());
			vector<unique_ptr<Expression>> children;
			children.push_back(std::move(column));
			BoundScalarFunction bound_function(std::move(function));
			bound_function.SetReturnType(LogicalType::JSON());
			auto result = make_uniq<BoundFunctionExpression>(std::move(bound_function), std::move(children), nullptr);
			result->SetAlias(alias);
			return std::move(result);
		}
		needs_full_reconstruct = needs_full_reconstruct || has_list_shreds;
		if (needs_full_reconstruct) {
			auto plain = BoundCastExpression::AddCastToType(context, std::move(column), JsonoType());
			auto json = BoundCastExpression::AddCastToType(context, std::move(plain), LogicalType::JSON());
			json->SetAlias(alias);
			return json;
		}

		FunctionBinder function_binder(context);
		auto is_null = MakeIsNull(column->Copy());
		// The patch reads lane values as the column carries them, so a column the statistics do not prove free of
		// converted lanes is first restored to the values its rows wrote. The residual and the patch both read the
		// restored value: a value the carried lane type cannot hold moves into the residual.
		if (!ColumnRetypeFree(*column)) {
			auto restore = MakeJsonoRestoreWrittenLanesFunction(column->GetReturnType());
			vector<unique_ptr<Expression>> restore_children;
			restore_children.push_back(std::move(column));
			BoundScalarFunction bound_restore(std::move(restore));
			bound_restore.SetReturnType(restore_children[0]->GetReturnType());
			column = make_uniq<BoundFunctionExpression>(std::move(bound_restore), std::move(restore_children), nullptr);
		}
		auto residual = ResidualReinterpret(*column, ResidualPolicy::Checked, NullDocument::WholeValue);
		auto patch_function = JsonoShreddedPatchFunction(column->GetReturnType());
		patch_function.SetSerializeCallback(JsonoInternalSerializeUnsupported<BoundScalarFunction>);
		patch_function.SetDeserializeCallback(JsonoInternalDeserializeUnsupported<BoundScalarFunction>);
		vector<unique_ptr<Expression>> patch_children;
		patch_children.push_back(std::move(column));
		auto patch = function_binder.BindScalarFunction(std::move(patch_function), std::move(patch_children));
		vector<unique_ptr<Expression>> overlay_children;
		overlay_children.push_back(std::move(residual));
		overlay_children.push_back(std::move(patch));
		auto merged = function_binder.BindScalarFunction(JsonoOverlayFunction(), std::move(overlay_children));
		auto json = BoundCastExpression::AddCastToType(context, std::move(merged), LogicalType::JSON());
		auto null_json = make_uniq<BoundConstantExpression>(Value(LogicalType::JSON()));
		auto result = make_uniq<BoundCaseExpression>(std::move(is_null), std::move(null_json), std::move(json));
		result->SetAlias(alias);
		return std::move(result);
	}

	ClientContext &context;
	const ShredTotalityMap &totality;
};

//===--------------------------------------------------------------------===//
// Lossless shredded-cast normalization
//
// DuckDB's by-name struct cast between two JSONO types with different shred sets (an INSERT into a
// column shredded differently, a set-operation branch widening to the merged shred union, a
// CASE/COALESCE arm) maps the shreds it can and NULL-fills or drops the rest. NULL-filling a shred is
// harmless — the value stayed in the residual and every reader falls back there — but dropping a
// shred loses the value (it was stripped out of the residual when the source was written), and a
// shred the cast converts to a different type silently changes the value's JSON type. Rewrite every
// such cast into reconstruct-to-plain + reshred-to-target, which is lossless by construction (a
// path that cannot keep its shred falls back into the residual) and gives set operations
// byte-identical encodings (honest UNION DISTINCT / GROUP BY comparison). Type-preserving: the
// replacement returns exactly the cast's target type, so the plan needs no retyping. Without the
// extension optimizer the raw struct cast still binds; a shred it drops or converts is then caught
// at read time by the shred manifest stored in the residual (fail loud, not silent).
//===--------------------------------------------------------------------===//

// Reshred `column` (a plain or shredded jsono value) to the shred set of `target` through
// __jsono_internal_reshred, whose bind decodes the lanes from `target` itself, so the expression
// re-binds identically on plan deserialization. The bind plans a single-pass reshred when every
// source shred survives into the target; otherwise it routes through the lossless reconstruct
// cast itself. A plain `target` declares no lanes, so the plain reconstruct IS the target.
unique_ptr<Expression> MakeReshredExpression(ClientContext &context, unique_ptr<Expression> column,
                                             const LogicalType &target) {
	auto alias = column->GetAlias();
	if (column->GetReturnType() == target) {
		return column;
	}
	unique_ptr<Expression> result;
	if (IsJsonoType(target)) {
		result = BoundCastExpression::AddCastToType(context, std::move(column), JsonoType());
	} else {
		// The target rides in as a NULL constant OF the target type — the lanes are declared
		// STRUCTURALLY, not as spec text. Text would be a lossy channel in both halves: a lane name
		// re-read as a path spelling mints a lane for a path nothing has, and a rendered element struct
		// comes back through DuckDB's type parser with `id` and `ID` folded into one subfield, which is
		// the very collapse the lane-name codec exists to make unrepresentable. A bound constant carries
		// its LogicalType through plan (de)serialization, so the re-bind decodes the same lanes.
		auto target_constant = make_uniq<BoundConstantExpression>(Value(target));
		vector<unique_ptr<Expression>> children;
		children.push_back(std::move(column));
		children.push_back(std::move(target_constant));
		FunctionBinder function_binder(context);
		result = function_binder.BindScalarFunction(JsonoReshredFunction(), std::move(children));
		if (result->GetReturnType() != target) {
			// The bind decoded `target`'s lane names and re-encoded them building its own return type,
			// so this is also a `Encode ∘ Decode == id` self-test: codec drift, or drift in the canonical
			// field order the two sides sort by, surfaces here.
			throw InternalException("jsono cast normalization: reshred type mismatch");
		}
	}
	result->SetAlias(alias);
	return result;
}

bool SameShredSet(const child_list_t<LogicalType> &a, const child_list_t<LogicalType> &b) {
	return a.size() == b.size() && JsonoSortedShreds(a) == JsonoSortedShreds(b);
}

// DuckDB's expression rewriter moves a cast off a comparison or IN operand onto the constant side when
// BoundCastExpression::CastIsInvertible says so, and it says so for every STRUCT -> STRUCT pair. For
// a shredded -> plain cast that turns the constant into a by-name plain -> shredded cast folded on
// the spot, outside the plan: the same document in a different encoding (everything in the residual,
// shreds NULL), and the byte-wise struct comparison answers as if the values differed. A function
// call is not a cast, so the rule leaves the reconstruct where it is. Every comparison operand, not
// only one against a foldable side: the same rewriter pass folds the other side first (a CASE with a
// constant condition, say), so foldability here does not predict the move. Only comparison operands:
// a reconstruct cast elsewhere is what the extract rewrites recognize to read lanes directly.
void PinReconstructCastOperand(unique_ptr<Expression> &operand) {
	if (!BoundCastExpression::IsCast(*operand)) {
		return;
	}
	auto &cast = operand->Cast<BoundFunctionExpression>();
	if (BoundCastExpression::IsTryCast(cast) || !IsJsonoType(cast.GetReturnType()) ||
	    !IsShreddedJsonoType(BoundCastExpression::Child(cast).GetReturnType())) {
		return;
	}
	auto alias = operand->GetAlias();
	operand = MakeJsonoReconstructExpression(std::move(BoundCastExpression::ChildMutable(cast)));
	operand->SetAlias(alias);
}

void PinReconstructCastOperands(Expression &expr) {
	if (BoundComparisonExpression::IsComparison(expr)) {
		auto &comparison = expr.Cast<BoundFunctionExpression>();
		PinReconstructCastOperand(BoundComparisonExpression::LeftMutable(comparison));
		PinReconstructCastOperand(BoundComparisonExpression::RightMutable(comparison));
		return;
	}
	if (expr.GetExpressionType() == ExpressionType::COMPARE_IN ||
	    expr.GetExpressionType() == ExpressionType::COMPARE_NOT_IN) {
		PinReconstructCastOperand(expr.Cast<BoundOperatorExpression>().GetChildrenMutable()[0]);
	}
}

void NormalizeShreddedCastsInExpression(ClientContext &context, unique_ptr<Expression> &expr) {
	EnumerateChildrenAndLambdaBody(
	    context, *expr, [&](unique_ptr<Expression> &child) { NormalizeShreddedCastsInExpression(context, child); });
	PinReconstructCastOperands(*expr);
	if (!BoundCastExpression::IsCast(*expr)) {
		return;
	}
	auto &cast = expr->Cast<BoundFunctionExpression>();
	if (!IsShreddedJsonoType(cast.GetReturnType())) {
		return;
	}
	auto &source_type = BoundCastExpression::Child(cast).GetReturnType();
	if (!IsJsonoType(source_type) && !IsShreddedJsonoType(source_type)) {
		return;
	}
	JsonoLayoutType target_layout;
	TryParseJsonoLayoutType(cast.GetReturnType(), target_layout);
	if (IsShreddedJsonoType(source_type)) {
		JsonoLayoutType source_layout;
		TryParseJsonoLayoutType(source_type, source_layout);
		// Same shred set, different field order (a set-operation merged type lists the left
		// branch's shreds first): the by-name cast only reorders shreds and is lossless as is.
		if (SameShredSet(source_layout.shreds, target_layout.shreds)) {
			return;
		}
	}
	auto alias = expr->GetAlias();
	auto target = cast.GetReturnType();
	// The reshred constructor canonicalizes shred order (sorted by encoded lane name — which the
	// order-preserving codec makes path order too, see JsonoSortedShreds), so reshred to the canonical
	// type first and let a reorder-only by-name cast produce the exact target type.
	auto canonical_type = JsonoCanonicalShreddedType(target_layout.shreds, "jsono cast normalization");
	auto replacement =
	    MakeReshredExpression(context, std::move(BoundCastExpression::ChildMutable(cast)), canonical_type);
	if (canonical_type != target) {
		replacement = BoundCastExpression::AddCastToType(context, std::move(replacement), target);
	}
	replacement->SetAlias(alias);
	expr = std::move(replacement);
}

void NormalizeShreddedCasts(ClientContext &context, LogicalOperator &op) {
	for (auto &child : op.children) {
		NormalizeShreddedCasts(context, *child);
	}
	// EnumerateExpressions reaches every top-level expression of the operator, including the
	// operator-specific ones (a DISTINCT's targets, an ORDER BY's keys) plain `op.expressions`
	// iteration would miss.
	LogicalOperatorVisitor::EnumerateExpressions(
	    op, [&](unique_ptr<Expression> *child) { NormalizeShreddedCastsInExpression(context, *child); });
}

//===--------------------------------------------------------------------===//
// Set-operation extract pushdown
//
// A constant-path extract above a UNION ALL whose branches carry differently-typed jsono columns
// reads the reconciled supertype: every branch row is first re-laid into the merged shredded type
// (the lossless reconstruct+reshred of the cast normalization above), which costs a per-row copy
// of the whole value and hides the branches' base-table statistics from the shred totality fold.
// Pushing the extract into the branches turns it into per-branch homogeneous reads — the regular
// shredded rewrite and totality fold then apply per branch — and when no reference to the jsono
// column remains above the union, the built-in RemoveUnusedColumns pass drops the column and with
// it the reconciliation itself. Results are unchanged by construction: the branch cast is
// value-preserving, and an extract depends only on the value, not on its encoding.
//
// Guards (each fail-safe: on any mismatch the plan is left untouched): UNION ALL only (UNION
// DISTINCT dedups on the full value, EXCEPT/INTERSECT compare whole rows); at least one branch
// actually reconciles (a same-type union has no copy to remove); every branch column is a bare
// jsono-typed column, possibly under the reconciling cast; the path is a bind-time constant the
// jsono path dialect can serve.
//===--------------------------------------------------------------------===//

struct JsonoPushedSetOpRead {
	idx_t source_column;
	bool string_fn;
	LogicalType return_type;
	JsonoPathSpec path;
	idx_t output_column;
};

class JsonoSetOpExtractPushdown : public LogicalOperatorVisitor {
public:
	explicit JsonoSetOpExtractPushdown(OptimizerExtensionInput &input) : input(input) {
	}

	// One pass: collect the UNION ALL nodes, then rewrite every pushable extract above them. A
	// changed plan can expose new candidates (an extract pushed into a branch that is itself a
	// union reads that union's output), so the caller loops this to a fixpoint.
	bool Run(LogicalOperator &root) {
		unions.clear();
		projections.clear();
		pushed.clear();
		CollectOperators(root);
		if (unions.empty()) {
			return false;
		}
		changed = false;
		VisitOperator(root);
		return changed;
	}

protected:
	unique_ptr<Expression> VisitReplace(BoundFunctionExpression &expr, unique_ptr<Expression> *expr_ptr) override {
		(void)expr_ptr;
		return TryPushdown(expr);
	}

private:
	void CollectOperators(LogicalOperator &op) {
		for (auto &child : op.children) {
			CollectOperators(*child);
		}
		if (op.type == LogicalOperatorType::LOGICAL_UNION) {
			auto &setop = op.Cast<LogicalSetOperation>();
			if (setop.setop_all) {
				unions.emplace(setop.table_index.index, setop);
			}
			return;
		}
		if (op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
			auto &projection = op.Cast<LogicalProjection>();
			projections.emplace(projection.table_index.index, projection);
		}
	}

	// Resolve the union an extract's source column comes from, walking down the bare
	// column-reference forwards of interposed projections (e.g. the pass-through projection CTE
	// inlining leaves in place of the CTE_SCAN). Fills `chain` with the projections traversed
	// (outermost first) and returns the union column index through `column_index`. The plan is a
	// tree, so the walk terminates.
	optional_ptr<LogicalSetOperation>
	ResolveUnionSource(ColumnBinding binding, vector<reference<LogicalProjection>> &chain, idx_t &column_index) {
		while (true) {
			auto union_entry = unions.find(binding.table_index.index);
			if (union_entry != unions.end()) {
				column_index = binding.column_index;
				return &union_entry->second.get();
			}
			auto forward = projections.find(binding.table_index.index);
			if (forward == projections.end()) {
				return nullptr;
			}
			auto &projection = forward->second.get();
			if (binding.column_index >= projection.expressions.size()) {
				return nullptr;
			}
			auto &forwarded = *projection.expressions[binding.column_index];
			if (forwarded.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
				return nullptr;
			}
			chain.push_back(projection);
			binding = forwarded.Cast<BoundColumnRefExpression>().Binding();
		}
	}

	// Re-expose a union output column through an interposed projection: reuse an existing
	// pass-through reference or append one (appending never disturbs the projection's existing
	// bindings, and consumers of its other columns are unaffected).
	idx_t ForwardThroughProjection(LogicalProjection &projection, ColumnBinding binding, const LogicalType &type) {
		for (idx_t i = 0; i < projection.expressions.size(); i++) {
			auto &existing = *projection.expressions[i];
			if (existing.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
			    existing.Cast<BoundColumnRefExpression>().Binding() == binding) {
				return i;
			}
		}
		projection.expressions.push_back(make_uniq<BoundColumnRefExpression>(type, binding));
		return projection.expressions.size() - 1;
	}

	// The union output column an extract reads: a bare column reference, possibly under the
	// JSON / JSONO argument cast the extract's own bind inserted over the merged column.
	optional_ptr<BoundColumnRefExpression> ExtractSourceColumnRef(Expression &arg) {
		auto *inner = &arg;
		if (BoundCastExpression::IsCast(arg)) {
			auto &cast = arg.Cast<BoundFunctionExpression>();
			if (!IsJsonTextType(cast.GetReturnType()) && !IsJsonoType(cast.GetReturnType())) {
				return nullptr;
			}
			inner = BoundCastExpression::ChildMutable(cast).get();
		}
		if (inner->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
			return nullptr;
		}
		auto &colref = inner->Cast<BoundColumnRefExpression>();
		if (colref.Depth() != 0 ||
		    (!IsJsonoType(colref.GetReturnType()) && !IsShreddedJsonoType(colref.GetReturnType()))) {
			return nullptr;
		}
		return &colref;
	}

	// The branch-local jsono value feeding union column `column_index` of `child`, unwrapped from
	// the reconciling cast when present. Branch alignment is by expression position: appending one
	// read to every branch keeps the union positional, so the source count must equal the union's
	// column_count (operator `types` are not resolved yet this early in optimization).
	bool TryReadBranchSource(LogicalOperator &child, idx_t column_index, idx_t column_count,
	                         unique_ptr<Expression> &source, bool &reconciles) {
		if (child.type == LogicalOperatorType::LOGICAL_PROJECTION) {
			auto &expressions = child.Cast<LogicalProjection>().expressions;
			if (expressions.size() != column_count) {
				return false;
			}
			auto &branch_expr = *expressions[column_index];
			if (BoundCastExpression::IsCast(branch_expr)) {
				auto &cast = branch_expr.Cast<BoundFunctionExpression>();
				if (BoundCastExpression::Child(cast).GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
					return false;
				}
				source = BoundCastExpression::Child(cast).Copy();
				reconciles = true;
			} else if (branch_expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
				source = branch_expr.Copy();
			} else {
				return false;
			}
		} else {
			// No reconciling projection on this branch: its output already matches the merged type.
			child.ResolveOperatorTypes();
			if (child.types.size() != column_count) {
				return false;
			}
			source =
			    make_uniq<BoundColumnRefExpression>(child.types[column_index], child.GetColumnBindings()[column_index]);
		}
		return IsJsonoType(source->GetReturnType()) || IsShreddedJsonoType(source->GetReturnType());
	}

	idx_t FindPushedRead(idx_t table_index, idx_t source_column, bool string_fn, const LogicalType &return_type,
	                     const JsonoPathSpec &path) {
		auto entry = pushed.find(table_index);
		if (entry == pushed.end()) {
			return DConstants::INVALID_INDEX;
		}
		for (auto &read : entry->second) {
			if (read.source_column == source_column && read.string_fn == string_fn && read.return_type == return_type &&
			    JsonoPathSpecEqual(read.path, path)) {
				return read.output_column;
			}
		}
		return DConstants::INVALID_INDEX;
	}

	unique_ptr<Expression> TryPushdown(BoundFunctionExpression &expr) {
		if (expr.GetChildren().size() != 2 || !IsExtractFunction(expr.Function().GetName().GetIdentifierName())) {
			return nullptr;
		}
		auto colref = ExtractSourceColumnRef(*expr.GetChildren()[0]);
		if (!colref) {
			return nullptr;
		}
		vector<reference<LogicalProjection>> chain;
		idx_t column_index;
		auto setop_ptr = ResolveUnionSource(colref->Binding(), chain, column_index);
		if (!setop_ptr) {
			return nullptr;
		}
		auto &setop = *setop_ptr;
		if (column_index >= setop.column_count) {
			return nullptr;
		}
		JsonoPathSpec path;
		if (!TryReadExtractPath(input.context, expr, path)) {
			return nullptr;
		}
		auto string_fn = IsStringExtractFunction(expr.Function().GetName().GetIdentifierName());
		auto output_column =
		    FindPushedRead(setop.table_index.index, column_index, string_fn, expr.GetReturnType(), path);
		if (output_column == DConstants::INVALID_INDEX) {
			output_column = PushRead(setop, column_index, *expr.GetChildren()[1], string_fn, expr.GetReturnType());
			if (output_column == DConstants::INVALID_INDEX) {
				return nullptr;
			}
			pushed[setop.table_index.index].push_back(
			    JsonoPushedSetOpRead {column_index, string_fn, expr.GetReturnType(), std::move(path), output_column});
		}
		changed = true;
		// Carry the pushed union column back up the interposed projections (innermost first) so
		// the replacement reference is valid at the extract's level.
		auto result_binding = ColumnBinding(setop.table_index, ProjectionIndex(output_column));
		for (auto projection = chain.rbegin(); projection != chain.rend(); ++projection) {
			result_binding = ColumnBinding(
			    projection->get().table_index,
			    ProjectionIndex(ForwardThroughProjection(projection->get(), result_binding, expr.GetReturnType())));
		}
		if (!chain.empty()) {
			chain.front().get().ResolveOperatorTypes();
		}
		return make_uniq<BoundColumnRefExpression>(expr.GetAlias(), expr.GetReturnType(), result_binding);
	}

	// Append the per-branch extract to every branch and extend the union's column list; returns the
	// new union output column, or INVALID_INDEX when a branch has no pushable source (nothing is
	// mutated in that case — sources are validated for every branch before the first append).
	idx_t PushRead(LogicalSetOperation &setop, idx_t column_index, Expression &path, bool string_fn,
	               const LogicalType &return_type) {
		vector<unique_ptr<Expression>> sources(setop.children.size());
		auto reconciles = false;
		for (idx_t branch = 0; branch < setop.children.size(); branch++) {
			if (!TryReadBranchSource(*setop.children[branch], column_index, setop.column_count, sources[branch],
			                         reconciles)) {
				return DConstants::INVALID_INDEX;
			}
		}
		if (!reconciles) {
			// Same-type union: no reconciliation copy to remove; leave the plan untouched.
			return DConstants::INVALID_INDEX;
		}
		for (idx_t branch = 0; branch < setop.children.size(); branch++) {
			auto source = std::move(sources[branch]);
			if (IsShreddedJsonoType(source->GetReturnType())) {
				// The same reconstruct cast the jsono-named extracts' bind inserts; the shredded
				// rewrite below recognizes it and serves the path from the branch's lanes/residual.
				source = BoundCastExpression::AddCastToType(input.context, std::move(source), JsonoType());
			}
			auto extract = MakeNativeExtractOver(input.context, std::move(source), path.Copy(), return_type, string_fn,
			                                     Identifier());
			auto &child = setop.children[branch];
			if (child->type != LogicalOperatorType::LOGICAL_PROJECTION) {
				// Interpose a passthrough projection so the branch has a place to compute the read
				// (the union consumes its children positionally, so re-basing bindings is invisible).
				auto bindings = child->GetColumnBindings();
				vector<unique_ptr<Expression>> expressions;
				expressions.reserve(bindings.size() + 1);
				for (idx_t i = 0; i < bindings.size(); i++) {
					expressions.push_back(make_uniq<BoundColumnRefExpression>(child->types[i], bindings[i]));
				}
				auto projection =
				    make_uniq<LogicalProjection>(input.optimizer.binder.GenerateTableIndex(), std::move(expressions));
				if (child->has_estimated_cardinality) {
					projection->SetEstimatedCardinality(child->estimated_cardinality);
				}
				projection->children.push_back(std::move(child));
				child = std::move(projection);
			}
			child->Cast<LogicalProjection>().expressions.push_back(std::move(extract));
		}
		auto output_column = setop.column_count;
		setop.column_count++;
		setop.ResolveOperatorTypes();
		return output_column;
	}

	OptimizerExtensionInput &input;
	unordered_map<idx_t, reference<LogicalSetOperation>> unions;
	unordered_map<idx_t, reference<LogicalProjection>> projections;
	unordered_map<idx_t, vector<JsonoPushedSetOpRead>> pushed;
	bool changed = false;
};

void PushdownSetOpExtracts(OptimizerExtensionInput &input, LogicalOperator &plan) {
	JsonoSetOpExtractPushdown pushdown(input);
	while (pushdown.Run(plan)) {
	}
}

void RewriteShreddedJsono(ClientContext &context, unique_ptr<LogicalOperator> &plan, const ShredTotalityMap &totality) {
	if (!plan) {
		return;
	}
	JsonoShreddedRewriter rewriter(context, totality);
	rewriter.VisitOperator(*plan);
}

void RewritePlan(OptimizerExtensionInput &input, unique_ptr<LogicalOperator> &plan) {
	if (!plan) {
		return;
	}
	for (auto &child : plan->children) {
		RewritePlan(input, child);
	}
	if (plan->type == LogicalOperatorType::LOGICAL_FILTER) {
		RewriteFilter(input.context, plan->Cast<LogicalFilter>());
		return;
	}
	if (plan->type == LogicalOperatorType::LOGICAL_PROJECTION) {
		RewriteProjectionProjector(input, plan->Cast<LogicalProjection>());
		return;
	}
	if (plan->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
		auto &aggregate = plan->Cast<LogicalAggregate>();
		RewriteExtractExtremaAggregates(input.context, aggregate);
		RewriteAggregateProjector(input, aggregate);
		return;
	}
	if (plan->type == LogicalOperatorType::LOGICAL_WINDOW) {
		for (auto &expr : plan->Cast<LogicalWindow>().expressions) {
			if (expr->GetExpressionClass() == ExpressionClass::BOUND_WINDOW) {
				JsonoUseKeyedRunningWindow(input.context, expr->Cast<BoundWindowExpression>());
			}
		}
	}
}

// Name the operation that is about to consume a value, for the refusal message.
string ForeignConsumerContext(const Expression &consumer) {
	if (BoundCastExpression::IsCast(consumer)) {
		return "cast to " + consumer.GetReturnType().ToString();
	}
	switch (consumer.GetExpressionClass()) {
	case ExpressionClass::BOUND_FUNCTION:
		return consumer.Cast<BoundFunctionExpression>().Function().GetName().GetIdentifierName();
	case ExpressionClass::BOUND_AGGREGATE:
		return consumer.Cast<BoundAggregateExpression>().Function().GetName().GetIdentifierName();
	default:
		return ExpressionTypeToString(consumer.GetExpressionType());
	}
}

// Refuse a foreign-layout value the moment an expression CONSUMES it. Our own binders already
// refuse it (JsonoResolveJsonoArgument), but `->>`, `to_json`, `::JSON` and friends belong to core
// json: they bind against any struct and would silently serialize the raw blob layout or return
// NULL. This walk is the only place that sees them.
//
// It classifies the CHILD's type rather than the consuming node's, because a consumer's own type is
// never foreign (`to_json` returns JSON, `->>` VARCHAR) — the child is the only place the situation
// is visible. A root expression is therefore not classified at all, which is what leaves a bare
// column reference alone, so the value can still be MOVED — `SELECT *`, `INSERT … SELECT`, `COPY …
// TO` Parquet — while every expression that consumes it fails. (The same rule is why an equality
// JOIN condition over the raw value stays legal: the planner hands each side to this walk as a root
// of its own. Comparing the bytes is not reading the document.) Rendering as text is not transport:
// that goes through the VARCHAR cast, which refuses in its own bind (see JsonoStructToVarcharCastBind),
// which is what stops `COPY … TO … (FORMAT CSV)` from writing an unrecoverable dump.
//
// Two known limits. The walk inspects a child's own type, not types nested inside it, so a foreign
// value sitting in a field of another struct is not caught — tightening that would refuse reads of
// its SIBLING fields, which are not interpretations of the JSONO value. And under
// `disabled_optimizers=extension` this hook does not run at all and the core-json paths go quiet
// again, the same trade JsonoRequireExtensionOptimizerForShredded already takes.
void RejectForeignLayoutsInExpression(Expression &expr) {
	// The one consumer that must survive a foreign child: it answers what the value IS, reading no
	// byte of it, so refusing it would silence the only tool a user has for diagnosing the very value
	// being refused. jsono_layout_lanes is NOT exempt — it claims to enumerate lanes, which this build
	// cannot do for a foreign naming, so it refuses in its own bind and never reaches this walk.
	if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
	    expr.Cast<BoundFunctionExpression>().Function().GetName() == "jsono_layout_diagnose") {
		return;
	}
	ExpressionIterator::EnumerateChildren(expr, [&](Expression &child) {
		// Classify first, name the consumer only on the refusal: this runs on every child of every
		// expression of every plan, and naming a BOUND_CAST consumer renders its whole return type
		// (kilobytes for a wide shredded value).
		JsonoLayoutType layout;
		if (MatchJsonoLayoutType(child.GetReturnType(), layout) == JsonoLayoutMatch::Foreign) {
			JsonoRejectForeignLayout(child.GetReturnType(), ForeignConsumerContext(expr));
		}
		RejectForeignLayoutsInExpression(child);
	});
}

void RejectForeignLayouts(LogicalOperator &op) {
	LogicalOperatorVisitor::EnumerateExpressions(
	    op, [](unique_ptr<Expression> *child) { RejectForeignLayoutsInExpression(**child); });
	for (auto &child : op.children) {
		RejectForeignLayouts(*child);
	}
}

// DuckDB derives a cast's error mode from the field types alone, unaware that the extension's cast out
// of a JSONO value rejects a corrupt row, and an execution error from a function marked infallible is an
// internal error, which invalidates the database. A container cast runs our cast on its elements. Runs
// after binding, where no setting turns it off, and after the rewrites for the casts they add.
void MarkJsonoCastsFallibleInExpression(ClientContext &context, Expression &expr) {
	EnumerateChildrenAndLambdaBody(
	    context, expr, [&](unique_ptr<Expression> &child) { MarkJsonoCastsFallibleInExpression(context, *child); });
	if (!BoundCastExpression::IsCast(expr)) {
		return;
	}
	auto &cast = expr.Cast<BoundFunctionExpression>();
	if (HoldsJsono(BoundCastExpression::Child(cast).GetReturnType())) {
		cast.FunctionMutable().SetErrorMode(FunctionErrors::CAN_THROW_RUNTIME_ERROR);
	}
}

void MarkJsonoCastsFallible(ClientContext &context, LogicalOperator &op) {
	LogicalOperatorVisitor::EnumerateExpressions(
	    op, [&](unique_ptr<Expression> *child) { MarkJsonoCastsFallibleInExpression(context, **child); });
	for (auto &child : op.children) {
		MarkJsonoCastsFallible(context, *child);
	}
}

void JsonoPostBind(PlannerExtensionInput &input, BoundStatement &statement) {
	MarkJsonoCastsFallible(input.context, *statement.plan);
}

void JsonoOptimizerPreOptimize(OptimizerExtensionInput &input, unique_ptr<LogicalOperator> &plan) {
	// Before any rewrite: a value of a foreign layout revision must never reach a reader, ours or
	// core json's.
	if (plan) {
		RejectForeignLayouts(*plan);
	}
	// Run the built-in CTE inliner first: CTEs are planned materialized and the pipeline's own
	// CTE_INLINING pass only runs after this hook, so without it every rewrite below sees CTE_SCAN
	// boundaries instead of the real plan shapes (set-op branches, scans). Its decision inputs
	// (ref counts, materialize flags, definition volatility/aggregates, consumer LIMIT) are
	// untouched between here and the built-in run, so this only re-orders the same inlining ahead
	// of our rewrites; the built-in runs remain as backstop for anything declined here.
	if (plan && !Optimizer::OptimizerDisabled(input.context, OptimizerType::CTE_INLINING)) {
		CTEInlining cte_inlining(input.optimizer);
		plan = cte_inlining.Optimize(std::move(plan));
	}
	// Push extracts through UNION ALL branches before anything else, so a read over a reconciled
	// set-op column becomes per-branch homogeneous reads the passes below serve natively (and cast
	// normalization still sees the raw reconciling casts on the branches).
	if (plan) {
		PushdownSetOpExtracts(input, *plan);
	}
	// Collect per-shred totality from base-table statistics first, while column bindings still match
	// the LogicalGet leaves (our own rewrites below interpose projections that would obscure them).
	ShredTotalityMap totality;
	if (plan) {
		CollectShredTotality(input.context, *plan, totality);
	}
	// Replace lossy by-name shredded casts (INSERT into a differently-shredded column,
	// set-operation branch widening, CASE/COALESCE arms) with lossless reconstruct+reshred first,
	// so the shredded rewrites below see canonical shredded values. The same pass pins a
	// shredded -> plain cast under a comparison as a reconstruct call, out of reach of the built-in
	// rewriter that would move it onto a constant.
	if (plan) {
		NormalizeShreddedCasts(input.context, *plan);
	}
	// Normalize shredded JSONO ops before the built-in pipeline so the shred
	// struct_extract is visible to projection and row-group pruning.
	RewriteShreddedJsono(input.context, plan, totality);
	RewritePlan(input, plan);
	if (plan) {
		MarkJsonoCastsFallible(input.context, *plan);
	}
}

void JsonoOptimizerOptimize(OptimizerExtensionInput &input, unique_ptr<LogicalOperator> &plan) {
	RewritePlan(input, plan);
}

} // namespace

unique_ptr<Expression> MakeJsonoReconstructExpression(unique_ptr<Expression> shredded_arg) {
	D_ASSERT(IsShreddedJsonoType(shredded_arg->GetReturnType()));
	auto input_type = shredded_arg->GetReturnType();
	vector<unique_ptr<Expression>> children;
	children.push_back(std::move(shredded_arg));
	BoundScalarFunction bound_function(MakeJsonoReconstructFunction(input_type));
	bound_function.SetReturnType(JsonoType());
	return make_uniq<BoundFunctionExpression>(std::move(bound_function), std::move(children), nullptr);
}

void RegisterJsonoOptimizer(ExtensionLoader &loader) {
	OptimizerExtension extension;
	extension.pre_optimize_function = JsonoOptimizerPreOptimize;
	extension.optimize_function = JsonoOptimizerOptimize;
	OptimizerExtension::Register(loader.GetDatabaseInstance().config, std::move(extension));
	PlannerExtension planner_extension;
	planner_extension.post_bind_function = JsonoPostBind;
	PlannerExtension::Register(loader.GetDatabaseInstance().config, std::move(planner_extension));
}

} // namespace duckdb
