#include "jsono_extract.hpp"
#include "jsono.hpp"
#include "jsono_copy.hpp"
#include "jsono_extension.hpp"
#include "jsono_locate.hpp"
#include "jsono_number.hpp"
#include "jsono_path.hpp"
#include "jsono_path_function.hpp"
#include "jsono_reader.hpp"
#include "jsono_render.hpp"
#include "jsono_row_read.hpp"
#include "jsono_scalar_write.hpp"
#include "jsono_writer.hpp"
#include "jsono_yyjson_memory.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/string_vector.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/function.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include "string_view.hpp"

#include <string>
#include <vector>

namespace duckdb {
namespace {

using namespace jsono;

struct ExtractLocalState : public JsonoSinglePathLocalState {
	explicit ExtractLocalState(Allocator &allocator) : holder(allocator) {
	}

	JsonoBuilder builder;
	// Prints a double's `->>` text, as DuckDB's variant_extract_string does.
	ConvertedJSONHolder holder;

	static unique_ptr<FunctionLocalState> Init(ExpressionState &state, const BoundFunctionExpression &expr,
	                                           FunctionData *bind_data) {
		(void)expr;
		(void)bind_data;
		return make_uniq<ExtractLocalState>(JsonoYyjsonAllocator(state));
	}
};

unique_ptr<FunctionData> JsonoExtractBind(BindScalarFunctionInput &input) {
	auto &context = input.GetClientContext();
	auto &bound_function = input.GetBoundFunction();
	auto &arguments = input.GetArguments();
	return BindJsonoSinglePath(context, *arguments[1], bound_function.GetName().c_str(), JsonoPathDialect::Extract);
}

// Copy the container subtree at `start` into `builder` as a standalone value. The subtree
// is one contiguous range of every stream (slots, string_heap, lengths, nums), so the
// streams are bulk-copied; slots are rewritten only where they reference row-global state:
// KEY heap offsets are rebased (contiguous source key-byte runs are copied once, not per
// key) and container ids are renumbered to start at 0. The writer's counter assigns ids in
// walk order, so the subtree's containers occupy the contiguous id range
// [root_id, root_id + container_count) — its sparse span index, checkpoint index and
// checkpoint records are contiguous record runs in `skips`, copied with the same id/offset
// rebase (span contents and checkpoint deltas are subtree-local already). The result is
// byte-identical to a per-value re-emit of the same subtree.
void BulkEmitSubtree(const JsonoView &view, const JsonoCursor &start, JsonoBuilder &builder) {
	auto root_slot = view.SlotAt(start.pos);
	auto root_tag = SlotTag(root_slot);
	uint64_t root_id = ContainerId(SlotPayload(root_slot));
	ContainerSpan root_span;
	bool root_has_span = view.TryContainerSpan(root_id, root_span);
	size_t slot_span;
	size_t string_bytes;
	size_t length_count;
	size_t num_count;
	if (root_has_span) {
		if (root_span.slot_span < 2 || size_t(root_span.slot_span) > view.Slots() - start.pos) {
			throw InvalidInputException("malformed JSONO: container slot span out of bounds");
		}
		auto end_tag = SlotTag(view.SlotAt(start.pos + root_span.slot_span - 1));
		if (end_tag != (root_tag == tag::OBJ_START ? tag::OBJ_END : tag::ARR_END)) {
			throw InvalidInputException("malformed JSONO: container span end tag mismatch");
		}
		slot_span = root_span.slot_span;
		string_bytes = root_span.string_byte_span;
		length_count = root_span.length_count;
		num_count = root_span.num_count;
	} else {
		// Spanless root: a small object or an empty array (a non-empty array always stores a
		// span). One iterative pass below discovers its end and stream spans.
		if (root_tag != tag::OBJ_START &&
		    (start.pos + 1 >= view.Slots() || SlotTag(view.SlotAt(start.pos + 1)) != tag::ARR_END)) {
			throw InvalidInputException("malformed JSONO: container span missing");
		}
		slot_span = 0;
		string_bytes = 0;
		length_count = 0;
		num_count = 0;
	}

	if (root_has_span) {
		builder.slots.reserve(slot_span);
	}
	uint64_t container_count = 0;
	// Pending run of contiguous source key bytes; every key belongs to exactly one run and
	// the flush bounds-checks the union of its keys' ranges before any bytes are copied.
	uint64_t run_src_start = 0;
	uint64_t run_src_len = 0;
	size_t run_dest_base = 0;
	// With a root span the slot range and stream spans are known up front, so the pass only
	// copies and rewrites slots. Without one it also walks the stream cursors (LengthAt per
	// string value) and stops when the container depth returns to zero.
	size_t pos = start.pos;
	size_t depth = 0;
	auto length_cursor = start.length_cursor;
	do {
		auto slot = view.SlotAt(pos);
		auto slot_tag = SlotTag(slot);
		switch (slot_tag) {
		case tag::KEY: {
			auto payload = SlotPayload(slot);
			auto offset = KeyOffset(payload);
			auto len = KeyLen(payload);
			if (run_src_len > 0 && offset != run_src_start + run_src_len) {
				auto run = view.KeyHeapSlice(run_src_start, run_src_len);
				builder.key_heap.insert(builder.key_heap.end(), run.begin(), run.end());
				run_src_len = 0;
			}
			if (run_src_len == 0) {
				run_src_start = offset;
				run_dest_base = builder.key_heap.size();
			}
			builder.PushKeySlot(run_dest_base + run_src_len, len);
			run_src_len += len;
			break;
		}
		case tag::OBJ_START:
		case tag::ARR_START: {
			auto payload = SlotPayload(slot);
			if (container_count > 0 && ContainerId(payload) != root_id + container_count) {
				throw InvalidInputException("malformed JSONO: container ids are not sequential in walk order");
			}
			builder.slots.push_back(
			    MakeSlot(slot_tag, MakeContainerPayload(container_count, ContainerChildCount(payload))));
			container_count++;
			depth++;
			break;
		}
		case tag::OBJ_END:
		case tag::ARR_END:
			builder.slots.push_back(slot);
			depth--;
			break;
		default:
			if (!root_has_span) {
				switch (slot_tag) {
				case tag::VAL_STR_HEAP:
					string_bytes += view.LengthAt(length_cursor + length_count);
					length_count++;
					break;
				case tag::VAL_INT60:
				case tag::VAL_DEC60:
					num_count++;
					break;
				case tag::VAL_EXT: {
					auto subtype = ExtSubtype(slot);
					if (subtype == ext_subtype::NUMBER) {
						string_bytes += view.LengthAt(length_cursor + length_count);
						length_count++;
					} else if (subtype < ext_subtype::COUNT) {
						num_count++;
					} else {
						throw InvalidInputException("malformed JSONO: unknown VAL_EXT subtype");
					}
					break;
				}
				case tag::VAL_NULL:
				case tag::VAL_TRUE:
				case tag::VAL_FALSE:
					break;
				default:
					throw InvalidInputException("malformed JSONO: unknown slot tag");
				}
			}
			builder.slots.push_back(slot);
			break;
		}
		pos++;
	} while (root_has_span ? pos < start.pos + slot_span : depth > 0);
	if (run_src_len > 0) {
		auto run = view.KeyHeapSlice(run_src_start, run_src_len);
		builder.key_heap.insert(builder.key_heap.end(), run.begin(), run.end());
	}
	builder.container_count = container_count;

	auto strings = view.StringAt(start.string_cursor, string_bytes);
	builder.string_heap.insert(builder.string_heap.end(), strings.begin(), strings.end());
	if (length_count > 0) {
		auto bytes = view.LengthsBytes(start.length_cursor, length_count);
		builder.lengths.resize(length_count);
		std::memcpy(builder.lengths.data(), bytes, length_count * sizeof(uint32_t));
	}
	if (num_count > 0) {
		auto bytes = view.NumsBytes(start.num_cursor, num_count);
		builder.nums.resize(num_count);
		std::memcpy(builder.nums.data(), bytes, num_count * sizeof(uint64_t));
	}

	// A spanless root cannot have spanned descendants or checkpoints (it is a flat object),
	// so its metadata sections are empty and the searches below are skipped entirely.
	if (!root_has_span && container_count == 1) {
		return;
	}

	auto &metadata = view.MetadataHeader();
	size_t span_lo = 0;
	{
		size_t lo = 0;
		size_t hi = metadata.span_count;
		while (lo < hi) {
			auto mid = lo + (hi - lo) / 2;
			if (view.SpanIdAt(mid) < root_id) {
				lo = mid + 1;
			} else {
				hi = mid;
			}
		}
		span_lo = lo;
	}
	size_t span_hi = span_lo;
	while (span_hi < metadata.span_count) {
		auto span_id = view.SpanIdAt(span_hi);
		if (span_id >= root_id + container_count) {
			break;
		}
		builder.span_ids.push_back(uint32_t(span_id - root_id));
		span_hi++;
	}
	if (span_hi > span_lo) {
		auto count = span_hi - span_lo;
		builder.skips.resize(count);
		std::memcpy(builder.skips.data(), view.SpanRecordsBytes(span_lo, count), count * sizeof(ContainerSpan));
	}

	size_t index_lo = 0;
	{
		size_t lo = 0;
		size_t hi = metadata.checkpoint_index_count;
		while (lo < hi) {
			auto mid = lo + (hi - lo) / 2;
			if (view.ObjectCheckpointIndexAt(uint32_t(mid)).container_id < root_id) {
				lo = mid + 1;
			} else {
				hi = mid;
			}
		}
		index_lo = lo;
	}
	size_t index_hi = index_lo;
	uint32_t checkpoint_base = 0;
	while (index_hi < metadata.checkpoint_index_count) {
		auto entry = view.ObjectCheckpointIndexAt(uint32_t(index_hi));
		if (entry.container_id >= root_id + container_count) {
			break;
		}
		if (index_hi == index_lo) {
			checkpoint_base = entry.checkpoint_offset;
		} else if (entry.checkpoint_offset < checkpoint_base) {
			throw InvalidInputException("malformed JSONO: object checkpoint offsets are not ascending");
		}
		builder.object_checkpoint_index.push_back(ObjectCheckpointIndex {uint32_t(entry.container_id - root_id),
		                                                                 entry.checkpoint_offset - checkpoint_base,
		                                                                 entry.checkpoint_stride, 0});
		index_hi++;
	}
	if (index_hi > index_lo) {
		auto checkpoint_end = index_hi < metadata.checkpoint_index_count
		                          ? view.ObjectCheckpointIndexAt(uint32_t(index_hi)).checkpoint_offset
		                          : metadata.checkpoint_count;
		if (checkpoint_end < checkpoint_base) {
			throw InvalidInputException("malformed JSONO: object checkpoint offsets are not ascending");
		}
		auto count = size_t(checkpoint_end - checkpoint_base);
		builder.object_checkpoints.resize(count);
		std::memcpy(builder.object_checkpoints.data(), view.CheckpointRecordsBytes(checkpoint_base, count),
		            count * sizeof(ObjectCursorCheckpoint));
	}
}

// Write a scalar extract result directly into the row's six body blobs, skipping the
// JsonoBuilder: slots are the header plus the source tag word copied verbatim, skips is the
// constant empty metadata header, and the value's single stream entry comes straight from the
// source view. The source slot already carries the correct tag, so copying it (rather than
// re-deriving via JsonoBuilder::Emit*) yields the same bytes with none of the decode work.
void WriteScalarExtractRow(JsonoBodyWriter &writer, idx_t row, const JsonoView &view, JsonoCursor cursor) {
	auto slot = view.SlotAt(cursor.pos);
	uint64_t num_word = 0;
	bool has_num = false;
	nonstd::string_view text;
	bool has_text = false;
	switch (ClassifyRawScalarSlot(slot)) {
	case RawScalarValueKind::LengthHeap:
		text = view.StringAt(cursor.string_cursor, view.LengthAt(cursor.length_cursor));
		has_text = true;
		break;
	case RawScalarValueKind::Number:
		num_word = view.NumAt(cursor.num_cursor);
		has_num = true;
		break;
	case RawScalarValueKind::Literal:
		break;
	}
	char slots_buf[JSONO_HEADER_SIZE + sizeof(uint64_t)];
	WriteJsonoHeaderInto(reinterpret_cast<uint8_t *>(slots_buf), flags::SORTED_KEYS);
	std::memcpy(slots_buf + JSONO_HEADER_SIZE, &slot, sizeof(slot));
	char skips_buf[sizeof(ContainerMetadataHeader)];
	WriteEmptyMetadataInto(reinterpret_cast<uint8_t *>(skips_buf));
	writer.data[BODY_SLOTS][row] = WriteBlobInto(writer.Slots(), slots_buf, sizeof(slots_buf));
	writer.data[BODY_KEY_HEAP][row] = WriteBlobInto(writer.KeyHeap(), nullptr, 0);
	writer.data[BODY_STRING_HEAP][row] = WriteBlobInto(writer.StringHeap(), text.data(), text.size());
	writer.data[BODY_SKIPS][row] = WriteBlobInto(writer.Skips(), skips_buf, sizeof(skips_buf));
	if (has_text) {
		auto len = uint32_t(text.size());
		writer.data[BODY_LENGTHS][row] =
		    WriteBlobInto(writer.Lengths(), reinterpret_cast<const char *>(&len), sizeof(len));
	} else {
		writer.data[BODY_LENGTHS][row] = WriteBlobInto(writer.Lengths(), nullptr, 0);
	}
	if (has_num) {
		writer.data[BODY_NUMS][row] =
		    WriteBlobInto(writer.Nums(), reinterpret_cast<const char *>(&num_word), sizeof(num_word));
	} else {
		writer.data[BODY_NUMS][row] = WriteBlobInto(writer.Nums(), nullptr, 0);
	}
}

struct JsonoExtractPolicy {
	JsonoBodyWriter &writer;
	JsonoBuilder &builder;

	void Null(idx_t row) {
		writer.SetRowNull(row);
	}

	void Found(JsonoRowReader &reader, const JsonoView &view, const vector<PathStep> *steps, const JsonoCursor &cursor,
	           idx_t row) {
		auto found_tag = SlotTag(view.SlotAt(cursor.pos));
		if (found_tag == tag::OBJ_START || found_tag == tag::ARR_START) {
			reader.CheckContainerRead(view, *steps);
			builder.Reset();
			BulkEmitSubtree(view, cursor, builder);
			writer.WriteRow(row, builder);
		} else {
			WriteScalarExtractRow(writer, row, view, cursor);
		}
	}
};

struct JsonoLaneExtractPolicy : JsonoExtractPolicy {
	JsonoScalarPrimitive primitive;

	JsonoLaneExtractPolicy(JsonoBodyWriter &writer, JsonoBuilder &builder, JsonoScalarPrimitive primitive)
	    : JsonoExtractPolicy {writer, builder}, primitive(primitive) {
	}

	void Lane(const UnifiedVectorFormat &lane_values, idx_t idx, idx_t row, JsonoScalarPrimitive written,
	          const JsonoLaneValuePlace &place) {
		builder.Reset();
		EmitWrittenLaneValue(builder, written, primitive, lane_values, idx, place);
		writer.WriteRow(row, builder);
	}
};

struct JsonoExtractStringPolicy {
	Vector &result;
	string_t *result_data;
	ConvertedJSONHolder &holder;
	std::string &scratch;

	void Null(idx_t row) {
		FlatVector::SetNull(result, row, true);
	}

	void Found(JsonoRowReader &reader, const JsonoView &view, const vector<PathStep> *steps, const JsonoCursor &cursor,
	           idx_t row) {
		JsonoExtractStringSink sink {result, result_data, row};
		EmitLocatedText(reader, view, *steps, cursor, holder, scratch, sink);
	}

	// The `->>` text of a lane value restored to the scalar the row wrote.
	void RecoveredLaneText(const JsonoScalar &scalar, idx_t row) {
		scratch.clear();
		RenderExtractText(scalar, holder, scratch);
		JsonoExtractStringSink {result, result_data, row}.OnRenderedText(
		    nonstd::string_view(scratch.data(), scratch.size()));
	}
};

// The `->>` text of an exact scalar lane read: the text of the value the row wrote. A VARCHAR the row wrote as VARCHAR
// is referenced straight out of the lane, whose heap the caller keeps alive in the result.
struct JsonoLaneExtractStringPolicy : JsonoExtractStringPolicy {
	JsonoScalarPrimitive primitive;

	void Lane(const UnifiedVectorFormat &lane_values, idx_t idx, idx_t row, JsonoScalarPrimitive written,
	          const JsonoLaneValuePlace &place) {
		FlatVector::ValidityMutable(result).SetValid(row);
		if (written == primitive && primitive == JsonoScalarPrimitive::Varchar) {
			result_data[row] = UnifiedVectorFormat::GetData<string_t>(lane_values)[idx];
			return;
		}
		RecoveredLaneText(RecoverLaneScalar(written, primitive, lane_values, idx, place), row);
	}
};

// CAST(<`->>` text> AS <lane type>) of an exact scalar lane read. A row whose lane holds the cast's answer — the lane's
// own type, or a conversion that keeps the cast (RetypeKeepsTypedCast) — takes the lane value; every other row gets its
// text here, and the executor casts the texts in one pass.
struct JsonoLaneCastPolicy : JsonoExtractStringPolicy {
	JsonoScalarPrimitive primitive;
	vector<idx_t> &lane_rows;
	vector<idx_t> &lane_indexes;

	void Lane(const UnifiedVectorFormat &lane_values, idx_t idx, idx_t row, JsonoScalarPrimitive written,
	          const JsonoLaneValuePlace &place) {
		if (RetypeKeepsTypedCast(written, primitive)) {
			lane_rows.push_back(row);
			lane_indexes.push_back(idx);
			return;
		}
		RecoveredLaneText(RecoverLaneScalar(written, primitive, lane_values, idx, place), row);
	}
};

template <class T>
void CopyLaneRows(const UnifiedVectorFormat &lane_values, const vector<idx_t> &rows, const vector<idx_t> &indexes,
                  Vector &result) {
	auto lane_data = UnifiedVectorFormat::GetData<T>(lane_values);
	auto result_data = FlatVector::GetDataMutable<T>(result);
	auto &validity = FlatVector::ValidityMutable(result);
	for (idx_t i = 0; i < rows.size(); i++) {
		validity.SetValid(rows[i]);
		result_data[rows[i]] = lane_data[indexes[i]];
	}
}

void JsonoExtractExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &expr = state.expr.Cast<BoundFunctionExpression>();
	auto &bind_data = expr.BindInfo()->Cast<JsonoSinglePathBindData>();
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<ExtractLocalState>();
	auto count = args.size();

	JsonoRowReader reader;
	reader.InitPointRead(args.data[0]);

	JsonoBodyWriter writer;
	writer.Init(result);

	JsonoExtractPolicy policy {writer, lstate.builder};
	JsonoPointReadRows(reader, count, &bind_data.path.steps, lstate.locate_state, policy);
}

void JsonoInternalLaneExtractExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &expr = state.expr.Cast<BoundFunctionExpression>();
	auto &bind_data = expr.BindInfo()->Cast<JsonoLaneReadBindData>();
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<ExtractLocalState>();
	auto count = args.size();

	JsonoRowReader reader;
	reader.InitPointRead(args.data[0]);
	UnifiedVectorFormat lane_values;
	args.data[1].ToUnifiedFormat(lane_values);
	UnifiedVectorFormat markers;
	args.data[2].ToUnifiedFormat(markers);

	JsonoBodyWriter writer;
	writer.Init(result);

	JsonoLaneExtractPolicy policy(writer, lstate.builder,
	                              JsonoScalarPrimitiveFromType(args.data[1].GetType(), "jsono lane extract"));
	JsonoLanePointReadRows(reader, count, bind_data.path.steps, bind_data.lane, bind_data.layout_hash, lane_values,
	                       markers, lstate.locate_state, policy);
}

void JsonoInternalLaneExtractStringExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &expr = state.expr.Cast<BoundFunctionExpression>();
	auto &bind_data = expr.BindInfo()->Cast<JsonoLaneReadBindData>();
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<ExtractLocalState>();
	auto count = args.size();

	JsonoRowReader reader;
	reader.InitPointRead(args.data[0]);
	UnifiedVectorFormat lane_values;
	args.data[1].ToUnifiedFormat(lane_values);
	UnifiedVectorFormat markers;
	args.data[2].ToUnifiedFormat(markers);

	result.SetVectorType(VectorType::FLAT_VECTOR);
	auto result_data = FlatVector::GetDataMutable<string_t>(result);
	// Zero-copy text points into the residual's string heap or the VARCHAR lane; keep both alive.
	StringVector::AddHeapReference(result, reader.StringHeapVector());
	auto primitive = JsonoScalarPrimitiveFromType(args.data[1].GetType(), "jsono lane extract string");
	if (primitive == JsonoScalarPrimitive::Varchar) {
		StringVector::AddHeapReference(result, args.data[1]);
	}
	std::string scratch;
	JsonoLaneExtractStringPolicy policy {{result, result_data, lstate.holder, scratch}, primitive};
	JsonoLanePointReadRows(reader, count, bind_data.path.steps, bind_data.lane, bind_data.layout_hash, lane_values,
	                       markers, lstate.locate_state, policy);
}

void JsonoInternalLaneCastExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &expr = state.expr.Cast<BoundFunctionExpression>();
	auto &bind_data = expr.BindInfo()->Cast<JsonoLaneReadBindData>();
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<ExtractLocalState>();
	auto count = args.size();

	JsonoRowReader reader;
	reader.InitPointRead(args.data[0]);
	UnifiedVectorFormat lane_values;
	args.data[1].ToUnifiedFormat(lane_values);
	UnifiedVectorFormat markers;
	args.data[2].ToUnifiedFormat(markers);

	Vector texts(LogicalType::VARCHAR, count);
	FlatVector::SetSize(texts, count);
	texts.SetVectorType(VectorType::FLAT_VECTOR);
	FlatVector::ValidityMutable(texts).SetAllInvalid(count);
	StringVector::AddHeapReference(texts, reader.StringHeapVector());
	auto primitive = JsonoScalarPrimitiveFromType(args.data[1].GetType(), "jsono lane cast");
	std::string scratch;
	vector<idx_t> lane_rows;
	vector<idx_t> lane_indexes;
	JsonoLaneCastPolicy policy {{texts, FlatVector::GetDataMutable<string_t>(texts), lstate.holder, scratch},
	                            primitive,
	                            lane_rows,
	                            lane_indexes};
	JsonoLanePointReadRows(reader, count, bind_data.path.steps, bind_data.lane, bind_data.layout_hash, lane_values,
	                       markers, lstate.locate_state, policy);

	// The CAST of the residual and the restored texts, in the mode of the CAST the read replaces: a failing text
	// raises the cast's error, or under TRY_CAST answers NULL.
	string cast_error;
	VectorOperations::TryCast(state.GetContext(), texts, result, count, bind_data.try_cast ? &cast_error : nullptr);
	result.Flatten();
	switch (primitive) {
	case JsonoScalarPrimitive::Bigint:
		CopyLaneRows<int64_t>(lane_values, lane_rows, lane_indexes, result);
		return;
	case JsonoScalarPrimitive::Ubigint:
		CopyLaneRows<uint64_t>(lane_values, lane_rows, lane_indexes, result);
		return;
	case JsonoScalarPrimitive::Double:
		CopyLaneRows<double>(lane_values, lane_rows, lane_indexes, result);
		return;
	case JsonoScalarPrimitive::Boolean:
		CopyLaneRows<bool>(lane_values, lane_rows, lane_indexes, result);
		return;
	case JsonoScalarPrimitive::Varchar:
		break;
	}
	throw InternalException("jsono lane cast: a VARCHAR lane is never folded into a cast");
}

void JsonoExtractStringExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &expr = state.expr.Cast<BoundFunctionExpression>();
	auto &bind_data = expr.BindInfo()->Cast<JsonoSinglePathBindData>();
	auto &lstate = ExecuteFunctionState::GetFunctionState(state)->Cast<ExtractLocalState>();
	auto count = args.size();

	JsonoRowReader reader;
	reader.InitPointRead(args.data[0]);

	result.SetVectorType(VectorType::FLAT_VECTOR);
	auto result_data = FlatVector::GetDataMutable<string_t>(result);
	// Zero-copy text values point into the input string_heap; keep its buffer alive for them.
	StringVector::AddHeapReference(result, reader.StringHeapVector());
	std::string scratch;
	JsonoExtractStringPolicy policy {result, result_data, lstate.holder, scratch};
	JsonoPointReadRows(reader, count, &bind_data.path.steps, lstate.locate_state, policy);
}

// The public jsono_extract/jsono_extract_string sets accept ANY so a shredded value reaches binding:
// arg0 resolves to plain JSONO (the binder inserts the lossless reconstruct cast) and a non-JSONO
// argument is rejected loudly. The core-named "json_extract" and "->>" sets stay hard-typed on plain
// JSONO.
void ResolveAnyArg0(ScalarFunction &fun, const LogicalType &arg0_type) {
	if (arg0_type.id() == LogicalTypeId::ANY) {
		fun.SetResolveTypesCallback(JsonoResolveJsonoArg0Types<true>);
	}
}

ScalarFunction MakeExtractFunction(string name, LogicalType path_type, LogicalType arg0_type = JsonoType()) {
	ScalarFunction fun(Identifier(std::move(name)), {arg0_type, std::move(path_type)}, JsonoType(), JsonoExtractExecute,
	                   JsonoExtractBind, nullptr, ExtractLocalState::Init);
	ResolveAnyArg0(fun, arg0_type);
	fun.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	fun.SetFallible();
	return fun;
}

ScalarFunction MakeExtractStringFunction(string name, LogicalType path_type, LogicalType arg0_type = JsonoType()) {
	ScalarFunction fun(Identifier(std::move(name)), {arg0_type, std::move(path_type)}, LogicalType::VARCHAR,
	                   JsonoExtractStringExecute, JsonoExtractBind, nullptr, ExtractLocalState::Init);
	ResolveAnyArg0(fun, arg0_type);
	fun.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	fun.SetFallible();
	return fun;
}

} // namespace

// Native jsono extract functions, exposed so the optimizer can read a non-shred path
// straight off the shredded residual (a JSONO value) instead of routing it through
// core json's serialize-then-parse path.
ScalarFunction JsonoExtractStringFunction(const LogicalType &path_type) {
	return MakeExtractStringFunction("jsono_extract_string", path_type);
}

ScalarFunction JsonoExtractFunction(const LogicalType &path_type) {
	return MakeExtractFunction("jsono_extract", path_type);
}

ScalarFunction JsonoInternalLaneExtractFunction(const LogicalType &lane_type) {
	ScalarFunction fun("__jsono_internal_lane_extract", {JsonoType(), lane_type, LogicalType::BIGINT}, JsonoType(),
	                   JsonoInternalLaneExtractExecute, nullptr, nullptr, ExtractLocalState::Init);
	fun.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	fun.SetFallible();
	return fun;
}

ScalarFunction JsonoInternalLaneExtractStringFunction(const LogicalType &lane_type) {
	ScalarFunction fun("__jsono_internal_lane_extract_string", {JsonoType(), lane_type, LogicalType::BIGINT},
	                   LogicalType::VARCHAR, JsonoInternalLaneExtractStringExecute, nullptr, nullptr,
	                   ExtractLocalState::Init);
	fun.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	fun.SetFallible();
	return fun;
}

ScalarFunction JsonoInternalLaneCastFunction(const LogicalType &lane_type) {
	ScalarFunction fun("__jsono_internal_lane_cast", {JsonoType(), lane_type, LogicalType::BIGINT}, lane_type,
	                   JsonoInternalLaneCastExecute, nullptr, nullptr, ExtractLocalState::Init);
	fun.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	fun.SetFallible();
	return fun;
}

void RegisterJsonoExtract(ExtensionLoader &loader) {
	ScalarFunctionSet extract("jsono_extract");
	extract.AddFunction(MakeExtractFunction("jsono_extract", LogicalType::VARCHAR, LogicalType::ANY));
	extract.AddFunction(MakeExtractFunction("jsono_extract", LogicalType::BIGINT, LogicalType::ANY));
	loader.RegisterFunction(std::move(extract));

	// json_extract is core-owned: keep it hard-typed on plain JSONO (an ANY overload would tie with
	// core's on cast cost and the first-registered — core's — would win, so ANY is unreliable here).
	ScalarFunctionSet core_extract("json_extract");
	core_extract.AddFunction(MakeExtractFunction("json_extract", LogicalType::VARCHAR));
	core_extract.AddFunction(MakeExtractFunction("json_extract", LogicalType::BIGINT));
	loader.RegisterFunction(std::move(core_extract));

	ScalarFunctionSet extract_string("jsono_extract_string");
	extract_string.AddFunction(
	    MakeExtractStringFunction("jsono_extract_string", LogicalType::VARCHAR, LogicalType::ANY));
	extract_string.AddFunction(
	    MakeExtractStringFunction("jsono_extract_string", LogicalType::BIGINT, LogicalType::ANY));
	loader.RegisterFunction(std::move(extract_string));

	ScalarFunctionSet arrow_string("->>");
	arrow_string.AddFunction(MakeExtractStringFunction("->>", LogicalType::VARCHAR));
	arrow_string.AddFunction(MakeExtractStringFunction("->>", LogicalType::BIGINT));
	loader.RegisterFunction(std::move(arrow_string));
}

} // namespace duckdb
