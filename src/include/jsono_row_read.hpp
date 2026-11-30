#pragma once

#include "jsono.hpp"
#include "jsono_lane_recover.hpp"
#include "jsono_locate.hpp"
#include "jsono_path.hpp"
#include "jsono_reader.hpp"
#include "jsono_render.hpp"

#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/string_vector.hpp"

#include "string_view.hpp"

#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
namespace jsono {

// Outcome of reading one row through JsonoRowReader. Null is an absent value (a SQL NULL row);
// Empty is a present row whose slots blob holds no value (readers map it to SQL NULL too, except
// the shredded readers that still emit shred-only output); Value hands out a parsed view.
enum class JsonoRowState : uint8_t { Null, Empty, Value };

// The (logical path, type-string) pairs of a reading type's shreds. Building them decodes every lane
// name out of its base32 form and renders every lane type — O(lanes) with an allocation per lane —
// which must not repeat on each chunk: a wide shredded merge inits a reader per input per chunk, so
// that build lands on every input of every chunk and is measurable against the whole operator. An
// operator therefore keeps one of these per input in its local state, across chunks.
//
// Identity is the LogicalType itself, compared by value (for a STRUCT the fast case is still one
// pointer compare on the shared type info). Keying on the ExtraTypeInfo ADDRESS was wrong for every
// type whose aux info is null — SQLNULL, VARCHAR, any scalar — where two different such types
// compared equal; that answered correctly only through a second file's reasoning (no aux ⇒ not
// shredded ⇒ both signature sets empty), which a new caller had no way to know it depended on.
//
// A miss builds a NEW vector and hands out shared ownership: whatever a verifier captured from a
// previous answer stays alive and immutable for as long as it is held, so re-resolving an input can
// never swap the lanes out from under an un-reset memo.
class JsonoShredSignatures {
public:
	const shared_ptr<const std::vector<JsonoShredSignature>> &For(const LogicalType &type) {
		if (!signatures_ || type != cached_type_) {
			auto built = make_shared_ptr<std::vector<JsonoShredSignature>>();
			JsonoBuildShredSignatures(type, *built);
			signatures_ = std::move(built);
			cached_type_ = type;
		}
		return signatures_;
	}

private:
	shared_ptr<const std::vector<JsonoShredSignature>> signatures_;
	LogicalType cached_type_;
};

// What a whole-document check does with a lane DuckDB converted to another type after the row was written. Refuse
// fails the read, for a reader that reads lane values as the column carries them; Accept passes the row and names the
// entry (ShredManifestVerifier::Retyped), for a reader that restores the written value or whose answer does not
// depend on lane values.
enum class RetypedLanes : uint8_t { Refuse, Accept };

// Memoized shred-manifest verification (the check itself is VerifyShredManifestEntries).
// Vectors are overwhelmingly manifest-homogeneous — the rows of one column chunk were shredded
// with the same spec — so after the first row a verification is one byte-compare of the row's
// manifest tail against the last verified tail.
class ShredManifestVerifier {
public:
	// Set before the first Verify; the memo of a row verified under the other rule does not carry over.
	void SetRetypedLanes(RetypedLanes rule) {
		ResetMemo();
		retyped_rule_ = rule;
	}

	// Signatures = the shreds the reading type carries, as (logical path, type-string) pairs. The
	// manifest records a lane's path, not its encoded field name, so the names are decoded here —
	// once per reader init, leaving VerifyShredManifestEntries a byte comparison and the tail
	// memoization untouched. Operators on a hot path pass a JsonoShredSignatures instead, so the
	// decode happens once rather than per chunk.
	void InitFromType(const LogicalType &type) {
		ResetMemo();
		external_.reset();
		JsonoBuildShredSignatures(type, owned_);
		order_ = BuildShredSignatureOrder(owned_);
	}

	// Signatures shared with a longer-lived cache, HELD: JsonoShredSignatures::For allocates a new
	// vector on every miss, so what this verifier captured stays alive and immutable however the
	// cache moves on — there is no window where a re-resolved input silently swaps the lanes under
	// this verifier's memo.
	void InitSignaturesRef(shared_ptr<const std::vector<JsonoShredSignature>> signatures) {
		ResetMemo();
		owned_.clear();
		external_ = std::move(signatures);
		order_ = BuildShredSignatureOrder(*external_);
	}

	// Signatures supplied by the caller (__jsono_internal_checked_residual receives them as plan
	// constants); the paths must be the same canonical logical form InitFromType decodes to.
	void InitSignatures(std::vector<JsonoShredSignature> signatures) {
		ResetMemo();
		external_.reset();
		owned_ = std::move(signatures);
		order_ = BuildShredSignatureOrder(owned_);
	}

	// The hot path is a row without a manifest (a plain residual, the overwhelming majority):
	// one offset compare and return, inlined into the caller's row loop so it pays no call. The
	// manifest parse/verify is out-of-line so it does not bloat that loop.
	JSONO_ALWAYS_INLINE void Verify(const JsonoView &view) {
		if (!view.HasShredManifest()) {
			return;
		}
		auto tail = view.ManifestTail();
		if (verified_ && TailMatches(tail)) {
			return;
		}
		VerifyManifested(tail);
	}

	// The manifest entries of the row `Verify` just accepted, as views into verifier-owned
	// bytes (stable until a row with a different manifest is verified). Empty for a row
	// without a manifest.
	const std::vector<ShredManifestEntry> &VerifiedEntries(const JsonoView &view) {
		if (!view.HasShredManifest()) {
			static const std::vector<ShredManifestEntry> no_entries;
			return no_entries;
		}
		return entries_;
	}

	// The entries of the row `Verify` just accepted whose lanes the reading type carries under another type, as views
	// into verifier-owned bytes. Empty for a row without a manifest, and always under RetypedLanes::Refuse.
	const std::vector<JsonoRetypedLane> &Retyped(const JsonoView &view) {
		if (!view.HasShredManifest()) {
			static const std::vector<JsonoRetypedLane> no_lanes;
			return no_lanes;
		}
		return retyped_;
	}

private:
	// Every Init begins here, so "initialized" means the same thing however it was reached. The
	// memoization keys on the manifest tail ALONE — two rows with byte-equal tails skip re-verifying —
	// which is sound only within one set of signatures. Leaving it across an Init would bless a row of
	// the new input against the lanes of the old one, silently, in the mechanism that exists to fail
	// loud.
	void ResetMemo() {
		tail_.clear();
		entries_.clear();
		retyped_.clear();
		verified_ = false;
	}

	// The signatures in force: an external cache when one was supplied, this reader's own otherwise.
	// Held as "external or own" rather than as one pointer that may aim at a member, so copying or
	// moving a reader cannot leave it verifying against the source's signatures. Before any Init the
	// own set is empty, which is the strictest reading: every manifest entry fails to match.
	const std::vector<JsonoShredSignature> &Signatures() const {
		return external_ ? *external_ : owned_;
	}

	void VerifyManifested(nonstd::string_view tail) {
		verified_ = false;
		tail_.assign(tail.data(), tail.size());
		ParseShredManifestBytes(tail_.data(), tail_.size(), entries_);
		retyped_.clear();
		VerifyShredManifestEntries(entries_, Signatures(), order_,
		                           retyped_rule_ == RetypedLanes::Accept ? &retyped_ : nullptr);
		verified_ = true;
	}

	bool TailMatches(nonstd::string_view tail) const {
		return tail.size() == tail_.size() && std::memcmp(tail.data(), tail_.data(), tail.size()) == 0;
	}

	shared_ptr<const std::vector<JsonoShredSignature>> external_;
	std::vector<JsonoShredSignature> owned_;
	std::vector<uint32_t> order_;
	std::string tail_;
	std::vector<ShredManifestEntry> entries_;
	std::vector<JsonoRetypedLane> retyped_;
	RetypedLanes retyped_rule_ = RetypedLanes::Refuse;
	bool verified_ = false;
};

// The message names the address: the manifest spelling is stored bytes, not a path a user writes.
inline void ThrowManifestCoversPath(nonstd::string_view manifest_path) {
	throw InvalidInputException(
	    "JSONO: path '%s' was shredded into a shred this value no longer carries (the row was narrowed "
	    "by a raw struct cast) and cannot be read losslessly",
	    JsonoManifestPathAddress(manifest_path).c_str());
}

// Manifest check for a point read over a residual that carries a shred manifest. `found_container`
// = false: the read path was not found — an exact manifest match (or a manifest leaf inside the
// missing subtree) means the value was stripped into a shred this reading context does not have,
// so fail loud instead of returning a silent NULL. `found_container` = true: the read returns a
// whole found container — a manifest leaf strictly inside it means the result would be missing
// that leaf. An honest shredded read never reaches either case (the optimizer reads shreds
// directly and reconstructs subtree reads that overlap a shred), so a hit here is always a row
// narrowed by a raw struct cast.
//
// `read_text` is the read path in the manifest spelling, the spelling the manifest stores: the same
// steps have one text there, so a manifest path equals the read path or extends it (one more `.`
// step) exactly when its bytes do.
inline void ThrowIfManifestCoversPath(const JsonoView &view, const std::string &read_text, bool found_container) {
	struct CoverSink {
		const std::string &read_text;
		bool found_container;
		void OnEntry(const ShredManifestEntry &entry) {
			if (entry.path.size() < read_text.size()) {
				return;
			}
			if (entry.path.size() == read_text.size()) {
				if (!found_container && entry.path == nonstd::string_view(read_text.data(), read_text.size())) {
					ThrowManifestCoversPath(entry.path);
				}
				return;
			}
			if (std::memcmp(entry.path.data(), read_text.data(), read_text.size()) == 0 &&
			    entry.path[read_text.size()] == '.') {
				ThrowManifestCoversPath(entry.path);
			}
		}
	};
	auto tail = view.ManifestTail();
	CoverSink sink {read_text, found_container};
	WalkShredManifestFramingBytes(tail.data(), tail.size(), sink);
}

// How a reader treats a row's shred manifest. One value per meaningful state, and every policy
// consumer switches over this enum, so a fourth policy fails compilation (-Werror=switch) at each
// place that must decide for it instead of inheriting a leftover default.
enum class ReadPolicy : uint8_t {
	// Verify every manifested row whole-document (the default): each manifest entry must name a
	// shred the input's type carries, under the type the row wrote.
	WholeDocument,
	// The same, except that a lane DuckDB converted to another type passes, and RowRetyped names it: for a reader that
	// restores the written value (the reconstruct) or whose answer does not depend on lane values.
	WholeDocumentRetyped,
	// No whole-document verify — the read checks only the two outcomes where a stripped value would
	// silently change ITS result (CheckPathMiss / CheckContainerRead).
	PointRead,
	// No verification at all (jsono_overlay's fold: its residual was verified upstream).
	Trusted,
};

// The row-read layer: every operator that decodes JSONO values reads rows through this object,
// which bundles the strict row read, the header parse and the shred-manifest check — the
// "every reader verifies the manifest" invariant (docs/jsono_format.md) holds by construction
// instead of per call site. Operators that only move blobs verbatim (identity copies, storage
// introspection) stay on ReadJsonoRowStrict: the manifest travels with the bytes, so a move is
// not a lossy read.
class JsonoRowReader {
public:
	// ReadPolicy::WholeDocument (a plain type carries no shreds, so any manifest fails loud as a
	// narrowed row).
	void Init(const Vector &input) {
		Reset(ReadPolicy::WholeDocument);
		InitJsonoVectorData(input, data_);
		verifier_.InitFromType(input.GetType());
	}

	// Same policy, but with the signatures kept in an operator-lifetime cache so the per-lane decode
	// happens once instead of on every chunk.
	void Init(const Vector &input, JsonoShredSignatures &cache) {
		Reset(ReadPolicy::WholeDocument);
		InitJsonoVectorData(input, data_);
		verifier_.InitSignaturesRef(cache.For(input.GetType()));
	}

	// ReadPolicy::WholeDocumentRetyped, with the signatures of the input's own type, of a longer-lived cache, or
	// supplied by the plan (__jsono_internal_checked_residual receives them as plan constants).
	void InitRetyped(const Vector &input) {
		Reset(ReadPolicy::WholeDocumentRetyped);
		InitJsonoVectorData(input, data_);
		verifier_.InitFromType(input.GetType());
	}

	void InitRetyped(const Vector &input, shared_ptr<const std::vector<JsonoShredSignature>> signatures) {
		Reset(ReadPolicy::WholeDocumentRetyped);
		InitJsonoVectorData(input, data_);
		verifier_.InitSignaturesRef(std::move(signatures));
	}

	void InitRetyped(const Vector &input, std::vector<JsonoShredSignature> signatures) {
		Reset(ReadPolicy::WholeDocumentRetyped);
		InitJsonoVectorData(input, data_);
		verifier_.InitSignatures(std::move(signatures));
	}

	// ReadPolicy::PointRead (extract / introspect / match / project): these legitimately read a
	// manifested residual the optimizer handed over — the rewrite routes only non-covered paths
	// here.
	void InitPointRead(const Vector &input) {
		Reset(ReadPolicy::PointRead);
		InitJsonoVectorData(input, data_);
	}

	// ReadPolicy::Trusted. The single sanctioned caller is jsono_overlay's fold: its residual
	// input legitimately carries a manifest that __jsono_internal_checked_residual already
	// verified upstream, and the overlay's job is precisely to refill those stripped paths from
	// the shreds.
	void InitTrusted(const Vector &input) {
		Reset(ReadPolicy::Trusted);
		InitJsonoVectorData(input, data_);
	}

	// Always-inline: this wraps the per-row hot path of every reader (extract, match,
	// project, transform, ...); left out-of-line the row loop pays a call and the
	// blob/view out-params stop scalarizing.
	JSONO_ALWAYS_INLINE JsonoRowState Read(idx_t row, JsonoBlobRow &blob, JsonoView &view) {
		if (!ReadJsonoRowStrict(data_, row, blob)) {
			return JsonoRowState::Null;
		}
		return ParseAndVerify(blob, view);
	}

	// Whether the row holds a document, without parsing its blobs: the strict read still fails loud on a row whose
	// body is lost.
	JSONO_ALWAYS_INLINE bool ReadPresent(idx_t row) {
		JsonoBlobRow blob;
		return ReadJsonoRowStrict(data_, row, blob);
	}

	// Permissive read for optimizer-injected expressions that can see NULL body fields on rows
	// the surrounding CASE discards (see ReadJsonoRow).
	JsonoRowState ReadPermissive(idx_t row, JsonoBlobRow &blob, JsonoView &view) {
		if (!ReadJsonoRow(data_, row, blob)) {
			return JsonoRowState::Null;
		}
		return ParseAndVerify(blob, view);
	}

	// Point-read checks, memoized by the manifest tail. `steps` must be a stable object across
	// calls on one reader (it keys the memo); both are no-ops for rows without a manifest.
	void CheckPathMiss(const JsonoView &view, const vector<PathStep> &steps) {
		CheckCover(view, steps, false, miss_memo_);
	}

	void CheckContainerRead(const JsonoView &view, const vector<PathStep> &steps) {
		CheckCover(view, steps, true, container_memo_);
	}

	// The check of a read of one scalar lane: an entry of the row's manifest for that lane's own path names the
	// scalar type the row wrote it as, which must be the lane's or one DuckDB converted it from. The rest of the
	// manifest is about other paths. Returns whether the row has such an entry, and sets `written` to its type.
	static bool CheckLane(const JsonoView &view, const JsonoShredSignature &lane, JsonoScalarPrimitive &written) {
		struct LaneSink {
			const JsonoShredSignature &lane;
			JsonoScalarPrimitive &written;
			bool found;
			void OnEntry(const ShredManifestEntry &entry) {
				if (entry.path == nonstd::string_view(lane.path.data(), lane.path.size())) {
					VerifyShredManifestEntry(entry, lane);
					written = ShredManifestTypePrimitive(entry.type);
					found = true;
				}
			}
		};
		LaneSink sink {lane, written, false};
		auto tail = view.ManifestTail();
		WalkShredManifestFramingBytes(tail.data(), tail.size(), sink);
		return sink.found;
	}

	// The verified manifest entries of the row just read (the reshred writer carries the
	// stripped state of kept shreds over to its output manifest). Only the whole-document policy
	// verifies and collects entries; under any other policy the verifier's answer for a manifested
	// row would be the EMPTY list, which reads as "nothing was stripped" — a confident wrong
	// answer — so asking is a caller bug. The switch has no default on purpose: a fourth policy
	// must decide its answer here before it compiles.
	const std::vector<ShredManifestEntry> &RowManifest(const JsonoView &view) {
		switch (policy_) {
		case ReadPolicy::PointRead:
		case ReadPolicy::Trusted:
			throw InternalException("jsono: RowManifest requires the whole-document read policy");
		case ReadPolicy::WholeDocument:
		case ReadPolicy::WholeDocumentRetyped:
			break;
		}
		return verifier_.VerifiedEntries(view);
	}

	// The manifest entries of the row just read whose lanes the input's type carries under another type. Only
	// ReadPolicy::WholeDocumentRetyped passes such a row; under any other policy the empty answer would read as "every
	// lane holds the written value", so asking is a caller bug.
	const std::vector<JsonoRetypedLane> &RowRetyped(const JsonoView &view) {
		switch (policy_) {
		case ReadPolicy::WholeDocument:
		case ReadPolicy::PointRead:
		case ReadPolicy::Trusted:
			throw InternalException("jsono: RowRetyped requires the retype-tolerant whole-document read policy");
		case ReadPolicy::WholeDocumentRetyped:
			break;
		}
		return verifier_.Retyped(view);
	}

	// The input string_heap child vector (post-flatten). A VARCHAR reader references its heap
	// into the result so a String/NumberText value can be emitted as a string_t pointing
	// straight into these bytes — see ZeroCopyHeapText / StringVector::AddHeapReference.
	const Vector &StringHeapVector() const {
		return *data_.string_heap_vec;
	}

private:
	struct CoverMemo {
		const vector<PathStep> *steps = nullptr;
		std::string read_text;
		std::string tail;
		bool ok = false;
	};

	// Every Init begins here: a re-init is a new input, and both the policy and the cover memos
	// (keyed by manifest tail plus a `steps` ADDRESS, which a new call site can reuse) describe the
	// old one. Carrying either over would answer a question about the new input with the old
	// input's proof.
	void Reset(ReadPolicy policy) {
		policy_ = policy;
		verifier_.SetRetypedLanes(policy == ReadPolicy::WholeDocumentRetyped ? RetypedLanes::Accept
		                                                                     : RetypedLanes::Refuse);
		miss_memo_ = CoverMemo();
		container_memo_ = CoverMemo();
	}

	JSONO_ALWAYS_INLINE JsonoRowState ParseAndVerify(const JsonoBlobRow &blob, JsonoView &view) {
		view = MakeJsonoView(blob);
		if (!view.ParseHeader() || view.Slots() == 0) {
			return JsonoRowState::Empty;
		}
		if (policy_ == ReadPolicy::WholeDocument || policy_ == ReadPolicy::WholeDocumentRetyped) {
			verifier_.Verify(view);
		}
		return JsonoRowState::Value;
	}

	void CheckCover(const JsonoView &view, const vector<PathStep> &steps, bool found_container, CoverMemo &memo) {
		if (!view.HasShredManifest()) {
			return;
		}
		auto tail = view.ManifestTail();
		if (memo.ok && memo.steps == &steps && tail.size() == memo.tail.size() &&
		    std::memcmp(tail.data(), memo.tail.data(), tail.size()) == 0) {
			return;
		}
		memo.ok = false;
		if (memo.steps != &steps) {
			memo.steps = &steps;
			// Built in the manifest spelling: the check compares this text with stored manifest paths
			// byte for byte, and the address spells a `*`-leading key differently. A point read has no
			// wildcard step (its bind refuses one), the only step a path cannot spell.
			bool spelled = TryStepsToPath(steps, JsonoPathSpelling::Manifest, memo.read_text);
			D_ASSERT(spelled);
			(void)spelled;
		}
		ThrowIfManifestCoversPath(view, memo.read_text, found_container);
		memo.tail.assign(tail.data(), tail.size());
		memo.ok = true;
	}

	JsonoVectorData data_;
	ShredManifestVerifier verifier_;
	ReadPolicy policy_ = ReadPolicy::WholeDocument;
	CoverMemo miss_memo_;
	CoverMemo container_memo_;
};

// Locate-then-render: classify the value at `located_cursor` (container / inline scalar / rendered
// scalar / JSON null) and drive a SINK with the resulting `->>` text. The manifest guard
// (CheckContainerRead) fires for a container exactly as a direct read would. The readers that share
// this — the optimizer's filter matcher and projection writer, and jsono_extract_string — differ only
// in the terminal action, captured by the sink: OnInlineText sees heap-backed text (a String/
// NumberText value, zero-copyable straight out of string_heap), OnRenderedText sees transient
// `scratch` bytes (a serialized container or a rendered numeric/bool, must be copied), OnNull is the
// SQL-NULL outcome (JSON null, or — for the matcher — a non-match).
struct JsonoScalarText {
	nonstd::string_view value;
	bool inline_text = false;
};

inline bool TryGetScalarExtractText(const JsonoScalar &scalar, ConvertedJSONHolder &holder, std::string &scratch,
                                    JsonoScalarText &text) {
	if (scalar.kind == JsonoScalarKind::Null) {
		return false;
	}
	if (scalar.kind == JsonoScalarKind::String || scalar.kind == JsonoScalarKind::NumberText) {
		text.value = scalar.text;
		text.inline_text = true;
		return true;
	}
	scratch.clear();
	if (RenderExtractText(scalar, holder, scratch)) {
		return false;
	}
	text.value = nonstd::string_view(scratch.data(), scratch.size());
	text.inline_text = false;
	return true;
}

template <class SINK>
JSONO_ALWAYS_INLINE void EmitLocatedText(JsonoRowReader &reader, const JsonoView &view, const vector<PathStep> &steps,
                                         const JsonoCursor &located_cursor, ConvertedJSONHolder &holder,
                                         std::string &scratch, SINK &sink) {
	auto slot_tag = SlotTag(view.SlotAt(located_cursor.pos));
	if (slot_tag == tag::OBJ_START || slot_tag == tag::ARR_START) {
		// Serializing the whole container would silently include/drop a manifest leaf inside it.
		reader.CheckContainerRead(view, steps);
		scratch.clear();
		auto cursor = located_cursor;
		AppendJsonValueText(view, cursor, holder, scratch, 0);
		sink.OnRenderedText(nonstd::string_view(scratch.data(), scratch.size()));
		return;
	}
	auto cursor = located_cursor;
	auto scalar = DecodeScalarAt(view, cursor);
	JsonoScalarText text;
	if (!TryGetScalarExtractText(scalar, holder, scratch, text)) {
		sink.OnNull();
		return;
	}
	if (text.inline_text) {
		sink.OnInlineText(text.value);
		return;
	}
	sink.OnRenderedText(text.value);
}

// EmitLocatedText sink that writes `->>` text into a FLAT string result vector (the optimizer's
// projection writer and jsono_extract_string share it). A valid row references zero-copy heap text or
// copies the rendered bytes; a null outcome sets the row NULL. The caller must AddHeapReference the
// input string_heap so the zero-copy values stay alive.
struct JsonoExtractStringSink {
	Vector &result;
	string_t *result_data;
	idx_t row;

	void OnInlineText(nonstd::string_view text) {
		FlatVector::ValidityMutable(result).SetValid(row);
		result_data[row] = ZeroCopyHeapText(text);
	}
	void OnRenderedText(nonstd::string_view text) {
		FlatVector::ValidityMutable(result).SetValid(row);
		result_data[row] = StringVector::AddString(result, text.data(), text.size());
	}
	void OnNull() {
		FlatVector::SetNull(result, row, true);
	}
};

template <class POLICY>
void JsonoPointReadRows(JsonoRowReader &reader, idx_t count, const vector<PathStep> *steps,
                        JsonoPathLocateState &locate_state, POLICY &policy) {
	JsonoView view;
	for (idx_t row = 0; row < count; row++) {
		locate_state.NextRow();
		JsonoBlobRow blob;
		if (reader.Read(row, blob, view) != JsonoRowState::Value) {
			policy.Null(row);
			continue;
		}
		JsonoCursor cursor;
		if (steps) {
			if (!LocatePathSteps(locate_state, 0, *steps, view, cursor)) {
				reader.CheckPathMiss(view, *steps);
				policy.Null(row);
				continue;
			}
		}
		policy.Found(reader, view, steps, cursor, row);
	}
}

// The type each shred set wrote one scalar lane as. The manifest names each lane as its row's set typed it, so a set
// is known by being the reading type's own — the lane's type — or by one manifest entry of the lane. `$jsono$set` is
// the row's set; clean and dirty rows share one.
class JsonoLaneSetProof {
public:
	JsonoLaneSetProof(uint64_t layout_hash, JsonoScalarPrimitive carried)
	    : carried_(carried), reading_set_(SetKeyOfMarker(int64_t(layout_hash))), proven_set_(reading_set_),
	      proven_written_(carried) {
	}

	// Whether the row's set is the reading type's own: it wrote the lane as the lane's type.
	bool InReadingSet(const UnifiedVectorFormat &markers, idx_t row) const {
		return RowIsValid(markers, row) &&
		       SetKeyOfMarker(UnifiedVectorFormat::GetData<int64_t>(markers)[RowIndex(markers, row)]) == reading_set_;
	}

	// The type the row's set wrote the lane as. A set that never stripped the lane has no entry to say, and answers
	// the lane's type: its rows hold no value in the lane.
	JsonoScalarPrimitive Check(const JsonoView &view, const JsonoShredSignature &lane,
	                           const UnifiedVectorFormat &markers, idx_t row) {
		if (!RowIsValid(markers, row)) {
			JsonoScalarPrimitive written;
			return CheckManifest(view, lane, written) ? written : carried_;
		}
		auto set = SetKeyOfMarker(UnifiedVectorFormat::GetData<int64_t>(markers)[RowIndex(markers, row)]);
		if (set == reading_set_) {
			return carried_;
		}
		if (set == proven_set_) {
			return proven_written_;
		}
		JsonoScalarPrimitive written;
		if (!CheckManifest(view, lane, written)) {
			return carried_;
		}
		proven_set_ = set;
		proven_written_ = written;
		return written;
	}

	// A row the lane does not answer (it is NULL there). A row that stripped the path into a lane DuckDB converted
	// lost its value: the conversion NULL-filled the lane, or a raw cast dropped it and added it back under another
	// type. The read fails, as it does for a dropped lane. A row of a set that wrote the lane as the reading type does
	// is not asked.
	void CheckUnanswered(const JsonoView &view, const JsonoShredSignature &lane, const UnifiedVectorFormat &markers,
	                     idx_t row) {
		bool marker_valid = RowIsValid(markers, row);
		uint64_t set = 0;
		if (marker_valid) {
			set = SetKeyOfMarker(UnifiedVectorFormat::GetData<int64_t>(markers)[RowIndex(markers, row)]);
			if (set == reading_set_ || (set == proven_set_ && proven_written_ == carried_)) {
				return;
			}
		}
		JsonoScalarPrimitive written;
		if (!CheckManifest(view, lane, written)) {
			return;
		}
		if (marker_valid) {
			proven_set_ = set;
			proven_written_ = written;
		}
		if (written != carried_) {
			ThrowShredManifestEntryRetyped(
			    ShredManifestEntry {nonstd::string_view(lane.path.data(), lane.path.size()),
			                        nonstd::string_view(JsonoScalarPrimitiveTypeName(written)), nonstd::string_view()});
		}
	}

private:
	static uint64_t SetKeyOfMarker(int64_t marker) {
		return uint64_t(marker) | JSONO_DIRTY_HASH_FLIP;
	}

	// A set that never carried the lane has no entry to prove it, so its rows keep asking: the walk is
	// skipped for the manifest just walked.
	bool CheckManifest(const JsonoView &view, const JsonoShredSignature &lane, JsonoScalarPrimitive &written) {
		if (!view.HasShredManifest()) {
			return false;
		}
		auto tail = view.ManifestTail();
		if (tail != nonstd::string_view(checked_tail_.data(), checked_tail_.size())) {
			checked_tail_has_lane_ = JsonoRowReader::CheckLane(view, lane, checked_written_);
			checked_tail_.assign(tail.data(), tail.size());
		}
		written = checked_written_;
		return checked_tail_has_lane_;
	}

	JsonoScalarPrimitive carried_;
	uint64_t reading_set_;
	uint64_t proven_set_;
	JsonoScalarPrimitive proven_written_;
	std::string checked_tail_;
	bool checked_tail_has_lane_ = false;
	JsonoScalarPrimitive checked_written_ = JsonoScalarPrimitive::Varchar;
};

// A point read of an exact scalar lane: `lane_values` holds the value at `steps` on the rows that stripped it
// from the residual and is NULL on every other row, where the residual answers. The residual carries
// its manifest, and the row's set is checked (JsonoLaneSetProof) unless the answer is a scalar in the
// residual, which was never stripped. A lane retyped after the row was written answers with the type the row's set
// wrote it as, and the policy restores the written value; a NULL lane where the row stripped the path into a
// retyped lane is a loss and fails. A container in the residual can be the skeleton an array lane left there. Past the
// check a path miss on the residual side means the document has no such key: a lane stripped from inside the path
// leaves its container in the residual.
template <class POLICY>
void JsonoLanePointReadRows(JsonoRowReader &reader, idx_t count, const vector<PathStep> &steps,
                            const JsonoShredSignature &lane, uint64_t layout_hash,
                            const UnifiedVectorFormat &lane_values, const UnifiedVectorFormat &markers,
                            JsonoPathLocateState &locate_state, POLICY &policy) {
	auto carried = ShredManifestTypePrimitive(lane.type);
	JsonoLaneSetProof proof(layout_hash, carried);
	JsonoLaneValuePlace place {nonstd::string_view(lane.path.data(), lane.path.size()), {}, false};
	JsonoView view;
	for (idx_t row = 0; row < count; row++) {
		locate_state.NextRow();
		// A lane value of the reading type's own set is the answer: the residual blobs are not parsed.
		if (RowIsValid(lane_values, row) && proof.InReadingSet(markers, row) && reader.ReadPresent(row)) {
			policy.Lane(lane_values, RowIndex(lane_values, row), row, carried, place);
			continue;
		}
		JsonoBlobRow blob;
		if (reader.Read(row, blob, view) != JsonoRowState::Value) {
			policy.Null(row);
			continue;
		}
		if (RowIsValid(lane_values, row)) {
			auto written = proof.Check(view, lane, markers, row);
			policy.Lane(lane_values, RowIndex(lane_values, row), row, written, place);
			continue;
		}
		JsonoCursor cursor;
		if (!LocatePathSteps(locate_state, 0, steps, view, cursor)) {
			proof.CheckUnanswered(view, lane, markers, row);
			policy.Null(row);
			continue;
		}
		auto found_tag = SlotTag(view.SlotAt(cursor.pos));
		if (found_tag == tag::OBJ_START || found_tag == tag::ARR_START) {
			proof.CheckUnanswered(view, lane, markers, row);
		}
		policy.Found(reader, view, &steps, cursor, row);
	}
}

} // namespace jsono
} // namespace duckdb
