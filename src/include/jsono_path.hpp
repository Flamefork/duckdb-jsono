#pragma once

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/binder_exception.hpp"
#include "duckdb/common/string.hpp"
#include "duckdb/common/vector.hpp"

#include "string_view.hpp"
#include "utf8proc_wrapper.hpp"

#include <cctype>
#include <cstdint>
#include <limits>
#include <utility>

namespace duckdb {

// Shared JSONPath grammar for JSONO functions (path arguments, jsono_transform navigation, the
// shredding spec, the shred manifest). Supports dotted keys, quoted keys, numeric array indices,
// and a single [*] wildcard level.
enum class PathStepKind : uint8_t { Key, Index, Wildcard };

struct PathStep {
	PathStep() = default;
	PathStep(PathStepKind kind_p, string key_p, idx_t index_p) : kind(kind_p), key(std::move(key_p)), index(index_p) {
	}

	PathStepKind kind;
	string key;
	idx_t index = 0;
};

struct JsonoPathSpec {
	JsonoPathSpec() = default;
	JsonoPathSpec(string text_p, vector<PathStep> steps_p) : text(std::move(text_p)), steps(std::move(steps_p)) {
	}

	string text;
	vector<PathStep> steps;
};

[[noreturn]] inline void ThrowInvalidPath(const char *function_name, const string &path) {
	throw BinderException("%s: invalid path '%s'", function_name, path);
}

// One step sequence has two text spellings (docs/adr/0003). The ADDRESS is what jsono prints and takes
// back in a path argument: core JSONPath grammar, where a bare step that starts with `*` is a wildcard,
// so a `*`-leading key is quoted and a bare `*` step is refused. The MANIFEST spelling is the body$2
// shred manifest's stored path text: it predates that rule, writes a `*`-leading key bare, and reads
// such a step as a key. The two spellings differ only in that.
enum class JsonoPathSpelling : uint8_t { Address, Manifest };

// Whether core JSONPath reads `key`, written as a bare `.key` step, as a wildcard: the address quotes
// such a key and refuses such a bare step.
inline bool JsonoBareStepIsWildcard(nonstd::string_view key) {
	return !key.empty() && key[0] == '*';
}

inline vector<PathStep> ParseJsonoPathSpelling(const string &path, const char *function_name,
                                               JsonoPathSpelling spelling) {
	if (path.empty() || path[0] != '$') {
		ThrowInvalidPath(function_name, path);
	}
	vector<PathStep> steps;
	idx_t wildcard_count = 0;
	size_t i = 1;
	while (i < path.size()) {
		if (path[i] == '.') {
			i++;
			if (i >= path.size()) {
				ThrowInvalidPath(function_name, path);
			}
			if (path[i] == '"') {
				i++;
				string key;
				bool closed = false;
				while (i < path.size()) {
					auto c = path[i++];
					if (c == '"') {
						closed = true;
						break;
					}
					if (c == '\\') {
						if (i >= path.size() || (path[i] != '"' && path[i] != '\\')) {
							ThrowInvalidPath(function_name, path);
						}
						key.push_back(path[i++]);
						continue;
					}
					key.push_back(c);
				}
				if (!closed) {
					ThrowInvalidPath(function_name, path);
				}
				steps.push_back(PathStep {PathStepKind::Key, std::move(key), 0});
				continue;
			}

			auto start = i;
			while (i < path.size() && path[i] != '.' && path[i] != '[' && path[i] != ']' && path[i] != '"') {
				i++;
			}
			if (i == start) {
				ThrowInvalidPath(function_name, path);
			}
			if (spelling == JsonoPathSpelling::Address &&
			    JsonoBareStepIsWildcard(nonstd::string_view(path.data() + start, i - start))) {
				throw BinderException("%s: unquoted path step '%s' in '%s' starts with '*', which JSONPath reads as a "
				                      "wildcard; to name an object key, quote it, as in $.\"*\"",
				                      function_name, path.substr(start, i - start), path);
			}
			steps.push_back(PathStep {PathStepKind::Key, path.substr(start, i - start), 0});
			continue;
		}
		if (path[i] == '[') {
			i++;
			if (i >= path.size()) {
				ThrowInvalidPath(function_name, path);
			}
			if (path[i] == '*') {
				// A wildcard needs a step before it: the first step of a path is an index or a key.
				if (steps.empty()) {
					ThrowInvalidPath(function_name, path);
				}
				i++;
				if (i >= path.size() || path[i] != ']') {
					ThrowInvalidPath(function_name, path);
				}
				i++;
				wildcard_count++;
				if (wildcard_count > 1) {
					throw BinderException("%s: multiple wildcard levels are not supported", function_name);
				}
				steps.push_back(PathStep {PathStepKind::Wildcard, string(), 0});
				continue;
			}
			if (path[i] == '-') {
				throw BinderException("%s: negative array index is not supported", function_name);
			}
			if (!std::isdigit(static_cast<unsigned char>(path[i]))) {
				ThrowInvalidPath(function_name, path);
			}
			idx_t index = 0;
			while (i < path.size() && std::isdigit(static_cast<unsigned char>(path[i]))) {
				idx_t digit = idx_t(path[i] - '0');
				if (index > (std::numeric_limits<idx_t>::max() - digit) / 10) {
					throw BinderException("%s: array index out of range in path '%s'", function_name, path);
				}
				index = index * 10 + digit;
				i++;
			}
			if (i >= path.size() || path[i] != ']') {
				ThrowInvalidPath(function_name, path);
			}
			i++;
			steps.push_back(PathStep {PathStepKind::Index, string(), index});
			continue;
		}
		ThrowInvalidPath(function_name, path);
	}
	return steps;
}

// Parse a `$`-rooted address: every path argument and every spec path a user writes.
inline vector<PathStep> ParseJsonoPath(const string &path, const char *function_name) {
	return ParseJsonoPathSpelling(path, function_name, JsonoPathSpelling::Address);
}

// A bare key names a literal top-level object key, not a JSONPath expression: dots in the
// key (e.g. analytics "utm.source") must not be read as nesting.
inline vector<PathStep> LiteralKeyPath(const string &name) {
	vector<PathStep> path;
	path.push_back(PathStep {PathStepKind::Key, name, 0});
	return path;
}

// Whether `steps` is a path a shred lane may carry: a non-empty pure object-key chain. The residual
// emit removes one object key per step, and only an object key can be re-filled by the object
// overlay on reconstruction, so an array-index or root `$` lane could never be rebuilt.
inline bool IsObjectKeyPath(const vector<PathStep> &steps) {
	for (auto &step : steps) {
		if (step.kind != PathStepKind::Key) {
			return false;
		}
	}
	return !steps.empty();
}

// Append `key` to a `$`-rooted path as one `.key` step, quoting it exactly when a bare step would not
// read back as this key: an empty key, one carrying a character the parser treats as structural (a
// bare `.foo` step spans only up to the next . [ ] ", and a backslash is an escape inside a quoted
// key), and in the address spelling a `*`-leading key, which core JSONPath reads as a wildcard. The
// single owner of the quoting rule, so a path this project prints always re-parses to the steps it
// came from.
inline void AppendPathKey(string &path, nonstd::string_view key, JsonoPathSpelling spelling) {
	bool needs_quote = key.empty() || (spelling == JsonoPathSpelling::Address && JsonoBareStepIsWildcard(key));
	for (char c : key) {
		if (c == '.' || c == '[' || c == ']' || c == '"' || c == '\\') {
			needs_quote = true;
			break;
		}
	}
	path.push_back('.');
	if (!needs_quote) {
		path.append(key.data(), key.size());
		return;
	}
	path.push_back('"');
	for (char c : key) {
		if (c == '"' || c == '\\') {
			path.push_back('\\');
		}
		path.push_back(c);
	}
	path.push_back('"');
}

// Append `key` as one step of an address — the spelling of every path jsono shows.
inline void AppendJsonPathKey(string &path, nonstd::string_view key) {
	AppendPathKey(path, key, JsonoPathSpelling::Address);
}

inline vector<PathStep> ArrayIndexPath(idx_t index) {
	vector<PathStep> path;
	path.push_back(PathStep {PathStepKind::Index, string(), index});
	return path;
}

inline bool PathStepEquals(const PathStep &left, const PathStep &right) {
	return left.kind == right.kind && left.key == right.key && left.index == right.index;
}

inline bool PathStepsEqual(const vector<PathStep> &left, const vector<PathStep> &right) {
	if (left.size() != right.size()) {
		return false;
	}
	for (idx_t step_index = 0; step_index < left.size(); step_index++) {
		if (!PathStepEquals(left[step_index], right[step_index])) {
			return false;
		}
	}
	return true;
}

inline bool JsonoPathSpecEqual(const JsonoPathSpec &left, const JsonoPathSpec &right) {
	return left.text == right.text && PathStepsEqual(left.steps, right.steps);
}

// Serialize object-key / array-index steps back to a `$`-rooted path in `spelling` that
// ParseJsonoPathSpelling round-trips. Fails for any wildcard, which a path cannot spell outside
// jsono_transform — the caller then declines rather than emit an unparseable path.
inline bool TryStepsToPath(const vector<PathStep> &steps, JsonoPathSpelling spelling, string &out) {
	string path = "$";
	for (auto &step : steps) {
		switch (step.kind) {
		case PathStepKind::Key:
			AppendPathKey(path, nonstd::string_view(step.key.data(), step.key.size()), spelling);
			break;
		case PathStepKind::Index:
			path.push_back('[');
			path.append(std::to_string(step.index));
			path.push_back(']');
			break;
		case PathStepKind::Wildcard:
			return false;
		}
	}
	out = std::move(path);
	return true;
}

// The address of `steps` — what every diagnostic that names a path and the spec DSL the constructor and
// the advisor emit print.
inline bool TryStepsToJsonPath(const vector<PathStep> &steps, string &out) {
	return TryStepsToPath(steps, JsonoPathSpelling::Address, out);
}

// ===== The lane-name boundary =====
//
// A shred lane has two names. The LOGICAL path is the object-key chain it lifts out of the
// document: what reconstruct, render, jsono_entries and every diagnostic emit, and what the per-row
// shred manifest records. The PHYSICAL name is the STRUCT field the lane occupies inside `shreds`,
// and it is NOT that path as text — it is the path's STRUCTURE, serialized and encoded, so that two
// case-spellings of one key cannot collapse under DuckDB's case-insensitive field matching, and so
// that how the spec DSL spells a path cannot leak into the stored format. The functions below are
// the codec's implementation; the codec itself — the serialization, the alphabet, why the
// terminator is doubled, the worked examples — is specified in docs/jsono_format.md §Lane names,
// and only there.
//
// Both stages are order-preserving, so sorting encoded names IS sorting paths. That property is
// pinned by `test_lane_name_codec` in test/property/jsono_property.py, and it is the first thing to
// re-verify if the serialization is ever revisited. No list of what depends on it is kept anywhere:
// such a list inverts a dependency the compiler already tracks, and it goes stale the moment a
// client stops relying on the property — which is exactly what happened to the list that used to
// stand here, within one arc, when the keyed group_merge walkers started sorting by manifest path
// explicitly.

// Encode the lane path `steps` as its STRUCT field name. Every step must be an object key: an
// index or wildcard step has no lane to name (each step strips one object key from the residual),
// and admitting one here would mint a name whose decode contradicts the lane invariant.
inline string JsonoEncodeLaneName(const vector<PathStep> &steps) {
	if (steps.empty()) {
		throw InvalidInputException("jsono shred: a lane path must name at least one object key");
	}
	idx_t serialized_size = 0;
	for (auto &step : steps) {
		if (step.kind != PathStepKind::Key) {
			throw InvalidInputException("jsono shred: a lane path may only contain object keys");
		}
		// The decoder refuses a key that is not valid UTF-8, so accepting one here would let Encode mint
		// a name Decode calls non-canonical — and "canonical" is defined as "a name Encode could have
		// produced". Refusing on both sides makes the two describe one language instead of two that
		// happen to agree for every caller anyone has written.
		if (!Utf8Proc::IsValid(step.key.data(), step.key.size())) {
			throw InvalidInputException("jsono shred: a lane path key must be valid UTF-8");
		}
		serialized_size += step.key.size() + 2;
	}

	string serialized;
	serialized.reserve(serialized_size);
	for (auto &step : steps) {
		for (char c : step.key) {
			serialized.push_back(c);
			if (c == '\0') {
				serialized.push_back(static_cast<char>(0xFF));
			}
		}
		serialized.push_back('\0');
		serialized.push_back('\0');
	}

	const char digits[] = "0123456789abcdefghijklmnopqrstuv";
	string name;
	name.reserve((serialized.size() * 8 + 4) / 5);
	uint32_t buffer = 0;
	uint32_t bits = 0;
	for (char c : serialized) {
		buffer = (buffer << 8) | static_cast<unsigned char>(c);
		bits += 8;
		while (bits >= 5) {
			bits -= 5;
			name.push_back(digits[(buffer >> bits) & 0x1F]);
		}
	}
	if (bits > 0) {
		name.push_back(digits[(buffer << (5 - bits)) & 0x1F]);
	}
	return name;
}

inline bool JsonoBase32HexDigit(char c, uint8_t &value) {
	if (c >= '0' && c <= '9') {
		value = static_cast<uint8_t>(c - '0');
		return true;
	}
	// Upper case is rejected rather than folded: `C4000` decodes to the same bytes as `c4000`, so
	// accepting it would hand one lane two spellings — the very aliasing this codec removes.
	if (c >= 'a' && c <= 'v') {
		value = static_cast<uint8_t>(c - 'a' + 10);
		return true;
	}
	return false;
}

// Decode a lane name back to its path. Returns false — never throws — for any name that is not
// canonical, i.e. any name `JsonoEncodeLaneName` would not have produced: layout recognition runs
// this over arbitrary user structs and must classify them silently as "not JSONO" rather than fail
// the query. `steps` is assigned only on success.
inline bool JsonoTryDecodeLaneName(const string &name, vector<PathStep> &steps) {
	if (name.empty()) {
		return false;
	}
	string serialized;
	serialized.reserve(name.size() * 5 / 8);
	uint32_t buffer = 0;
	uint32_t bits = 0;
	for (char c : name) {
		uint8_t digit;
		if (!JsonoBase32HexDigit(c, digit)) {
			return false;
		}
		buffer = (buffer << 5) | digit;
		bits += 5;
		if (bits >= 8) {
			bits -= 8;
			serialized.push_back(static_cast<char>((buffer >> bits) & 0xFF));
		}
	}
	// One test covers both base32 rules: a name whose length is not a valid unpadded base32 length
	// leaves a whole character (>= 5 bits) decoding to nothing, and a name whose last character
	// carries non-zero unused bits leaves them set. Either way the bytes have a shorter spelling,
	// which is the one Encode writes, so this name is an alias and not canonical.
	if (bits >= 5 || (buffer & ((1u << bits) - 1)) != 0) {
		return false;
	}

	vector<PathStep> decoded;
	string key;
	idx_t i = 0;
	while (i < serialized.size()) {
		if (serialized[i] != '\0') {
			key.push_back(serialized[i]);
			i++;
			continue;
		}
		if (i + 1 >= serialized.size()) {
			return false;
		}
		auto partner = static_cast<unsigned char>(serialized[i + 1]);
		i += 2;
		if (partner == 0xFF) {
			key.push_back('\0');
			continue;
		}
		if (partner != 0x00) {
			return false;
		}
		// A key a writer could not have produced is not a lane name either. Every path a lane carries
		// came from a JSON key — yyjson validates the text, and a VARCHAR is valid by DuckDB's own
		// contract — so bytes that are not UTF-8 mean a hand-built or foreign struct. Without this the
		// grammar would accept a name every reader then dies on: the decoded path reaches Value(string),
		// which validates, so `jsono_layout_lanes` and `to_json` would throw on a type recognition just
		// called current. An embedded NUL is valid UTF-8 and stays supported.
		if (!Utf8Proc::IsValid(key.data(), key.size())) {
			return false;
		}
		decoded.push_back(PathStep {PathStepKind::Key, std::move(key), 0});
		key.clear();
	}
	if (!key.empty() || decoded.empty()) {
		return false;
	}
	steps = std::move(decoded);
	return true;
}

// Whether `name` is a name JsonoEncodeLaneName could have produced. The structural gate in layout
// recognition, which runs over arbitrary user structs and must classify them silently rather than
// fail the query. Canonicity subsumes the old object-key-path check: a decode yields nothing but a
// non-empty chain of Key steps.
inline bool JsonoLaneNameIsCanonical(const string &name) {
	vector<PathStep> steps;
	return JsonoTryDecodeLaneName(name, steps);
}

// Decode a lane's physical name into the logical path it lifts. Throws on a non-canonical name: no
// writer mints one and layout recognition refuses a type carrying one, so reaching this is a broken
// invariant rather than user input.
inline vector<PathStep> ShredNamePath(const string &name, const char *function_name) {
	vector<PathStep> steps;
	if (!JsonoTryDecodeLaneName(name, steps)) {
		throw InternalException("%s: shred lane name '%s' is not a canonical encoded path", function_name, name);
	}
	return steps;
}

// An object-array lane's element STRUCT names its subfields by the same codec one level down: a
// subfield is a one-step path. It has to, for the reason the lane names do — CombineStructTypes
// recurses into element structs, so an unencoded subfield name would collapse case-insensitively
// exactly like a lane name. These two are that rule's owners; nothing else spells the conversion.
inline string JsonoEncodeLaneSubfieldName(const string &key) {
	return JsonoEncodeLaneName(LiteralKeyPath(key));
}

// The JSON key a subfield's physical name spells. Throws on a name that is not one key: no writer
// mints one, and layout recognition (ShredSubfieldNamesAreCanonical) refuses a type carrying one, so
// reaching this is a broken invariant rather than user input.
inline string JsonoLaneSubfieldKey(const string &name, const char *function_name) {
	auto steps = ShredNamePath(name, function_name);
	if (steps.size() != 1) {
		throw InternalException("%s: lane subfield '%s' names a %llu-step path, not a single object key", function_name,
		                        name, (unsigned long long)steps.size());
	}
	return std::move(steps[0].key);
}

inline string JsonoLanePath(const string &name, JsonoPathSpelling spelling) {
	string path;
	if (!TryStepsToPath(ShredNamePath(name, "jsono lane"), spelling, path)) {
		throw InternalException("jsono lane: path of '%s' cannot be serialized", name);
	}
	return path;
}

// The lane's logical path as an address: what jsono_layout_lanes, jsono_shred_stats and every message
// naming a lane print.
inline string JsonoLaneAddress(const string &name) {
	return JsonoLanePath(name, JsonoPathSpelling::Address);
}

// The lane's logical path in the manifest spelling: what the per-row shred manifest stores. The single
// producer of that text, so the manifest a writer emits and the signature a reader verifies against
// are the same bytes by construction.
inline string JsonoLaneManifestPath(const string &name) {
	return JsonoLanePath(name, JsonoPathSpelling::Manifest);
}

// The address of a path read from a row's shred manifest, for introspection and for messages: a
// reader shows a user the address, never the stored spelling. A stored path is malformed unless it is
// an object-key chain written exactly as the writer writes it: another spelling of the same steps
// would show as the address of a lane the row does not name byte for byte. Malformed stored bytes are
// invalid input, not a bind error, so a validator that catches invalid input reports the row.
inline string JsonoManifestPathAddress(nonstd::string_view manifest_path) {
	auto text = string(manifest_path);
	vector<PathStep> steps;
	try {
		steps = ParseJsonoPathSpelling(text, "jsono shred manifest", JsonoPathSpelling::Manifest);
	} catch (const BinderException &) {
		steps.clear();
	}
	// An object-key chain always serializes: only a wildcard step cannot.
	bool object_key_path = IsObjectKeyPath(steps);
	string canonical;
	if (object_key_path) {
		TryStepsToPath(steps, JsonoPathSpelling::Manifest, canonical);
	}
	if (!object_key_path || canonical != text) {
		throw InvalidInputException(
		    "malformed JSONO: shred manifest path '%s' is not an object-key path in the manifest spelling", text);
	}
	string address;
	TryStepsToJsonPath(steps, address);
	return address;
}

// True unless `read` and the object-key path `key_path` provably diverge — i.e. on some
// shared-depth step both are object keys that differ. A wildcard or index at a shared step is
// treated as a possible match (not provably disjoint), and one path being a prefix of the other
// also shares a branch. Used to decide, conservatively, whether a read could touch a shredded
// array path (read it, descend into it, or sit on a container subtree that holds it) — whose
// lifted element values are stripped from the residual and so demand a reconstruct.
inline bool PathStepsMayShareBranch(const vector<PathStep> &read, const vector<PathStep> &key_path) {
	idx_t shared = read.size() < key_path.size() ? read.size() : key_path.size();
	for (idx_t i = 0; i < shared; i++) {
		if (read[i].kind == PathStepKind::Key && key_path[i].kind == PathStepKind::Key &&
		    read[i].key != key_path[i].key) {
			return false;
		}
	}
	return true;
}

// True if a pure object-key path ends at / continues past `key` when matched at `depth`. The
// size check precedes the [depth] read, so a path shorter than depth+1 never indexes OOB. The
// path ref is std::vector so duckdb::vector<PathStep> binds too (derived-to-base). Shared by the
// array read overlay, the residual skeleton emit, and the LWW tree strip.
inline bool PathTerminatesOnKey(const std::vector<PathStep> &path, size_t depth, nonstd::string_view key) {
	return path.size() == depth + 1 && nonstd::string_view(path[depth].key.data(), path[depth].key.size()) == key;
}

inline bool PathContinuesPastKey(const std::vector<PathStep> &path, size_t depth, nonstd::string_view key) {
	return path.size() > depth + 1 && nonstd::string_view(path[depth].key.data(), path[depth].key.size()) == key;
}

// Multi-path variants: "does any active path terminate on `key`" and "collect the active paths
// that continue past `key`". Templated over the path-pointer container so both the std::vector
// skeleton side and the duckdb::vector LWW side share them; both delegate to the predicates above.
template <class Paths>
inline bool AnyPathTerminatesOnKey(const Paths &paths, size_t depth, nonstd::string_view key) {
	for (auto *path : paths) {
		if (PathTerminatesOnKey(*path, depth, key)) {
			return true;
		}
	}
	return false;
}

template <class Paths>
inline void CollectContinuingPaths(const Paths &paths, size_t depth, nonstd::string_view key, Paths &out) {
	out.clear();
	for (auto *path : paths) {
		if (PathContinuesPastKey(*path, depth, key)) {
			out.push_back(path);
		}
	}
}

} // namespace duckdb
