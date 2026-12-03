#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mixbench {

// The two files of a Hugging Face GPT-2 snapshot that define its byte-level BPE
// (Issue #5, T6.2). Symbols are spelled in GPT-2's byte alphabet
// (gpt2_byte_alphabet.hpp).
using Gpt2TokenIdBySymbol = std::unordered_map<std::string, std::int32_t>;

// One merge rule: the left and right symbols, in rank order (line order).
using Gpt2MergeRule = std::pair<std::string, std::string>;

// vocab.json: one flat JSON object of symbol -> id. Throws std::runtime_error
// naming the path when the file cannot be read, is not a flat object of string
// keys and non-negative integer ids, is empty, or repeats a symbol.
Gpt2TokenIdBySymbol load_gpt2_vocabulary(const std::filesystem::path& vocabulary_path);

// The parser behind load_gpt2_vocabulary; `source_name` only labels errors.
Gpt2TokenIdBySymbol parse_gpt2_vocabulary_json(std::string_view json_text, const std::string& source_name);

// merges.txt: "#version" header lines, then one "left right" pair per line;
// blank lines are skipped. Throws std::runtime_error naming the path (and
// line) when the file cannot be read or a line is not exactly two symbols.
std::vector<Gpt2MergeRule> load_gpt2_merges(const std::filesystem::path& merges_path);

}  // namespace mixbench
