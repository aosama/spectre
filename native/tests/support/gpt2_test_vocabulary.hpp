#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mixbench/gpt2_byte_alphabet.hpp"
#include "mixbench/gpt2_vocabulary_files.hpp"

namespace mixbench::testing {

// A tiny GPT-2-shaped vocabulary for tokenizer tests (T6.2): the 256 byte
// symbols with ids 0..255 in byte order, then each merge result in merge order
// (ids 256, 257, ...), then any extra symbols. The real 50,257-entry snapshot
// is not committed, so mechanics are tested on this one.
struct TestVocabulary {
  Gpt2TokenIdBySymbol token_id_by_symbol;
  std::vector<Gpt2MergeRule> merge_rules;
};

inline TestVocabulary make_test_vocabulary(const std::vector<Gpt2MergeRule>& merge_rules,
                                           const std::vector<std::string>& extra_symbols = {}) {
  TestVocabulary vocabulary;
  const std::array<std::string, 256> symbol_by_byte = gpt2_byte_symbols();
  for (std::size_t byte_value = 0; byte_value < symbol_by_byte.size(); ++byte_value) {
    vocabulary.token_id_by_symbol.emplace(symbol_by_byte[byte_value], static_cast<std::int32_t>(byte_value));
  }
  for (const Gpt2MergeRule& merge_rule : merge_rules) {
    const auto next_token_id = static_cast<std::int32_t>(vocabulary.token_id_by_symbol.size());
    vocabulary.token_id_by_symbol.emplace(merge_rule.first + merge_rule.second, next_token_id);
  }
  for (const std::string& extra_symbol : extra_symbols) {
    const auto next_token_id = static_cast<std::int32_t>(vocabulary.token_id_by_symbol.size());
    vocabulary.token_id_by_symbol.emplace(extra_symbol, next_token_id);
  }
  vocabulary.merge_rules = merge_rules;
  return vocabulary;
}

// JSON string escaping for the characters a byte-level symbol can contain.
inline std::string json_quoted(const std::string& symbol) {
  std::string quoted = "\"";
  for (const char symbol_character : symbol) {
    if (symbol_character == '"' || symbol_character == '\\') {
      quoted.push_back('\\');
    }
    quoted.push_back(symbol_character);
  }
  return quoted + "\"";
}

inline void write_text_file(const std::filesystem::path& file_path, const std::string& file_text) {
  std::ofstream output(file_path, std::ios::binary);
  if (!output) {
    throw std::runtime_error("cannot write test file " + file_path.string());
  }
  output << file_text;
}

// Writes the vocabulary as vocab.json and merges.txt in the snapshot's format.
inline void write_test_vocabulary_files(const TestVocabulary& vocabulary, const std::filesystem::path& vocabulary_path,
                                        const std::filesystem::path& merges_path) {
  std::string vocabulary_json = "{";
  for (const auto& [symbol, token_id] : vocabulary.token_id_by_symbol) {
    vocabulary_json += (vocabulary_json.size() > 1 ? ", " : "") + json_quoted(symbol) + ": " + std::to_string(token_id);
  }
  write_text_file(vocabulary_path, vocabulary_json + "}");
  std::string merges_text = "#version: 0.2\n";
  for (const Gpt2MergeRule& merge_rule : vocabulary.merge_rules) {
    merges_text += merge_rule.first + " " + merge_rule.second + "\n";
  }
  write_text_file(merges_path, merges_text);
}

}  // namespace mixbench::testing
