#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "mixbench/gpt2_vocabulary_files.hpp"

namespace mixbench {

// The inverse of Gpt2Tokenizer: token ids back to the bytes they stand for. Every vocabulary symbol is
// a run of GPT-2 byte symbols (gpt2_byte_alphabet.hpp), so a token's bytes are its symbol mapped back
// symbol by symbol, and decoding is concatenation. Byte-level BPE loses nothing, so decode(encode(text))
// is `text` byte for byte. "<|endoftext|>" is spelled in printable ASCII, which maps to itself, so it
// decodes to its literal text.
class Gpt2Detokenizer {
 public:
  // Throws std::invalid_argument when a symbol holds a character outside GPT-2's byte alphabet.
  explicit Gpt2Detokenizer(const Gpt2TokenIdBySymbol& token_id_by_symbol);

  static Gpt2Detokenizer from_vocabulary_file(const std::filesystem::path& vocabulary_path);

  // The raw bytes. A token can hold part of a multi-byte character, so a cut-off sequence may end
  // mid-character; pass the bytes through replace_invalid_utf8 before showing them. Throws
  // std::invalid_argument for an id the vocabulary does not define.
  std::string decode_bytes(std::span<const std::int32_t> token_ids) const;

 private:
  // Indexed by id; an id the vocabulary skips holds nullopt.
  std::vector<std::optional<std::string>> bytes_by_token_id_;
};

// Valid UTF-8 for display: each maximal ill-formed subsequence becomes one U+FFFD, the rule Python's
// bytes.decode(errors="replace") follows, which is what Hugging Face's decode shows.
std::string replace_invalid_utf8(std::string_view raw_bytes);

}  // namespace mixbench
