#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "mixbench/gpt2_vocabulary_files.hpp"

namespace mixbench {

// Told how far an encode has got, so a long corpus can report progress
// (Issue #5: percent, elapsed and ETA at least every five seconds).
class EncodeProgressObserver {
 public:
  virtual ~EncodeProgressObserver() = default;
  virtual void on_text_bytes_encoded(std::size_t encoded_byte_count, std::size_t total_byte_count) = 0;
};

// GPT-2 byte-level BPE (Issue #5, T6.2), reproducing Hugging Face's fast
// `AutoTokenizer.from_pretrained("gpt2")` on plain text: no normalizer, no
// prefix space, no BOS or EOS. The literal special token "<|endoftext|>" is
// split out first and encoded as its own id, as the fast tokenizer does.
// Each pre-token's bytes become GPT-2 byte symbols, and the lowest-ranked
// adjacent pair is merged (leftmost first on ties) until no merge applies.
class Gpt2Tokenizer {
 public:
  // Throws std::invalid_argument when a byte symbol, a merge's two symbols, or
  // a merge's result is missing from the vocabulary.
  Gpt2Tokenizer(const Gpt2TokenIdBySymbol& token_id_by_symbol, const std::vector<Gpt2MergeRule>& merge_rules);

  // Reads vocab.json and merges.txt (see gpt2_vocabulary_files.hpp for errors).
  static Gpt2Tokenizer from_files(const std::filesystem::path& vocabulary_path,
                                  const std::filesystem::path& merges_path);

  // Throws std::invalid_argument on invalid UTF-8.
  std::vector<std::int32_t> encode(std::string_view utf8_text, EncodeProgressObserver* progress_observer = nullptr);

  std::size_t vocabulary_size() const;

 private:
  struct MergeOutcome {
    int rank;
    std::int32_t merged_token_id;
  };
  // Transparent hashing lets the pre-token cache be probed with a string_view,
  // so a cache hit (almost every word after the first pages) allocates nothing.
  struct PretokenHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view pretoken) const;
  };

  void encode_ordinary_text(std::string_view utf8_text, std::size_t text_offset, std::size_t total_byte_count,
                            EncodeProgressObserver* progress_observer, std::vector<std::int32_t>& token_ids);
  const std::vector<std::int32_t>& pretoken_token_ids(std::string_view pretoken);
  std::vector<std::int32_t> apply_merges(std::string_view pretoken) const;
  std::optional<MergeOutcome> find_merge(std::int32_t left_token_id, std::int32_t right_token_id) const;

  std::size_t vocabulary_size_ = 0;
  std::array<std::int32_t, 256> token_id_by_byte_{};
  std::unordered_map<std::uint64_t, MergeOutcome> merge_by_token_pair_;
  std::optional<std::int32_t> end_of_text_token_id_;
  std::unordered_map<std::string, std::vector<std::int32_t>, PretokenHash, std::equal_to<>> token_ids_by_pretoken_;
};

}  // namespace mixbench
