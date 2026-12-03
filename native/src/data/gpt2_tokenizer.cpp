#include "mixbench/gpt2_tokenizer.hpp"

#include <limits>
#include <stdexcept>

#include "mixbench/gpt2_byte_alphabet.hpp"
#include "mixbench/gpt2_pretokenizer.hpp"

namespace mixbench {

namespace {

constexpr std::string_view kEndOfTextToken = "<|endoftext|>";

// A progress call per pre-token would cost more than the BPE cache hits it
// reports on; one per mebibyte is far finer than the five-second heartbeat.
constexpr std::size_t kProgressStrideBytes = 1 << 20;

std::uint64_t token_pair_key(std::int32_t left_token_id, std::int32_t right_token_id) {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left_token_id)) << 32) |
         static_cast<std::uint32_t>(right_token_id);
}

std::int32_t require_symbol(const Gpt2TokenIdBySymbol& token_id_by_symbol, const std::string& symbol,
                            const std::string& context) {
  const auto found = token_id_by_symbol.find(symbol);
  if (found == token_id_by_symbol.end()) {
    throw std::invalid_argument("GPT-2 vocabulary has no symbol '" + symbol + "' (" + context + ")");
  }
  return found->second;
}

}  // namespace

std::size_t Gpt2Tokenizer::PretokenHash::operator()(std::string_view pretoken) const {
  return std::hash<std::string_view>{}(pretoken);
}

Gpt2Tokenizer::Gpt2Tokenizer(const Gpt2TokenIdBySymbol& token_id_by_symbol,
                             const std::vector<Gpt2MergeRule>& merge_rules)
    : vocabulary_size_(token_id_by_symbol.size()) {
  const std::array<std::string, 256> symbol_by_byte = gpt2_byte_symbols();
  for (std::size_t byte_value = 0; byte_value < symbol_by_byte.size(); ++byte_value) {
    token_id_by_byte_[byte_value] =
        require_symbol(token_id_by_symbol, symbol_by_byte[byte_value], "byte " + std::to_string(byte_value));
  }
  // Merges are keyed by token-id pairs rather than symbol strings, so BPE runs
  // on small integer vectors and never concatenates strings to probe a rank.
  for (std::size_t rank = 0; rank < merge_rules.size(); ++rank) {
    const auto& [left_symbol, right_symbol] = merge_rules[rank];
    const std::string context = "merge rule " + std::to_string(rank);
    const std::int32_t left_token_id = require_symbol(token_id_by_symbol, left_symbol, context);
    const std::int32_t right_token_id = require_symbol(token_id_by_symbol, right_symbol, context);
    const std::int32_t merged_token_id = require_symbol(token_id_by_symbol, left_symbol + right_symbol, context);
    // A repeated rule keeps its first, lowest rank, as a rank table built in
    // file order would.
    merge_by_token_pair_.emplace(token_pair_key(left_token_id, right_token_id),
                                 MergeOutcome{static_cast<int>(rank), merged_token_id});
  }
  const auto end_of_text = token_id_by_symbol.find(std::string(kEndOfTextToken));
  if (end_of_text != token_id_by_symbol.end()) {
    end_of_text_token_id_ = end_of_text->second;
  }
}

Gpt2Tokenizer Gpt2Tokenizer::from_files(const std::filesystem::path& vocabulary_path,
                                        const std::filesystem::path& merges_path) {
  return Gpt2Tokenizer(load_gpt2_vocabulary(vocabulary_path), load_gpt2_merges(merges_path));
}

std::size_t Gpt2Tokenizer::vocabulary_size() const {
  return vocabulary_size_;
}

std::vector<std::int32_t> Gpt2Tokenizer::encode(std::string_view utf8_text, EncodeProgressObserver* progress_observer) {
  std::vector<std::int32_t> token_ids;
  // English BPE averages a little over four bytes per token; reserving a
  // quarter avoids most regrowth copies on an 11 MB split.
  token_ids.reserve(utf8_text.size() / 4);
  std::size_t segment_start = 0;
  if (end_of_text_token_id_) {
    std::size_t marker_offset = utf8_text.find(kEndOfTextToken, segment_start);
    while (marker_offset != std::string_view::npos) {
      encode_ordinary_text(utf8_text.substr(segment_start, marker_offset - segment_start), segment_start,
                           utf8_text.size(), progress_observer, token_ids);
      token_ids.push_back(*end_of_text_token_id_);
      segment_start = marker_offset + kEndOfTextToken.size();
      marker_offset = utf8_text.find(kEndOfTextToken, segment_start);
    }
  }
  encode_ordinary_text(utf8_text.substr(segment_start), segment_start, utf8_text.size(), progress_observer,
                       token_ids);
  if (progress_observer != nullptr) {
    progress_observer->on_text_bytes_encoded(utf8_text.size(), utf8_text.size());
  }
  return token_ids;
}

void Gpt2Tokenizer::encode_ordinary_text(std::string_view utf8_text, std::size_t text_offset,
                                         std::size_t total_byte_count, EncodeProgressObserver* progress_observer,
                                         std::vector<std::int32_t>& token_ids) {
  Gpt2PretokenScanner scanner(utf8_text);
  std::string_view pretoken;
  std::size_t next_progress_at = kProgressStrideBytes;
  while (scanner.next(pretoken)) {
    const std::vector<std::int32_t>& pretoken_ids = pretoken_token_ids(pretoken);
    token_ids.insert(token_ids.end(), pretoken_ids.begin(), pretoken_ids.end());
    if (progress_observer != nullptr && scanner.consumed_byte_count() >= next_progress_at) {
      progress_observer->on_text_bytes_encoded(text_offset + scanner.consumed_byte_count(), total_byte_count);
      next_progress_at += kProgressStrideBytes;
    }
  }
}

// WikiText-2 train has about 2.4 M pre-tokens but only tens of thousands of
// distinct ones, so caching each pre-token's ids makes BPE a one-time cost.
const std::vector<std::int32_t>& Gpt2Tokenizer::pretoken_token_ids(std::string_view pretoken) {
  const auto cached = token_ids_by_pretoken_.find(pretoken);
  if (cached != token_ids_by_pretoken_.end()) {
    return cached->second;
  }
  return token_ids_by_pretoken_.emplace(std::string(pretoken), apply_merges(pretoken)).first->second;
}

std::vector<std::int32_t> Gpt2Tokenizer::apply_merges(std::string_view pretoken) const {
  std::vector<std::int32_t> symbol_token_ids;
  symbol_token_ids.reserve(pretoken.size());
  for (const char pretoken_byte : pretoken) {
    symbol_token_ids.push_back(token_id_by_byte_[static_cast<unsigned char>(pretoken_byte)]);
  }
  // A quadratic scan per pre-token: pieces are a few symbols long and the cache
  // runs each distinct piece once, so a priority queue would not pay for itself.
  while (symbol_token_ids.size() >= 2) {
    int best_rank = std::numeric_limits<int>::max();
    std::size_t best_position = 0;
    std::int32_t best_merged_token_id = 0;
    for (std::size_t left_position = 0; left_position + 1 < symbol_token_ids.size(); ++left_position) {
      const std::optional<MergeOutcome> merge =
          find_merge(symbol_token_ids[left_position], symbol_token_ids[left_position + 1]);
      // Strictly lower: on a tie the leftmost pair wins, as in Hugging Face's BPE.
      if (merge && merge->rank < best_rank) {
        best_rank = merge->rank;
        best_position = left_position;
        best_merged_token_id = merge->merged_token_id;
      }
    }
    if (best_rank == std::numeric_limits<int>::max()) {
      break;
    }
    symbol_token_ids[best_position] = best_merged_token_id;
    symbol_token_ids.erase(symbol_token_ids.begin() + static_cast<std::ptrdiff_t>(best_position) + 1);
  }
  return symbol_token_ids;
}

std::optional<Gpt2Tokenizer::MergeOutcome> Gpt2Tokenizer::find_merge(std::int32_t left_token_id,
                                                                      std::int32_t right_token_id) const {
  const auto found = merge_by_token_pair_.find(token_pair_key(left_token_id, right_token_id));
  if (found == merge_by_token_pair_.end()) {
    return std::nullopt;
  }
  return found->second;
}

}  // namespace mixbench
