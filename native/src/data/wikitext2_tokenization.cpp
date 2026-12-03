#include "mixbench/wikitext2_tokenization.hpp"

#include <array>
#include <stdexcept>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "mixbench/gpt2_tokenizer.hpp"
#include "mixbench/progress_reporter.hpp"
#include "mixbench/sha256_digest.hpp"
#include "mixbench/wikitext2_reader.hpp"

namespace mixbench {

namespace {

struct SplitSource {
  std::string split_name;
  std::vector<std::string> parquet_shard_paths;  // read in order, rows concatenated
};

struct SplitText {
  std::string split_name;
  std::size_t row_count = 0;
  std::string joined_text;
};

// Progress is measured in text bytes across all three splits, because BPE time
// tracks bytes and train is ten times the size of the other two.
class CorpusProgressObserver : public EncodeProgressObserver {
 public:
  CorpusProgressObserver(ProgressReporter& reporter, std::size_t corpus_byte_count)
      : reporter_(reporter), corpus_byte_count_(corpus_byte_count) {}

  void begin_split(const std::string& split_name, std::size_t bytes_before_split) {
    split_name_ = split_name;
    bytes_before_split_ = bytes_before_split;
    on_text_bytes_encoded(0, 0);
  }

  void on_text_bytes_encoded(std::size_t encoded_byte_count, std::size_t /*total_byte_count*/) override {
    const double fraction_complete =
        corpus_byte_count_ == 0 ? 1.0
                                : static_cast<double>(bytes_before_split_ + encoded_byte_count) /
                                      static_cast<double>(corpus_byte_count_);
    reporter_.update(fraction_complete, "tokenizing " + split_name_);
  }

 private:
  ProgressReporter& reporter_;
  std::size_t corpus_byte_count_;
  std::string split_name_;
  std::size_t bytes_before_split_ = 0;
};

std::array<SplitSource, 3> split_sources(const WikiText2TokenizeConfig& tokenize_config) {
  return {SplitSource{"train", tokenize_config.train_parquet_paths},
          SplitSource{"validation", {tokenize_config.validation_parquet_path}},
          SplitSource{"test", {tokenize_config.test_parquet_path}}};
}

// Shard rows are concatenated before the join, so a split cut into shards joins
// exactly as the one table the Hugging Face loader builds from them.
std::vector<std::string> read_split_rows(const SplitSource& source, ProgressReporter& reporter) {
  std::vector<std::string> rows;
  for (std::size_t shard_index = 0; shard_index < source.parquet_shard_paths.size(); ++shard_index) {
    reporter.update(0.0, "reading " + source.split_name + " parquet " + std::to_string(shard_index + 1) + "/" +
                             std::to_string(source.parquet_shard_paths.size()));
    std::vector<std::string> shard_rows = read_wikitext2_rows(source.parquet_shard_paths[shard_index]);
    rows.insert(rows.end(), std::make_move_iterator(shard_rows.begin()), std::make_move_iterator(shard_rows.end()));
  }
  return rows;
}

std::vector<SplitText> read_split_texts(const WikiText2TokenizeConfig& tokenize_config, ProgressReporter& reporter) {
  std::vector<SplitText> split_texts;
  for (const SplitSource& source : split_sources(tokenize_config)) {
    const std::vector<std::string> rows = read_split_rows(source, reporter);
    split_texts.push_back(SplitText{source.split_name, rows.size(), join_wikitext2_rows(rows)});
  }
  return split_texts;
}

}  // namespace

std::vector<TokenizedSplit> tokenize_wikitext2_splits(const WikiText2TokenizeConfig& tokenize_config,
                                                      std::ostream& progress_output) {
  ProgressReporter reporter("tokenize-wikitext2", progress_output);
  reporter.update(0.0, "loading GPT-2 vocabulary and merges");
  Gpt2Tokenizer tokenizer = Gpt2Tokenizer::from_files(tokenize_config.vocabulary_path, tokenize_config.merges_path);
  const std::vector<SplitText> split_texts = read_split_texts(tokenize_config, reporter);
  std::size_t corpus_byte_count = 0;
  for (const SplitText& split_text : split_texts) {
    corpus_byte_count += split_text.joined_text.size();
  }
  CorpusProgressObserver progress_observer(reporter, corpus_byte_count);
  std::vector<TokenizedSplit> tokenized_splits;
  std::size_t bytes_before_split = 0;
  for (const SplitText& split_text : split_texts) {
    progress_observer.begin_split(split_text.split_name, bytes_before_split);
    const std::vector<std::int32_t> token_stream = tokenizer.encode(split_text.joined_text, &progress_observer);
    TokenizedSplit tokenized;
    tokenized.row_count = split_text.row_count;
    tokenized.text_byte_count = split_text.joined_text.size();
    tokenized.token_count = token_stream.size();
    tokenized.blocks = cut_token_blocks(split_text.split_name, token_stream, tokenize_config.block_length);
    tokenized.sha256_hex = sha256_hex_of_int32_values(tokenized.blocks.token_ids);
    tokenized_splits.push_back(std::move(tokenized));
    bytes_before_split += split_text.joined_text.size();
  }
  return tokenized_splits;
}

void require_pinned_digests(const std::vector<TokenizedSplit>& splits,
                            const std::map<std::string, std::string>& expected_sha256_by_split) {
  for (const TokenizedSplit& split : splits) {
    const auto pinned = expected_sha256_by_split.find(split.blocks.split_name);
    if (pinned != expected_sha256_by_split.end() && pinned->second != split.sha256_hex) {
      throw std::runtime_error(split.blocks.split_name + " token blocks have SHA-256 " + split.sha256_hex +
                               " but the config pins " + pinned->second +
                               "; the tokenizer, the join rule or the input files changed. Nothing was written.");
    }
  }
}

void run_wikitext2_tokenization(const ExperimentConfig& experiment, std::ostream& output) {
  const WikiText2TokenizeConfig& tokenize_config = require_tokenize(experiment);
  const TokenDataConfig& token_data = require_token_data(experiment);
  const std::vector<TokenizedSplit> tokenized_splits = tokenize_wikitext2_splits(tokenize_config, output);
  require_pinned_digests(tokenized_splits, tokenize_config.expected_sha256_by_split);
  std::vector<TokenBlockSplit> block_splits;
  for (const TokenizedSplit& split : tokenized_splits) {
    block_splits.push_back(split.blocks);
    write_progress_line(output, split.blocks.split_name + ": " + std::to_string(split.row_count) + " rows, " +
                                    std::to_string(split.text_byte_count) + " bytes, " +
                                    std::to_string(split.token_count) + " tokens, " +
                                    std::to_string(split.blocks.block_count) + " blocks of " +
                                    std::to_string(split.blocks.block_length) + ", sha256 " + split.sha256_hex);
  }
  write_token_block_file(token_data.tokens_path, block_splits);
  write_progress_line(output, "wrote " + token_data.tokens_path);
}

}  // namespace mixbench
