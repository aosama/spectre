#pragma once

#include <cstddef>
#include <map>
#include <ostream>
#include <string>
#include <vector>

#include "mixbench/experiment_config.hpp"
#include "mixbench/token_block_writer.hpp"

namespace mixbench {

// WikiText (-2 or -103, by config) -> GPT-2 token blocks, the C++ replacement for
// tools/datasets/export_wikitext2_tokens.py (Issue #5, T6.2; WikiText-103 since
// Issue #26, hence the dataset-neutral name). Each step lives in
// its own module: wikitext2_reader (Parquet rows and the "\n" join),
// gpt2_tokenizer (BPE), token_block_writer (blocks and the safetensors file)
// and sha256_digest (the corpus pin). This file only sequences them.

struct TokenizedSplit {
  std::size_t row_count = 0;
  std::size_t text_byte_count = 0;
  std::size_t token_count = 0;   // before the partial tail is dropped
  TokenBlockSplit blocks;
  std::string sha256_hex;        // of blocks.token_ids as little-endian int32
};

// Reads, tokenizes and cuts train, validation and test, in that order, printing
// percent, elapsed and ETA to `progress_output` at least every five seconds.
// Writes nothing. Throws what the reader and tokenizer throw.
std::vector<TokenizedSplit> tokenize_wikitext_splits(const WikiTextTokenizeConfig& tokenize_config,
                                                      std::ostream& progress_output);

// Throws std::runtime_error naming the split, its digest and the pinned digest
// for the first pinned split that differs. Splits without a pin pass.
void require_pinned_digests(const std::vector<TokenizedSplit>& splits,
                            const std::map<std::string, std::string>& expected_sha256_by_split);

// mixbench_tokenize's whole job: tokenize, check the pins, write the file that
// `data.tokens_path` names, and print one summary line per split.
void run_wikitext_tokenization(const ExperimentConfig& experiment, std::ostream& output);

}  // namespace mixbench
