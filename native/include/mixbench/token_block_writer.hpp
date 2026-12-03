#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace mixbench {

// One split's token stream cut into non-overlapping blocks (Issue #5, T6.2),
// row-major: block b holds token_ids[b * block_length, (b + 1) * block_length).
struct TokenBlockSplit {
  std::string split_name;
  int block_count = 0;
  int block_length = 0;
  std::vector<std::int32_t> token_ids;
};

// Keeps floor(stream / block_length) whole blocks and drops the partial tail,
// which has no full 1024-token context to train on (same rule as data.py).
// Throws std::invalid_argument when block_length is not positive.
TokenBlockSplit cut_token_blocks(const std::string& split_name, const std::vector<std::int32_t>& token_stream,
                                 int block_length);

// Writes the int32 safetensors file that load_token_blocks (token_blocks.hpp)
// reads and the Python exporter wrote: tensors `train`, `validation` and `test`,
// each (block_count, block_length). Creates missing parent folders.
// Throws std::invalid_argument unless the splits are exactly those three names
// with one shared positive block length, and std::runtime_error naming the path
// when the file cannot be written.
void write_token_block_file(const std::filesystem::path& output_path, const std::vector<TokenBlockSplit>& splits);

}  // namespace mixbench
