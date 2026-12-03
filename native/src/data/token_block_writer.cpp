#include "mixbench/token_block_writer.hpp"

#include <array>
#include <set>
#include <stdexcept>

#include <mlx/mlx.h>

#include "mixbench/parameter_io.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

constexpr std::array<const char*, 3> kSplitNames = {"train", "validation", "test"};

void validate_split_set(const std::vector<TokenBlockSplit>& splits) {
  std::set<std::string> split_names;
  for (const TokenBlockSplit& split : splits) {
    split_names.insert(split.split_name);
    if (split.block_length <= 0 || split.block_length != splits.front().block_length) {
      throw std::invalid_argument("every split needs the same positive block length; " + split.split_name +
                                  " has " + std::to_string(split.block_length));
    }
    const auto expected_token_count =
        static_cast<std::size_t>(split.block_count) * static_cast<std::size_t>(split.block_length);
    if (split.block_count < 0 || split.token_ids.size() != expected_token_count) {
      throw std::invalid_argument(split.split_name + " holds " + std::to_string(split.token_ids.size()) +
                                  " tokens, not block_count x block_length");
    }
  }
  const std::set<std::string> required_names(kSplitNames.begin(), kSplitNames.end());
  if (splits.size() != kSplitNames.size() || split_names != required_names) {
    throw std::invalid_argument("a token block file needs exactly the splits train, validation and test");
  }
}

}  // namespace

TokenBlockSplit cut_token_blocks(const std::string& split_name, const std::vector<std::int32_t>& token_stream,
                                 int block_length) {
  if (block_length <= 0) {
    throw std::invalid_argument("block_length must be positive, got " + std::to_string(block_length));
  }
  const std::size_t block_count = token_stream.size() / static_cast<std::size_t>(block_length);
  const std::size_t kept_token_count = block_count * static_cast<std::size_t>(block_length);
  TokenBlockSplit split;
  split.split_name = split_name;
  split.block_count = static_cast<int>(block_count);
  split.block_length = block_length;
  split.token_ids.assign(token_stream.begin(), token_stream.begin() + static_cast<std::ptrdiff_t>(kept_token_count));
  return split;
}

void write_token_block_file(const std::filesystem::path& output_path, const std::vector<TokenBlockSplit>& splits) {
  validate_split_set(splits);
  NamedParameters tensors_by_split;
  for (const TokenBlockSplit& split : splits) {
    tensors_by_split.emplace(split.split_name,
                             mx::array(split.token_ids.begin(), {split.block_count, split.block_length}, mx::int32));
  }
  if (output_path.has_parent_path()) {
    std::filesystem::create_directories(output_path.parent_path());
  }
  save_named_parameters(output_path, tensors_by_split);
}

}  // namespace mixbench
