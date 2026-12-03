#include "mixbench/training_batches.hpp"

#include <stdexcept>
#include <string>

#include "mixbench/token_blocks.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

// SplitMix64's finalizer: every input bit moves about half the output bits, so
// neighbouring (seed, epoch) pairs give unrelated shuffles. Any decent mixer
// would do; this one is short, public domain and has no state.
std::uint64_t mix_bits(std::uint64_t packed_value) {
  packed_value += 0x9e3779b97f4a7c15ULL;
  packed_value = (packed_value ^ (packed_value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  packed_value = (packed_value ^ (packed_value >> 27)) * 0x94d049bb133111ebULL;
  return packed_value ^ (packed_value >> 31);
}

}  // namespace

std::uint32_t epoch_block_order_seed(int seed, int epoch) { return seed_for_counter(seed, epoch); }

std::uint32_t seed_for_counter(int seed, int counter) {
  if (seed < 0 || counter < 0) {
    throw std::invalid_argument("seed and counter must be >= 0, got seed " + std::to_string(seed) + " counter " +
                                std::to_string(counter));
  }
  const std::uint64_t packed_seed_and_counter =
      (static_cast<std::uint64_t>(static_cast<std::uint32_t>(seed)) << 32) | static_cast<std::uint32_t>(counter);
  return static_cast<std::uint32_t>(mix_bits(packed_seed_and_counter) >> 32);
}

int steps_in_one_epoch(int block_count, int micro_batch, int accumulation_steps) {
  const int effective_batch = micro_batch * accumulation_steps;
  if (micro_batch < 1 || accumulation_steps < 1 || block_count < effective_batch) {
    throw std::invalid_argument("the training split has fewer blocks than one effective batch");
  }
  return block_count / effective_batch;
}

std::vector<mx::array> micro_batches_for_step(const mx::array& train_blocks, int completed_steps, int epoch_step_count,
                                              const BatchSelection& selection, mx::StreamOrDevice stream) {
  const int epoch = completed_steps / epoch_step_count;
  const int step_in_epoch = completed_steps % epoch_step_count;
  const std::vector<int> block_order =
      seeded_block_order(train_blocks.shape(0), epoch_block_order_seed(selection.seed, epoch));
  const int effective_batch = selection.micro_batch * selection.accumulation_steps;
  const int first_block = step_in_epoch * effective_batch;
  std::vector<mx::array> micro_batches;
  for (int micro_index = 0; micro_index < selection.accumulation_steps; ++micro_index) {
    std::vector<int> block_indices(static_cast<std::size_t>(selection.micro_batch));
    for (int row_index = 0; row_index < selection.micro_batch; ++row_index) {
      block_indices[static_cast<std::size_t>(row_index)] =
          block_order[static_cast<std::size_t>(first_block + micro_index * selection.micro_batch + row_index)];
    }
    micro_batches.push_back(gather_token_blocks(train_blocks, block_indices, stream));
  }
  return micro_batches;
}

}  // namespace mixbench
