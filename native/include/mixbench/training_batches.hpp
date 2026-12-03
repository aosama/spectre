#pragma once

#include <cstdint>
#include <vector>

#include <mlx/mlx.h>

namespace mixbench {

// Which training blocks an optimizer step reads. Shared by the cross-entropy
// trainer and the distillation stages, so both walk the corpus the same way and
// a resumed run rebuilds the order from (seed, epoch) alone.

// The shuffle seed for one epoch, a hash of (seed, epoch). The old rule,
// seed + epoch, made seed 43's epoch 0 the same order as seed 42's epoch 1, so
// two "independent" seeds shared all but one epoch of data order (Issue #26).
// Throws std::invalid_argument for a negative seed or epoch.
std::uint32_t epoch_block_order_seed(int seed, int epoch);

// The same hash for any other per-counter stream, such as the dropout key of
// one distillation step, so a resumed run draws what an uninterrupted one drew.
// Throws std::invalid_argument for a negative seed or counter.
std::uint32_t seed_for_counter(int seed, int counter);

// Whole optimizer steps in one pass over block_count blocks. The tail that does
// not fill an effective batch is skipped. Throws std::invalid_argument when not
// even one effective batch fits.
int steps_in_one_epoch(int block_count, int micro_batch, int accumulation_steps);

struct BatchSelection {
  int micro_batch = 0;
  int accumulation_steps = 0;
  int seed = 0;
};

// The accumulation_steps micro-batches, each (micro_batch, block_length), of
// the optimizer step numbered completed_steps (0 for the first step of the run).
std::vector<mlx::core::array> micro_batches_for_step(const mlx::core::array& train_blocks, int completed_steps,
                                                     int epoch_step_count, const BatchSelection& selection,
                                                     mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
