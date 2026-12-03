#pragma once

#include <cstdint>
#include <vector>

#include <mlx/mlx.h>

namespace mixbench {

// Which training blocks an optimizer step reads. Shared by the cross-entropy
// trainer and the distillation stages, so both walk the corpus the same way and
// a resumed run rebuilds the order from (seed, epoch) alone.

// What a derived seed is for. Each purpose is a domain tag mixed into the hash,
// so the shuffle of epoch e and the dropout key of global step e are unrelated
// draws even though both come from the same (seed, counter) pair. The values
// are part of every run's reproducibility: changing one changes that stream.
enum class SeedPurpose : std::uint64_t {
  EpochBlockOrder = 0x0b10c0de5eed0001ULL,
  StepDropout = 0xd0d0de5eed000002ULL,
};

// A hash of (purpose, seed, counter) for one per-counter random stream, so a
// resumed run draws what an uninterrupted one drew. Throws
// std::invalid_argument for a negative seed or counter.
std::uint32_t seed_for_counter(SeedPurpose purpose, int seed, int counter);

// The shuffle seed for one epoch. The old rule, seed + epoch, made seed 43's
// epoch 0 the same order as seed 42's epoch 1, so two "independent" seeds
// shared all but one epoch of data order (Issue #26).
std::uint32_t epoch_block_order_seed(int seed, int epoch);

// The dropout key of one global optimizer step (the distillation runner reseeds
// MLX's global key with it before every step).
std::uint32_t step_dropout_seed(int seed, int completed_steps);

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
// Throws std::invalid_argument when the counts do not describe train_blocks:
// a non-positive epoch_step_count, micro_batch or accumulation_steps, a
// negative completed_steps, or an epoch_step_count other than
// steps_in_one_epoch of the split, which would read past its end or skip blocks.
std::vector<mlx::core::array> micro_batches_for_step(const mlx::core::array& train_blocks, int completed_steps,
                                                     int epoch_step_count, const BatchSelection& selection,
                                                     mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
