#pragma once

#include <cstdint>
#include <vector>

#include <mlx/mlx.h>

namespace mixbench {

// Synthetic token sequences for the closeness probes (#25, E0.4). Host-side, so construction is a pure
// function of its arguments and tests can check the layout without a model.
struct TokenSequences {
  int sequence_count = 0;
  int sequence_length = 0;
  // Row-major (sequence_count, sequence_length).
  std::vector<std::int32_t> token_ids;
};

// Deterministic uniform draws for one probe, from splitmix64 with a plain remainder (a bias near 1e-14 for a
// 50k vocabulary). std::uniform_int_distribution is not specified bit-for-bit across standard libraries, and a
// seed must name the same sequences on every machine.
class ProbeRandom {
 public:
  explicit ProbeRandom(std::uint64_t seed);
  // Uniform in [0, upper_bound); upper_bound must be positive.
  std::int32_t next_below(std::int32_t upper_bound);

 private:
  std::uint64_t next_word();
  std::uint64_t state_;
};

// Rows [first_row, first_row + row_count) as an int32 (row_count, sequence_length) array.
mlx::core::array token_rows(const TokenSequences& sequences, int first_row, int row_count,
                            mlx::core::StreamOrDevice stream = {});

// Fixes the seed a probe uses for one (probe, setting) pair, so changing the length list of a run never
// changes the sequences of a length it keeps.
std::uint64_t probe_seed(int suite_seed, int probe_id, int setting);

}  // namespace mixbench
