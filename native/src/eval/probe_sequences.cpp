#include "mixbench/probe_sequences.hpp"

#include <stdexcept>

namespace mx = mlx::core;

namespace mixbench {

namespace {

constexpr std::uint64_t kSplitMixIncrement = 0x9E3779B97F4A7C15ULL;
constexpr std::uint64_t kSplitMixFirstMultiplier = 0xBF58476D1CE4E5B9ULL;
constexpr std::uint64_t kSplitMixSecondMultiplier = 0x94D049BB133111EBULL;
// Large odd constants keep (probe, setting) pairs from colliding for any realistic setting range.
constexpr std::uint64_t kProbeIdStride = 0x100000001B3ULL;
constexpr std::uint64_t kSettingStride = 1000003ULL;

}  // namespace

ProbeRandom::ProbeRandom(std::uint64_t seed) : state_(seed) {}

std::uint64_t ProbeRandom::next_word() {
  state_ += kSplitMixIncrement;
  std::uint64_t mixed = state_;
  mixed = (mixed ^ (mixed >> 30U)) * kSplitMixFirstMultiplier;
  mixed = (mixed ^ (mixed >> 27U)) * kSplitMixSecondMultiplier;
  return mixed ^ (mixed >> 31U);
}

std::int32_t ProbeRandom::next_below(std::int32_t upper_bound) {
  if (upper_bound < 1) {
    throw std::invalid_argument("a random draw needs a positive upper bound");
  }
  return static_cast<std::int32_t>(next_word() % static_cast<std::uint64_t>(upper_bound));
}

mx::array token_rows(const TokenSequences& sequences, int first_row, int row_count, mx::StreamOrDevice stream) {
  if (first_row < 0 || row_count < 1 || first_row + row_count > sequences.sequence_count) {
    throw std::invalid_argument("token_rows asks for rows outside the sequences");
  }
  const std::size_t first_entry = static_cast<std::size_t>(first_row) * sequences.sequence_length;
  // The host vector is copied into the array here, so the sequences can be dropped afterwards.
  const mx::array rows(sequences.token_ids.begin() + static_cast<std::ptrdiff_t>(first_entry),
                       {row_count, sequences.sequence_length}, mx::int32);
  return mx::copy(rows, stream);
}

std::uint64_t probe_seed(int suite_seed, int probe_id, int setting) {
  return static_cast<std::uint64_t>(suite_seed) + kProbeIdStride * static_cast<std::uint64_t>(probe_id) +
         kSettingStride * static_cast<std::uint64_t>(setting);
}

}  // namespace mixbench
