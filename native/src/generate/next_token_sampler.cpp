#include "mixbench/next_token_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace mixbench {

namespace {

constexpr std::uint64_t kSplitmixIncrement = 0x9E3779B97F4A7C15ULL;

std::uint64_t splitmix64_finalize(std::uint64_t mixed_word) {
  mixed_word = (mixed_word ^ (mixed_word >> 30)) * 0xBF58476D1CE4E5B9ULL;
  mixed_word = (mixed_word ^ (mixed_word >> 27)) * 0x94D049BB133111EBULL;
  return mixed_word ^ (mixed_word >> 31);
}

void require_finite_logits(std::span<const float> next_token_logits) {
  if (next_token_logits.empty()) {
    throw std::invalid_argument("cannot sample from an empty logit row");
  }
  for (const float logit : next_token_logits) {
    if (!std::isfinite(logit)) {
      throw std::invalid_argument("next-token logits are not finite; the model produced NaN or infinity");
    }
  }
}

// Orders candidate token ids by logit, highest first, lower id first on a tie. A named comparator rather
// than a lambda, per the repo's rule on closures.
struct HigherLogitFirst {
  std::span<const float> next_token_logits;
  bool operator()(std::int32_t left_token_id, std::int32_t right_token_id) const {
    const float left_logit = next_token_logits[static_cast<std::size_t>(left_token_id)];
    const float right_logit = next_token_logits[static_cast<std::size_t>(right_token_id)];
    return left_logit > right_logit || (left_logit == right_logit && left_token_id < right_token_id);
  }
};

}  // namespace

std::int32_t most_likely_token(std::span<const float> next_token_logits) {
  require_finite_logits(next_token_logits);
  // max_element returns the first of equal maxima, which is the documented tie rule.
  const auto largest_logit = std::max_element(next_token_logits.begin(), next_token_logits.end());
  return static_cast<std::int32_t>(largest_logit - next_token_logits.begin());
}

NextTokenSampler::NextTokenSampler(const SamplingConfig& sampling, std::uint64_t seed)
    : sampling_(sampling), random_state_(seed) {
  if (sampling_.strategy == SamplingStrategy::TopK && (sampling_.top_k < 1 || !(sampling_.temperature > 0.0))) {
    throw std::invalid_argument("top_k sampling needs top_k >= 1 and a positive temperature");
  }
}

std::int32_t NextTokenSampler::choose_next_token(std::span<const float> next_token_logits) {
  if (sampling_.strategy == SamplingStrategy::Greedy) {
    return most_likely_token(next_token_logits);
  }
  return choose_from_top_k(next_token_logits);
}

std::int32_t NextTokenSampler::choose_from_top_k(std::span<const float> next_token_logits) {
  require_finite_logits(next_token_logits);
  std::vector<std::int32_t> candidate_token_ids(next_token_logits.size());
  std::iota(candidate_token_ids.begin(), candidate_token_ids.end(), 0);
  const std::size_t candidate_count = std::min(candidate_token_ids.size(), static_cast<std::size_t>(sampling_.top_k));
  std::partial_sort(candidate_token_ids.begin(), candidate_token_ids.begin() + static_cast<long>(candidate_count),
                    candidate_token_ids.end(), HigherLogitFirst{next_token_logits});
  // Weights relative to the top logit, in double, so exp never overflows and a low temperature does not
  // round every other candidate's weight to zero before it has to.
  const double top_logit = next_token_logits[static_cast<std::size_t>(candidate_token_ids.front())];
  std::vector<double> candidate_weights(candidate_count);
  double weight_sum = 0.0;
  for (std::size_t rank = 0; rank < candidate_count; ++rank) {
    const double logit = next_token_logits[static_cast<std::size_t>(candidate_token_ids[rank])];
    candidate_weights[rank] = std::exp((logit - top_logit) / sampling_.temperature);
    weight_sum += candidate_weights[rank];
  }
  const double drawn_mass = next_unit_interval() * weight_sum;
  double cumulative_weight = 0.0;
  for (std::size_t rank = 0; rank < candidate_count; ++rank) {
    cumulative_weight += candidate_weights[rank];
    if (drawn_mass < cumulative_weight) {
      return candidate_token_ids[rank];
    }
  }
  // Rounding can leave the drawn mass a hair above the running sum; the last candidate owns that sliver.
  return candidate_token_ids[candidate_count - 1];
}

double NextTokenSampler::next_unit_interval() {
  random_state_ += kSplitmixIncrement;
  const std::uint64_t random_word = splitmix64_finalize(random_state_);
  return static_cast<double>(random_word >> 11) * 0x1.0p-53;
}

std::uint64_t sampling_seed_for_prompt(int run_seed, int prompt_index) {
  const std::uint64_t combined_seed =
      (static_cast<std::uint64_t>(static_cast<std::uint32_t>(run_seed)) << 32) ^ static_cast<std::uint32_t>(prompt_index);
  return splitmix64_finalize(combined_seed + kSplitmixIncrement);
}

}  // namespace mixbench
