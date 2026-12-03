#pragma once

#include <cstdint>
#include <span>

#include "mixbench/generation_config.hpp"

namespace mixbench {

// The index of the largest logit; the lowest index wins a tie, so greedy decoding is a pure function of
// the logits. Throws std::invalid_argument for empty or non-finite logits.
std::int32_t most_likely_token(std::span<const float> next_token_logits);

// Picks the next token from one position's logits. Runs on the host: one 50257-float row per step is
// nothing next to a forward pass, and a host generator makes a seed name the same draws on every machine
// and device (std::discrete_distribution is not specified bit for bit across standard libraries, and
// MLX's random stream is not promised to stay fixed across releases).
class NextTokenSampler {
 public:
  NextTokenSampler(const SamplingConfig& sampling, std::uint64_t seed);

  // Greedy: most_likely_token. Top-k: the k largest logits (ties to the lower index, so k = 1 is
  // greedy), weighted by exp((logit - max) / temperature), drawn with one uniform number. A k above the
  // vocabulary size samples from the whole vocabulary.
  std::int32_t choose_next_token(std::span<const float> next_token_logits);

 private:
  std::int32_t choose_from_top_k(std::span<const float> next_token_logits);
  // Uniform in [0, 1) with 53 random bits, from splitmix64.
  double next_unit_interval();

  SamplingConfig sampling_;
  std::uint64_t random_state_;
};

// The seed for one prompt. Every model gets the same seed for a prompt, so with equal logits two models
// draw the same tokens and a difference in their text comes from the models, not from the dice; and a
// prompt's draws do not depend on how many prompts come before it.
std::uint64_t sampling_seed_for_prompt(int run_seed, int prompt_index);

}  // namespace mixbench
