#include "mixbench/next_token_sampler.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

namespace {

mixbench::SamplingConfig top_k_sampling(int top_k, double temperature) {
  mixbench::SamplingConfig sampling;
  sampling.strategy = mixbench::SamplingStrategy::TopK;
  sampling.top_k = top_k;
  sampling.temperature = temperature;
  return sampling;
}

std::vector<float> random_logit_row(std::size_t vocabulary_size, unsigned seed) {
  std::mt19937 random_engine(seed);
  std::normal_distribution<float> logit_spread(0.0f, 3.0f);
  std::vector<float> logits(vocabulary_size);
  for (float& logit : logits) {
    logit = logit_spread(random_engine);
  }
  return logits;
}

std::vector<std::int32_t> draw_tokens(mixbench::NextTokenSampler& sampler, const std::vector<float>& logits,
                                      int draw_count) {
  std::vector<std::int32_t> drawn_tokens;
  for (int draw_index = 0; draw_index < draw_count; ++draw_index) {
    drawn_tokens.push_back(sampler.choose_next_token(logits));
  }
  return drawn_tokens;
}

}  // namespace

TEST(NextTokenSampler, should_pick_the_largest_logit_greedily) {
  mixbench::NextTokenSampler sampler(mixbench::SamplingConfig{}, 7);
  EXPECT_EQ(sampler.choose_next_token(std::vector<float>{0.1f, 2.5f, -1.0f, 2.4f}), 1);
}

TEST(NextTokenSampler, should_break_a_greedy_tie_toward_the_lower_token_id) {
  EXPECT_EQ(mixbench::most_likely_token(std::vector<float>{1.0f, 3.0f, 3.0f, 3.0f}), 1);
  EXPECT_EQ(mixbench::most_likely_token(std::vector<float>{5.0f}), 0) << "a one-token vocabulary";
}

TEST(NextTokenSampler, should_be_deterministic_when_greedy_whatever_the_seed) {
  const std::vector<float> logits = random_logit_row(500, 3);
  mixbench::NextTokenSampler first_sampler(mixbench::SamplingConfig{}, 1);
  mixbench::NextTokenSampler second_sampler(mixbench::SamplingConfig{}, 99);
  EXPECT_EQ(draw_tokens(first_sampler, logits, 20), draw_tokens(second_sampler, logits, 20));
}

TEST(NextTokenSampler, should_equal_greedy_when_top_k_is_one) {
  mixbench::NextTokenSampler top_one_sampler(top_k_sampling(1, 1.5), 11);
  for (unsigned row_seed = 0; row_seed < 50; ++row_seed) {
    const std::vector<float> logits = random_logit_row(300, row_seed);
    EXPECT_EQ(top_one_sampler.choose_next_token(logits), mixbench::most_likely_token(logits)) << "row " << row_seed;
  }
  EXPECT_EQ(top_one_sampler.choose_next_token(std::vector<float>{2.0f, 2.0f, 1.0f}), 0)
      << "k = 1 breaks ties exactly as greedy does";
}

TEST(NextTokenSampler, should_reproduce_top_k_draws_from_the_same_seed) {
  const std::vector<float> logits = random_logit_row(200, 5);
  mixbench::NextTokenSampler first_sampler(top_k_sampling(20, 1.0), 42);
  mixbench::NextTokenSampler second_sampler(top_k_sampling(20, 1.0), 42);
  mixbench::NextTokenSampler other_seed_sampler(top_k_sampling(20, 1.0), 43);
  const std::vector<std::int32_t> first_draws = draw_tokens(first_sampler, logits, 100);
  EXPECT_EQ(first_draws, draw_tokens(second_sampler, logits, 100));
  EXPECT_NE(first_draws, draw_tokens(other_seed_sampler, logits, 100));
}

TEST(NextTokenSampler, should_draw_only_from_the_k_most_likely_tokens) {
  const std::vector<float> logits = {0.0f, 5.0f, 1.0f, 4.0f, 3.0f, -2.0f, 4.5f};
  mixbench::NextTokenSampler sampler(top_k_sampling(3, 10.0), 3);
  const std::vector<std::int32_t> draws = draw_tokens(sampler, logits, 2000);
  EXPECT_EQ(std::set<std::int32_t>(draws.begin(), draws.end()), (std::set<std::int32_t>{1, 3, 6})) << "a high temperature flattens, but never widens k";
}

TEST(NextTokenSampler, should_follow_the_softmax_of_logits_over_temperature) {
  // exp(ln 3 / 1) : exp(0) = 3 : 1, so token 1 should take about 75% of the draws.
  const std::vector<float> logits = {0.0f, static_cast<float>(std::log(3.0))};
  mixbench::NextTokenSampler sampler(top_k_sampling(2, 1.0), 9);
  const std::vector<std::int32_t> draws = draw_tokens(sampler, logits, 20000);
  const double token_one_share =
      static_cast<double>(std::count(draws.begin(), draws.end(), 1)) / static_cast<double>(draws.size());
  EXPECT_NEAR(token_one_share, 0.75, 0.015);
}

TEST(NextTokenSampler, should_sample_the_whole_vocabulary_when_k_exceeds_it) {
  mixbench::NextTokenSampler sampler(top_k_sampling(50, 100.0), 4);
  const std::vector<std::int32_t> draws = draw_tokens(sampler, std::vector<float>{0.0f, 0.0f, 0.0f}, 300);
  EXPECT_EQ(std::set<std::int32_t>(draws.begin(), draws.end()), (std::set<std::int32_t>{0, 1, 2}));
}

TEST(NextTokenSampler, should_reject_empty_or_non_finite_logits) {
  mixbench::NextTokenSampler greedy_sampler(mixbench::SamplingConfig{}, 1);
  mixbench::NextTokenSampler top_k_sampler(top_k_sampling(2, 1.0), 1);
  const std::vector<float> nan_logits = {0.0f, std::numeric_limits<float>::quiet_NaN()};
  EXPECT_THROW(greedy_sampler.choose_next_token(std::vector<float>{}), std::invalid_argument);
  EXPECT_THROW(greedy_sampler.choose_next_token(nan_logits), std::invalid_argument);
  EXPECT_THROW(top_k_sampler.choose_next_token(nan_logits), std::invalid_argument);
  EXPECT_THROW(top_k_sampler.choose_next_token(std::vector<float>{std::numeric_limits<float>::infinity()}),
               std::invalid_argument);
}

TEST(NextTokenSampler, should_reject_a_top_k_setting_that_cannot_sample) {
  EXPECT_THROW(mixbench::NextTokenSampler(top_k_sampling(0, 1.0), 1), std::invalid_argument);
  EXPECT_THROW(mixbench::NextTokenSampler(top_k_sampling(5, 0.0), 1), std::invalid_argument);
}

TEST(NextTokenSampler, should_give_each_prompt_its_own_stable_seed) {
  EXPECT_EQ(mixbench::sampling_seed_for_prompt(1, 0), mixbench::sampling_seed_for_prompt(1, 0));
  EXPECT_NE(mixbench::sampling_seed_for_prompt(1, 0), mixbench::sampling_seed_for_prompt(1, 1));
  EXPECT_NE(mixbench::sampling_seed_for_prompt(1, 0), mixbench::sampling_seed_for_prompt(2, 0));
}
