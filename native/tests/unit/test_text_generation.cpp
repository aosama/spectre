#include "mixbench/text_generation.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"
#include "tiny_probe_model.hpp"

namespace {

using mixbench::testing::DeviceTest;
namespace mx = mlx::core;

mixbench::SamplingConfig top_k_sampling(int top_k, double temperature) {
  mixbench::SamplingConfig sampling;
  sampling.strategy = mixbench::SamplingStrategy::TopK;
  sampling.top_k = top_k;
  sampling.temperature = temperature;
  return sampling;
}

class CountingObserver : public mixbench::GenerationProgressObserver {
 public:
  void on_token_generated() override { ++generated_token_count; }
  int generated_token_count = 0;
};

mixbench::GeneratedContinuation generate_with(const mixbench::testing::TinyProbeModel& model,
                                              const std::vector<std::int32_t>& prompt_token_ids, int max_new_tokens,
                                              const mixbench::SamplingConfig& sampling, std::uint64_t seed,
                                              const mx::Device& device) {
  mixbench::NextTokenSampler sampler(sampling, seed);
  return mixbench::generate_continuation(model.spec, model.parameters, prompt_token_ids, max_new_tokens, sampler,
                                         nullptr, device);
}

class TextGeneration : public DeviceTest {};

}  // namespace

TEST_P(TextGeneration, should_stop_after_max_new_tokens) {
  const auto model = mixbench::testing::make_tiny_probe_model(3, GetParam());
  CountingObserver observer;
  mixbench::NextTokenSampler sampler(mixbench::SamplingConfig{}, 1);
  const mixbench::GeneratedContinuation continuation =
      mixbench::generate_continuation(model.spec, model.parameters, {4, 9}, 3, sampler, &observer, GetParam());
  EXPECT_EQ(continuation.token_ids.size(), 3U);
  EXPECT_EQ(continuation.stop_reason, mixbench::GenerationStopReason::MaxNewTokens);
  EXPECT_EQ(observer.generated_token_count, 3) << "the observer hears every token once";
}

TEST_P(TextGeneration, should_stop_when_prompt_and_continuation_fill_the_context) {
  const auto model = mixbench::testing::make_tiny_probe_model(3, GetParam());
  ASSERT_EQ(model.spec.architecture.context_length, 8);
  const mixbench::GeneratedContinuation continuation =
      generate_with(model, {4, 9}, 100, mixbench::SamplingConfig{}, 1, GetParam());
  EXPECT_EQ(continuation.token_ids.size(), 6U) << "8 positions minus a 2-token prompt";
  EXPECT_EQ(continuation.stop_reason, mixbench::GenerationStopReason::ContextFull);
}

TEST_P(TextGeneration, should_generate_nothing_for_a_prompt_that_already_fills_the_context) {
  const auto model = mixbench::testing::make_tiny_probe_model(3, GetParam());
  const mixbench::GeneratedContinuation continuation =
      generate_with(model, {1, 2, 3, 4, 5, 6, 7, 8}, 5, mixbench::SamplingConfig{}, 1, GetParam());
  EXPECT_TRUE(continuation.token_ids.empty());
  EXPECT_EQ(continuation.stop_reason, mixbench::GenerationStopReason::ContextFull);
}

TEST_P(TextGeneration, should_reject_prompts_and_budgets_it_cannot_continue) {
  const auto model = mixbench::testing::make_tiny_probe_model(3, GetParam());
  const mixbench::SamplingConfig greedy;
  EXPECT_THROW(generate_with(model, {}, 3, greedy, 1, GetParam()), std::invalid_argument);
  EXPECT_THROW(generate_with(model, {1, 2, 3, 4, 5, 6, 7, 8, 9}, 3, greedy, 1, GetParam()), std::invalid_argument)
      << "a prompt longer than the position table";
  EXPECT_THROW(generate_with(model, {1}, 0, greedy, 1, GetParam()), std::invalid_argument);
}

TEST_P(TextGeneration, should_take_the_argmax_of_a_fresh_full_forward_at_every_greedy_step) {
  const auto model = mixbench::testing::make_tiny_probe_model(5, GetParam());
  const std::vector<std::int32_t> prompt_token_ids = {2, 11, 7};
  const mixbench::GeneratedContinuation continuation =
      generate_with(model, prompt_token_ids, 4, mixbench::SamplingConfig{}, 1, GetParam());
  std::vector<std::int32_t> context_token_ids = prompt_token_ids;
  for (const std::int32_t generated_token_id : continuation.token_ids) {
    const int context_length = static_cast<int>(context_token_ids.size());
    const mx::array logits = mixbench::gpt2_logits(
        model.spec, model.parameters, mx::array(context_token_ids.begin(), {1, context_length}, mx::int32),
        mixbench::Gpt2ForwardOptions{}, GetParam());
    const std::vector<float> all_logits = mixbench::testing::to_host_floats(logits);
    const std::vector<float> last_row(all_logits.end() - model.spec.architecture.vocabulary_size, all_logits.end());
    EXPECT_EQ(generated_token_id, mixbench::most_likely_token(last_row)) << "at context length " << context_length;
    context_token_ids.push_back(generated_token_id);
  }
}

TEST_P(TextGeneration, should_repeat_greedy_output_exactly) {
  const auto model = mixbench::testing::make_tiny_probe_model(5, GetParam());
  const auto first = generate_with(model, {3, 1}, 5, mixbench::SamplingConfig{}, 1, GetParam());
  const auto second = generate_with(model, {3, 1}, 5, mixbench::SamplingConfig{}, 2, GetParam());
  EXPECT_EQ(first.token_ids, second.token_ids);
}

TEST_P(TextGeneration, should_match_greedy_with_top_k_of_one) {
  const auto model = mixbench::testing::make_tiny_probe_model(5, GetParam());
  const auto greedy = generate_with(model, {3, 1}, 5, mixbench::SamplingConfig{}, 1, GetParam());
  const auto top_one = generate_with(model, {3, 1}, 5, top_k_sampling(1, 0.7), 1234, GetParam());
  EXPECT_EQ(greedy.token_ids, top_one.token_ids);
}

TEST_P(TextGeneration, should_reproduce_top_k_sampling_from_the_same_seed) {
  const auto model = mixbench::testing::make_tiny_probe_model(5, GetParam());
  const auto first = generate_with(model, {3, 1}, 6, top_k_sampling(8, 2.0), 77, GetParam());
  const auto second = generate_with(model, {3, 1}, 6, top_k_sampling(8, 2.0), 77, GetParam());
  EXPECT_EQ(first.token_ids, second.token_ids);
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(TextGeneration);
