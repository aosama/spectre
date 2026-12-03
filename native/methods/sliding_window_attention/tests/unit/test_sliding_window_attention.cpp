// The whole mixer (projection, windowed attention, output projection) against the double oracle, and
// against the existing softmax mixer when the window covers every block.
#include "mixbench/sliding_window_attention/sliding_window_attention.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "dense_window_reference.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/transplant.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace sliding_window = mixbench::sliding_window_attention;
namespace oracle = sliding_window_oracle;

namespace {

class SlidingWindowAttentionMixerTest : public support::DeviceTest {};

std::vector<double> host_doubles(const mixbench::NamedParameters& parameters, const char* name) {
  return support::widen_to_double(support::to_host_floats(parameters.at(name)));
}

oracle::MixerWeights oracle_weights(const mixbench::NamedParameters& parameters) {
  return {host_doubles(parameters, "blocks.0.mixer.qkv_weight"), host_doubles(parameters, "blocks.0.mixer.qkv_bias"),
          host_doubles(parameters, "blocks.0.mixer.output_weight"),
          host_doubles(parameters, "blocks.0.mixer.output_bias")};
}

mixbench::ImportedGpt2 tiny_model_for(const mixbench::TokenMixer& mixer, const mx::Device& device) {
  const support::TinyGpt2Shape shape;
  return mixbench::transplant_mixers(support::make_tiny_hugging_face_weights(shape, 4, device), shape.head_count,
                                     mixer, device);
}

mx::array random_hidden(int batch_size, int token_count, unsigned seed, const mx::Device& device) {
  const support::TinyGpt2Shape shape;
  return support::to_device_array(
      support::random_float_values(static_cast<std::size_t>(batch_size) * token_count * shape.d_model, seed),
      {batch_size, token_count, shape.d_model}, device);
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(SlidingWindowAttentionMixerTest);

TEST_P(SlidingWindowAttentionMixerTest, should_describe_itself_as_a_causal_mixer_with_attention_weights) {
  const sliding_window::SlidingWindowAttentionMixer mixer({4});
  EXPECT_EQ(mixer.name(), "sliding_window");
  EXPECT_TRUE(mixer.supports_attention_dropout());
  EXPECT_TRUE(mixer.claims_causality());
  EXPECT_EQ(mixer.settings().window_size, 4);
}

TEST_P(SlidingWindowAttentionMixerTest, should_match_the_dense_oracle_for_windows_around_the_sequence_length) {
  const support::TinyGpt2Shape shape;
  // n < w, n = w, n a multiple of w, n not a multiple of w, and w = 1.
  const std::vector<std::pair<int, int>> token_count_and_window = {{3, 5}, {5, 5}, {6, 3}, {8, 3}, {7, 1}, {2, 1}};
  for (const auto& [token_count, window_size] : token_count_and_window) {
    const sliding_window::SlidingWindowAttentionMixer mixer({window_size});
    const mixbench::ImportedGpt2 imported = tiny_model_for(mixer, GetParam());
    const mx::array hidden = random_hidden(2, token_count, 17, GetParam());
    const mx::array mixed = mixer.mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam());
    const std::vector<double> expected =
        oracle::windowed_mixer({2, token_count, shape.d_model, shape.head_count}, oracle_weights(imported.parameters),
                               support::widen_to_double(support::to_host_floats(hidden)), window_size);
    EXPECT_TRUE(support::is_close(support::to_host_floats(mixed), expected, 1e-4, 1e-3))
        << "tokens " << token_count << " window " << window_size;
  }
}

TEST_P(SlidingWindowAttentionMixerTest, should_match_the_dense_oracle_with_attention_sinks) {
  const support::TinyGpt2Shape shape;
  const std::vector<sliding_window::SlidingWindowSettings> sink_settings = {{3, 1}, {2, 4}, {1, 2}, {4, 9}};
  for (const sliding_window::SlidingWindowSettings& settings : sink_settings) {
    const sliding_window::SlidingWindowAttentionMixer mixer(settings);
    const mixbench::ImportedGpt2 imported = tiny_model_for(mixer, GetParam());
    const mx::array hidden = random_hidden(2, 10, 19, GetParam());
    const mx::array mixed = mixer.mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam());
    const std::vector<double> expected = oracle::windowed_mixer(
        {2, 10, shape.d_model, shape.head_count}, oracle_weights(imported.parameters),
        support::widen_to_double(support::to_host_floats(hidden)), settings.window_size, settings.sink_token_count);
    EXPECT_TRUE(support::is_close(support::to_host_floats(mixed), expected, 1e-4, 1e-3))
        << "window " << settings.window_size << " sinks " << settings.sink_token_count;
  }
}

TEST_P(SlidingWindowAttentionMixerTest, should_reject_a_negative_sink_count) {
  EXPECT_THROW(sliding_window::SlidingWindowAttentionMixer({4, -1}), std::invalid_argument);
  EXPECT_NO_THROW(sliding_window::SlidingWindowAttentionMixer({4, 0}));
}

TEST_P(SlidingWindowAttentionMixerTest, should_equal_the_softmax_mixer_when_the_window_covers_the_sequence) {
  const mixbench::softmax_attention::SoftmaxAttentionMixer softmax;
  const mixbench::ImportedGpt2 imported = tiny_model_for(softmax, GetParam());
  const mx::array hidden = random_hidden(2, 8, 29, GetParam());
  const std::vector<float> softmax_output =
      support::to_host_floats(softmax.mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam()));
  // The window alone, and a window plus sinks that together reach every earlier token.
  const std::vector<sliding_window::SlidingWindowSettings> covering_settings = {{8, 0}, {9, 0}, {1024, 0}, {3, 5}, {1, 8}};
  for (const sliding_window::SlidingWindowSettings& settings : covering_settings) {
    const sliding_window::SlidingWindowAttentionMixer window_mixer(settings);
    EXPECT_EQ(support::to_host_floats(
                  window_mixer.mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam())),
              softmax_output)
        << "window " << settings.window_size << " sinks " << settings.sink_token_count;
  }
}

TEST_P(SlidingWindowAttentionMixerTest, should_differ_from_the_softmax_mixer_when_the_window_is_narrower) {
  const mixbench::softmax_attention::SoftmaxAttentionMixer softmax;
  const sliding_window::SlidingWindowAttentionMixer window_mixer({2});
  const mixbench::ImportedGpt2 imported = tiny_model_for(softmax, GetParam());
  const mx::array hidden = random_hidden(1, 8, 37, GetParam());
  EXPECT_NE(support::to_host_floats(window_mixer.mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam())),
            support::to_host_floats(softmax.mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam())));
}

TEST_P(SlidingWindowAttentionMixerTest, should_not_let_a_later_token_change_an_earlier_output) {
  const sliding_window::SlidingWindowAttentionMixer mixer({3});
  const mixbench::ImportedGpt2 imported = tiny_model_for(mixer, GetParam());
  const support::TinyGpt2Shape shape;
  std::vector<float> hidden_values = support::random_float_values(8 * shape.d_model, 43);
  const mx::array original = support::to_device_array(hidden_values, {1, 8, shape.d_model}, GetParam());
  for (int component = 0; component < shape.d_model; ++component) {
    hidden_values[static_cast<std::size_t>(5 * shape.d_model + component)] += 3.0f;
  }
  const mx::array changed = support::to_device_array(hidden_values, {1, 8, shape.d_model}, GetParam());
  const std::vector<float> before =
      support::to_host_floats(mixer.mix(imported.parameters, 0, imported.architecture, original, {}, GetParam()));
  const std::vector<float> after =
      support::to_host_floats(mixer.mix(imported.parameters, 0, imported.architecture, changed, {}, GetParam()));
  for (std::size_t entry = 0; entry < static_cast<std::size_t>(5 * shape.d_model); ++entry) {
    EXPECT_EQ(before[entry], after[entry]) << "an output before token 5 moved";
  }
}

TEST_P(SlidingWindowAttentionMixerTest, should_keep_the_pretrained_attention_tensors_at_transplant) {
  const sliding_window::SlidingWindowAttentionMixer mixer({4});
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported = tiny_model_for(mixer, GetParam());
  const mixbench::softmax_attention::SoftmaxAttentionMixer softmax;
  const mixbench::ImportedGpt2 softmax_model = tiny_model_for(softmax, GetParam());
  EXPECT_EQ(support::to_host_floats(imported.parameters.at("blocks.0.mixer.qkv_weight")),
            support::to_host_floats(softmax_model.parameters.at("blocks.0.mixer.qkv_weight")));
  EXPECT_EQ(imported.parameters.size(), softmax_model.parameters.size());
  EXPECT_EQ(imported.architecture.d_model, shape.d_model);
}

TEST_P(SlidingWindowAttentionMixerTest, should_reject_a_window_below_one_and_a_head_count_that_does_not_divide_d_model) {
  EXPECT_THROW(sliding_window::SlidingWindowAttentionMixer({0}), std::invalid_argument);
  const sliding_window::SlidingWindowAttentionMixer mixer({4});
  const mixbench::ImportedGpt2 imported = tiny_model_for(mixer, GetParam());
  mixbench::Gpt2Architecture wrong_heads = imported.architecture;
  wrong_heads.head_count = 3;  // 8 is not divisible by 3
  EXPECT_THROW(mixer.mix(imported.parameters, 0, wrong_heads, random_hidden(1, 4, 3, GetParam()), {}, GetParam()),
               std::invalid_argument);
}

TEST_P(SlidingWindowAttentionMixerTest, should_mix_a_single_token_sequence) {
  const sliding_window::SlidingWindowAttentionMixer mixer({4});
  const mixbench::ImportedGpt2 imported = tiny_model_for(mixer, GetParam());
  EXPECT_EQ(mixer.mix(imported.parameters, 0, imported.architecture, random_hidden(1, 1, 5, GetParam()), {}, GetParam())
                .shape(),
            (mx::Shape{1, 1, 8}));
}
