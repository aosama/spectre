#include "mixbench/softmax_attention/softmax_attention.hpp"

#include <gtest/gtest.h>

#include <stdexcept>

#include "mixbench/gpt2_model.hpp"
#include "mixbench/transplant.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class SoftmaxAttentionTest : public support::DeviceTest {};

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(SoftmaxAttentionTest);

TEST_P(SoftmaxAttentionTest, should_describe_itself_as_a_causal_mixer_with_attention_weights) {
  const mixbench::softmax_attention::SoftmaxAttentionMixer mixer;
  EXPECT_EQ(mixer.name(), "softmax");
  EXPECT_TRUE(mixer.supports_attention_dropout());
  EXPECT_TRUE(mixer.claims_causality());
}

TEST_P(SoftmaxAttentionTest, should_mix_like_the_plain_attention_function_when_not_training) {
  const support::TinyGpt2Shape shape;
  const mixbench::softmax_attention::SoftmaxAttentionMixer mixer;
  const mixbench::ImportedGpt2 imported = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 4, GetParam()), shape.head_count, mixer, GetParam());
  const mx::array normalized =
      support::to_device_array(support::random_float_values(2 * 5 * shape.d_model, 9), {2, 5, shape.d_model}, GetParam());
  mixbench::Gpt2ForwardOptions options;
  options.residual_dropout_probability = 0.5f;  // inactive: not training
  const mx::array mixed = mixer.mix(imported.parameters, 0, imported.architecture, normalized, options, GetParam());
  const mx::array expected = mixbench::softmax_attention::softmax_causal_attention(
      imported.parameters.at("blocks.0.mixer.qkv_weight"), imported.parameters.at("blocks.0.mixer.qkv_bias"),
      imported.parameters.at("blocks.0.mixer.output_weight"), imported.parameters.at("blocks.0.mixer.output_bias"),
      normalized, shape.head_count, 0.0f, false, GetParam());
  EXPECT_EQ(support::to_host_floats(mixed), support::to_host_floats(expected));
}

TEST_P(SoftmaxAttentionTest, should_mix_a_single_token_sequence) {
  const support::TinyGpt2Shape shape;
  const mixbench::softmax_attention::SoftmaxAttentionMixer mixer;
  const mixbench::ImportedGpt2 imported = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 5, GetParam()), shape.head_count, mixer, GetParam());
  const mx::array one_token = mx::ones({1, 1, shape.d_model}, mx::float32, GetParam());
  EXPECT_EQ(mixer.mix(imported.parameters, 0, imported.architecture, one_token, {}, GetParam()).shape(),
            (mx::Shape{1, 1, shape.d_model}));
}

TEST_P(SoftmaxAttentionTest, should_reject_settings_and_a_head_count_that_does_not_divide_d_model) {
  EXPECT_THROW(mixbench::softmax_attention::make_softmax_attention_mixer({{"softmax", "{}"}}), std::invalid_argument);
  const mx::array hidden = mx::ones({1, 2, 8}, mx::float32, GetParam());
  EXPECT_THROW(mixbench::softmax_attention::softmax_causal_attention(
                   mx::ones({8, 24}, mx::float32, GetParam()), mx::zeros({24}, mx::float32, GetParam()),
                   mx::ones({8, 8}, mx::float32, GetParam()), mx::zeros({8}, mx::float32, GetParam()), hidden, 3, 0.0f,
                   false, GetParam()),
               std::invalid_argument);
}
