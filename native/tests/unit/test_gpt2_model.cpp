#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "mlx_test_support.hpp"
#include "mixbench/gpt2_model.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/parameter_roles.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class Gpt2ModelTest : public support::DeviceTest {};

mixbench::Gpt2ModelSpec softmax_spec(const mixbench::ImportedGpt2& imported) {
  return mixbench::Gpt2ModelSpec{imported.architecture,
                                 std::make_shared<mixbench::softmax_attention::SoftmaxAttentionMixer>()};
}

}  // namespace

TEST_P(Gpt2ModelTest, should_ignore_the_attention_mask_buffer_when_importing) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported =
      mixbench::import_hugging_face_gpt2(support::make_tiny_hugging_face_weights(shape, 3, GetParam()), shape.head_count,
                                        GetParam());
  EXPECT_EQ(imported.architecture.vocabulary_size, shape.vocabulary_size);
  EXPECT_EQ(imported.architecture.mlp_width, shape.mlp_width);
  EXPECT_NE(imported.parameters.find("blocks.0.mixer.qkv_weight"), imported.parameters.end());
  EXPECT_EQ(imported.parameters.find("h.0.attn.bias"), imported.parameters.end());
}

TEST_P(Gpt2ModelTest, should_keep_earlier_logits_fixed_when_a_later_token_changes) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported =
      mixbench::import_hugging_face_gpt2(support::make_tiny_hugging_face_weights(shape, 5, GetParam()), shape.head_count,
                                        GetParam());
  const mx::array first_tokens = support::tiny_token_batch(1, 4, shape.vocabulary_size, 9, GetParam());
  // The sequences share positions 0, 1 and 2. Only the last token differs, so a causal
  // mixer must keep the logits at those three positions identical.
  std::vector<float> first_ids = support::to_host_floats(mx::astype(first_tokens, mx::float32));
  std::vector<int32_t> alternate(4);
  for (int token_index = 0; token_index < 3; ++token_index) {
    alternate[static_cast<std::size_t>(token_index)] = static_cast<int32_t>(first_ids[static_cast<std::size_t>(token_index)]);
  }
  const int32_t original_last = static_cast<int32_t>(first_ids[3]);
  alternate[3] = original_last == 0 ? 1 : 0;
  const mx::array second_tokens = mx::copy(mx::array(alternate.begin(), {1, 4}, mx::int32), GetParam());

  const mixbench::Gpt2ForwardOptions options;
  const std::vector<float> first_logits =
      support::to_host_floats(mixbench::gpt2_logits(softmax_spec(imported), imported.parameters, first_tokens, options, GetParam()));
  const std::vector<float> second_logits =
      support::to_host_floats(mixbench::gpt2_logits(softmax_spec(imported), imported.parameters, second_tokens, options, GetParam()));
  const int vocabulary = shape.vocabulary_size;
  const std::vector<float> first_prefix(first_logits.begin(), first_logits.begin() + 3 * vocabulary);
  const std::vector<float> second_prefix(second_logits.begin(), second_logits.begin() + 3 * vocabulary);
  EXPECT_TRUE(support::is_close(first_prefix, support::widen_to_double(second_prefix), 1e-5, 1e-5));
}

TEST_P(Gpt2ModelTest, should_reject_a_sequence_longer_than_the_position_table_and_a_one_token_loss) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported =
      mixbench::import_hugging_face_gpt2(support::make_tiny_hugging_face_weights(shape, 7, GetParam()), shape.head_count,
                                        GetParam());
  const mx::array too_long = support::tiny_token_batch(1, shape.context_length + 1, shape.vocabulary_size, 1, GetParam());
  try {
    mixbench::gpt2_logits(softmax_spec(imported), imported.parameters, too_long, {}, GetParam());
    FAIL() << "the position table cannot embed this sequence";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("position"), std::string::npos);
  }
  const mx::array one_token = support::tiny_token_batch(1, 1, shape.vocabulary_size, 2, GetParam());
  EXPECT_THROW(mixbench::language_model_mean_nll(softmax_spec(imported), imported.parameters, one_token, {}, GetParam()),
               std::invalid_argument);
}

TEST(ParameterRoles, should_decay_matrices_that_are_not_biases_or_layer_norms) {
  const mx::array matrix = mx::zeros({2, 2}, mx::float32);
  const mx::array vector = mx::zeros({2}, mx::float32);
  const mx::array stacked_bias = mx::zeros({2, 3}, mx::float32);
  EXPECT_TRUE(mixbench::parameter_uses_weight_decay("blocks.0.mixer.query_weight", matrix));
  EXPECT_FALSE(mixbench::parameter_uses_weight_decay("blocks.0.mixer.query_bias", vector));
  EXPECT_FALSE(mixbench::parameter_uses_weight_decay("blocks.0.mixer.gate.modrelu_bias", stacked_bias));
  EXPECT_FALSE(mixbench::parameter_uses_weight_decay("blocks.0.mixer.gate.layer_norm_weight", matrix));
  EXPECT_FALSE(mixbench::parameter_uses_weight_decay("blocks.0.ln_1.weight", vector));
  EXPECT_TRUE(mixbench::is_mixer_parameter("blocks.0.mixer.query_weight"));
  EXPECT_FALSE(mixbench::is_mixer_parameter("token_embedding.weight"));
  EXPECT_FLOAT_EQ(mixbench::parameter_learning_rate_scale("blocks.0.mlp.up_weight", true), 1.0f / 30.0f);
  EXPECT_THROW(mixbench::parameter_learning_rate_scale("token_embedding.weight", false), std::invalid_argument);
}

TEST_P(Gpt2ModelTest, should_reject_an_unknown_hugging_face_tensor) {
  support::TinyGpt2Shape shape;
  mixbench::NamedParameters weights = support::make_tiny_hugging_face_weights(shape, 4, GetParam());
  weights.emplace("lm_head.weight", mx::zeros({shape.vocabulary_size, shape.d_model}, mx::float32));
  EXPECT_THROW(mixbench::import_hugging_face_gpt2(weights, shape.head_count, GetParam()), std::invalid_argument);
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(Gpt2ModelTest);
