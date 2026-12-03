// E0.2 (#25): the softmax mixer's re-initialization option.
#include "mixbench/softmax_attention/softmax_settings.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/transplant.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace softmax = mixbench::softmax_attention;

namespace {

class SoftmaxReinitialization : public support::DeviceTest {};

mixbench::ImportedGpt2 tiny_model_with(const softmax::SoftmaxAttentionMixer& mixer, int layer_count,
                                       const mx::Device& device) {
  support::TinyGpt2Shape shape;
  shape.layer_count = layer_count;
  return mixbench::transplant_mixers(support::make_tiny_hugging_face_weights(shape, 4, device), shape.head_count,
                                     mixer, device);
}

softmax::SoftmaxAttentionMixer random_mixer(unsigned seed) {
  return softmax::SoftmaxAttentionMixer(
      softmax::parse_softmax_method_section("attention_initialization: random_normal\nseed: " + std::to_string(seed)));
}

double standard_deviation_of(const std::vector<float>& values) {
  double sum_of_squares = 0.0;
  for (const float value : values) {
    sum_of_squares += static_cast<double>(value) * value;
  }
  return std::sqrt(sum_of_squares / static_cast<double>(values.size()));
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(SoftmaxReinitialization);

TEST(SoftmaxSettings, should_parse_both_initializations_and_a_seed) {
  EXPECT_EQ(softmax::parse_softmax_method_section("attention_initialization: pretrained\n").initialization,
            softmax::AttentionInitialization::Pretrained);
  const softmax::SoftmaxMethodSettings random_settings =
      softmax::parse_softmax_method_section("attention_initialization: random_normal\nseed: 7\n");
  EXPECT_EQ(random_settings.initialization, softmax::AttentionInitialization::RandomNormal);
  EXPECT_EQ(random_settings.seed, 7U);
}

TEST(SoftmaxSettings, should_reject_missing_unknown_and_malformed_entries) {
  EXPECT_THROW(softmax::parse_softmax_method_section("{}"), std::invalid_argument);
  EXPECT_THROW(softmax::parse_softmax_method_section("attention_initialization: xavier\n"), std::invalid_argument);
  EXPECT_THROW(softmax::parse_softmax_method_section("atention_initialization: random_normal\n"),
               std::invalid_argument);
  EXPECT_THROW(softmax::parse_softmax_method_section("attention_initialization: random_normal\nseed: -1\n"),
               std::invalid_argument);
  EXPECT_THROW(softmax::parse_softmax_method_section("attention_initialization: random_normal\nseed: lots\n"),
               std::invalid_argument);
  EXPECT_THROW(softmax::parse_softmax_method_section("pretrained"), std::invalid_argument);
}

TEST(SoftmaxSettings, should_keep_the_pretrained_mixer_when_no_section_is_given) {
  EXPECT_EQ(softmax::make_softmax_attention_mixer({})->name(), "softmax");
  EXPECT_EQ(softmax::make_softmax_attention_mixer({{"softmax", "attention_initialization: random_normal\n"}})->name(),
            "softmax");
}

TEST_P(SoftmaxReinitialization, should_keep_the_pretrained_tensors_when_the_initialization_is_pretrained) {
  const softmax::SoftmaxAttentionMixer pretrained_mixer(softmax::parse_softmax_method_section(
      "attention_initialization: pretrained\n"));
  const softmax::SoftmaxAttentionMixer default_mixer;
  EXPECT_EQ(support::to_host_floats(tiny_model_with(pretrained_mixer, 1, GetParam()).parameters.at("blocks.0.mixer.qkv_weight")),
            support::to_host_floats(tiny_model_with(default_mixer, 1, GetParam()).parameters.at("blocks.0.mixer.qkv_weight")));
}

TEST_P(SoftmaxReinitialization, should_draw_small_projections_and_zero_biases) {
  const mixbench::ImportedGpt2 model = tiny_model_with(random_mixer(0), 1, GetParam());
  const std::vector<float> qkv_weight = support::to_host_floats(model.parameters.at("blocks.0.mixer.qkv_weight"));
  const std::vector<float> output_weight = support::to_host_floats(model.parameters.at("blocks.0.mixer.output_weight"));
  EXPECT_EQ(model.parameters.at("blocks.0.mixer.qkv_weight").shape(), (mx::Shape{8, 24}));
  // 192 and 64 draws: the sample deviation of an N(0, 0.02) is within 25% of 0.02 with overwhelming probability.
  EXPECT_NEAR(standard_deviation_of(qkv_weight), 0.02, 0.005);
  EXPECT_NEAR(standard_deviation_of(output_weight), 0.02, 0.005);
  for (const char* bias_name : {"blocks.0.mixer.qkv_bias", "blocks.0.mixer.output_bias"}) {
    for (const float bias : support::to_host_floats(model.parameters.at(bias_name))) {
      EXPECT_EQ(bias, 0.0f) << bias_name;
    }
  }
}

TEST_P(SoftmaxReinitialization, should_replace_the_pretrained_values_not_perturb_them) {
  const softmax::SoftmaxAttentionMixer pretrained_mixer;
  EXPECT_NE(support::to_host_floats(tiny_model_with(random_mixer(0), 1, GetParam()).parameters.at("blocks.0.mixer.qkv_weight")),
            support::to_host_floats(tiny_model_with(pretrained_mixer, 1, GetParam()).parameters.at("blocks.0.mixer.qkv_weight")));
}

TEST_P(SoftmaxReinitialization, should_be_repeatable_for_a_seed_and_differ_across_seeds_and_layers) {
  const mixbench::ImportedGpt2 first_run = tiny_model_with(random_mixer(3), 2, GetParam());
  const mixbench::ImportedGpt2 second_run = tiny_model_with(random_mixer(3), 2, GetParam());
  const mixbench::ImportedGpt2 other_seed = tiny_model_with(random_mixer(4), 2, GetParam());
  const std::vector<float> layer_zero = support::to_host_floats(first_run.parameters.at("blocks.0.mixer.qkv_weight"));
  EXPECT_EQ(layer_zero, support::to_host_floats(second_run.parameters.at("blocks.0.mixer.qkv_weight")));
  EXPECT_NE(layer_zero, support::to_host_floats(other_seed.parameters.at("blocks.0.mixer.qkv_weight")));
  EXPECT_NE(layer_zero, support::to_host_floats(first_run.parameters.at("blocks.1.mixer.qkv_weight")));
}

TEST_P(SoftmaxReinitialization, should_leave_every_tensor_outside_the_mixer_untouched) {
  const softmax::SoftmaxAttentionMixer pretrained_mixer;
  const mixbench::ImportedGpt2 pretrained = tiny_model_with(pretrained_mixer, 1, GetParam());
  const mixbench::ImportedGpt2 reinitialized = tiny_model_with(random_mixer(0), 1, GetParam());
  EXPECT_EQ(pretrained.parameters.size(), reinitialized.parameters.size());
  EXPECT_EQ(support::to_host_floats(pretrained.parameters.at("blocks.0.mlp.up_weight")),
            support::to_host_floats(reinitialized.parameters.at("blocks.0.mlp.up_weight")));
  EXPECT_EQ(support::to_host_floats(pretrained.parameters.at("token_embedding.weight")),
            support::to_host_floats(reinitialized.parameters.at("token_embedding.weight")));
}
