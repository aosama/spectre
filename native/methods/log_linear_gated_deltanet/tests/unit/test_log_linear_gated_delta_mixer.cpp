#include "mixbench/log_linear_gated_deltanet/log_linear_gated_delta_mixer.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/gated_deltanet/gated_delta_mixer.hpp"
#include "mixbench/gpt2_model.hpp"
#include "mixbench/log_linear_gated_deltanet/level_mix_parameters.hpp"
#include "mixbench/mixer_registry.hpp"
#include "mixbench/transplant.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace gated_deltanet = mixbench::gated_deltanet;
namespace log_linear = mixbench::log_linear_gated_deltanet;

namespace {

class LogLinearGatedDeltaMixerTest : public support::DeviceTest {};

constexpr const char* kGateLeaves[] = {"decay_gate_weight", "decay_gate_bias", "decay_rate_log", "write_gate_weight",
                                       "write_gate_bias", "readout_scale", "output_gate_weight"};

log_linear::LogLinearGatedDeltaSettings settings_with(int chunk_size, int max_sequence_length) {
  log_linear::LogLinearGatedDeltaSettings settings;
  settings.gated_delta.chunk_size = chunk_size;
  settings.max_sequence_length = max_sequence_length;
  return settings;
}

gated_deltanet::GatedDeltaSettings e2_settings_with(int chunk_size) {
  gated_deltanet::GatedDeltaSettings settings;
  settings.chunk_size = chunk_size;
  return settings;
}

mixbench::ImportedGpt2 transplant_with(const support::TinyGpt2Shape& shape, const mixbench::TokenMixer& mixer,
                                       const mx::Device& device) {
  return mixbench::transplant_mixers(support::make_tiny_hugging_face_weights(shape, 4, device), shape.head_count, mixer, device);
}

mx::array random_hidden(int batch_size, int token_count, int d_model, unsigned seed, const mx::Device& device) {
  return support::to_device_array(support::random_float_values(batch_size * token_count * d_model, seed),
                                  {batch_size, token_count, d_model}, device);
}

// E2's gate tensors re-drawn at small random values, so the comparison with E2 does not rest on
// gates sitting at an identity.
void randomize_gate_tensors(mixbench::NamedParameters& parameters, const mx::Device& device) {
  unsigned seed = 800;
  for (const char* leaf : kGateLeaves) {
    const std::string name = std::string("blocks.0.mixer.") + leaf;
    const mx::Shape shape = parameters.at(name).shape();
    std::vector<float> values = support::random_float_values(parameters.at(name).size(), seed++);
    for (float& value : values) value = std::string(leaf) == "readout_scale" ? 1.0f + 0.3f * value : 0.5f * value;
    parameters.insert_or_assign(name, support::to_device_array(values, shape, device));
  }
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(LogLinearGatedDeltaMixerTest);

TEST_P(LogLinearGatedDeltaMixerTest, should_describe_itself_as_a_causal_mixer_without_attention_weights) {
  const log_linear::LogLinearGatedDeltaMixer mixer(settings_with(64, 1024));
  EXPECT_EQ(mixer.name(), "log_linear_gated_delta");
  EXPECT_FALSE(mixer.supports_attention_dropout());
  EXPECT_TRUE(mixer.claims_causality());
}

TEST_P(LogLinearGatedDeltaMixerTest, should_add_the_e2_tensors_and_a_zero_lambda_projection_on_top_of_the_projections) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported = transplant_with(shape, log_linear::LogLinearGatedDeltaMixer(settings_with(4, 64)), GetParam());
  const mixbench::ImportedGpt2 e2 = transplant_with(shape, gated_deltanet::GatedDeltaMixer(e2_settings_with(4)), GetParam());
  for (const auto& [name, tensor] : e2.parameters) {
    ASSERT_EQ(imported.parameters.count(name), 1u) << name;
    EXPECT_EQ(support::to_host_floats(imported.parameters.at(name)), support::to_host_floats(tensor)) << name;
  }
  EXPECT_EQ(imported.parameters.size(), e2.parameters.size() + 2);
  EXPECT_EQ(imported.parameters.at("blocks.0.mixer.level_mix_weight").shape(), (mx::Shape{8, 2 * 7}));  // 64 tokens: 7 levels
  for (const float entry : support::to_host_floats(imported.parameters.at("blocks.0.mixer.level_mix_weight"))) EXPECT_EQ(entry, 0.0f);
}

TEST_P(LogLinearGatedDeltaMixerTest, should_equal_the_e2_mixer_at_lambda_one_on_the_same_weights) {
  const support::TinyGpt2Shape shape;
  mixbench::ImportedGpt2 imported = transplant_with(shape, log_linear::LogLinearGatedDeltaMixer(settings_with(4, 64)), GetParam());
  randomize_gate_tensors(imported.parameters, GetParam());
  const mx::array hidden = random_hidden(2, 23, shape.d_model, 9, GetParam());
  const mx::array log_linear_mixed = log_linear::LogLinearGatedDeltaMixer(settings_with(4, 64))
                                         .mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam());
  const mx::array e2_mixed = gated_deltanet::GatedDeltaMixer(e2_settings_with(4))
                                 .mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam());
  EXPECT_TRUE(support::is_close(support::to_host_floats(log_linear_mixed),
                                support::widen_to_double(support::to_host_floats(e2_mixed)), 1e-5, 1e-5));
}

TEST_P(LogLinearGatedDeltaMixerTest, should_give_the_e2_model_logits_when_freshly_transplanted) {
  support::TinyGpt2Shape shape;
  shape.layer_count = 2;
  const auto log_linear_mixer = std::make_shared<log_linear::LogLinearGatedDeltaMixer>(settings_with(2, 8));
  const auto e2_mixer = std::make_shared<gated_deltanet::GatedDeltaMixer>(e2_settings_with(2));
  const mixbench::ImportedGpt2 log_linear_model = transplant_with(shape, *log_linear_mixer, GetParam());
  const mixbench::ImportedGpt2 e2_model = transplant_with(shape, *e2_mixer, GetParam());
  const mx::array token_ids = support::tiny_token_batch(2, 8, shape.vocabulary_size, 11, GetParam());
  const mx::array log_linear_logits = mixbench::gpt2_logits({log_linear_model.architecture, log_linear_mixer},
                                                            log_linear_model.parameters, token_ids, {}, GetParam());
  const mx::array e2_logits =
      mixbench::gpt2_logits({e2_model.architecture, e2_mixer}, e2_model.parameters, token_ids, {}, GetParam());
  EXPECT_TRUE(support::is_close(support::to_host_floats(log_linear_logits),
                                support::widen_to_double(support::to_host_floats(e2_logits)), 1e-5, 1e-5));
}

TEST_P(LogLinearGatedDeltaMixerTest, should_scale_the_rule_by_a_constant_lambda_through_the_bias) {
  // Every lambda = softplus(2) through the bias: the merged heads scale by it, so the output minus
  // c_proj's bias scales by it too (the output gate is 1 and W = 0).
  const support::TinyGpt2Shape shape;
  mixbench::ImportedGpt2 imported = transplant_with(shape, log_linear::LogLinearGatedDeltaMixer(settings_with(4, 64)), GetParam());
  const mx::array hidden = random_hidden(1, 13, shape.d_model, 12, GetParam());
  const mx::array e2_mixed = gated_deltanet::GatedDeltaMixer(e2_settings_with(4))
                                 .mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam());
  imported.parameters.insert_or_assign("blocks.0.mixer.level_mix_bias", mx::full({2 * 7}, 2.0f, mx::float32, GetParam()));
  const mx::array scaled_mixed = log_linear::LogLinearGatedDeltaMixer(settings_with(4, 64))
                                     .mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam());
  const mx::array output_bias = imported.parameters.at("blocks.0.mixer.output_bias");
  const double level_weight = std::log1p(std::exp(2.0));
  const std::vector<float> e2_without_bias = support::to_host_floats(mx::subtract(e2_mixed, output_bias, GetParam()));
  std::vector<double> expected;
  for (const float entry : e2_without_bias) expected.push_back(level_weight * entry);
  EXPECT_TRUE(support::is_close(support::to_host_floats(mx::subtract(scaled_mixed, output_bias, GetParam())), expected, 1e-5, 1e-4));
}

TEST_P(LogLinearGatedDeltaMixerTest, should_reject_dropout_missing_tensors_another_level_count_and_overlong_input) {
  const support::TinyGpt2Shape shape;
  const log_linear::LogLinearGatedDeltaMixer mixer(settings_with(4, 16));
  const mixbench::ImportedGpt2 imported = transplant_with(shape, mixer, GetParam());
  const mx::array hidden = random_hidden(1, 5, shape.d_model, 1, GetParam());
  EXPECT_NO_THROW(mixer.mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam()));
  mixbench::Gpt2ForwardOptions options;
  options.attention_dropout_probability = 0.1f;
  EXPECT_THROW(mixer.mix(imported.parameters, 0, imported.architecture, hidden, options, GetParam()), std::invalid_argument);
  for (const char* leaf : {"level_mix_weight", "level_mix_bias", "decay_gate_weight", "qkv_weight"}) {
    mixbench::NamedParameters broken = imported.parameters;
    broken.erase(std::string("blocks.0.mixer.") + leaf);
    EXPECT_THROW(mixer.mix(broken, 0, imported.architecture, hidden, {}, GetParam()), std::invalid_argument) << leaf;
  }
  // Tensors sized for 1024 tokens (11 levels) cannot be read as 16-token tensors (5 levels).
  const mixbench::ImportedGpt2 other_levels =
      transplant_with(shape, log_linear::LogLinearGatedDeltaMixer(settings_with(4, 1024)), GetParam());
  EXPECT_THROW(mixer.mix(other_levels.parameters, 0, other_levels.architecture, hidden, {}, GetParam()), std::invalid_argument);
  EXPECT_THROW(mixer.mix(imported.parameters, 0, imported.architecture, random_hidden(1, 17, shape.d_model, 2, GetParam()), {},
                         GetParam()),
               std::invalid_argument);
  mixbench::NamedParameters without_projections = imported.parameters;
  without_projections.erase("blocks.0.mixer.qkv_weight");
  EXPECT_THROW(mixer.transplant_block(without_projections, 0, imported.architecture, GetParam()), std::invalid_argument);
}

TEST(LogLinearGatedDeltaMixerFactory, should_build_from_an_empty_section_and_reject_a_missing_or_invalid_one) {
  const auto mixer = mixbench::make_token_mixer("log_linear_gated_delta", {{"log_linear_gated_delta", "{}"}});
  EXPECT_EQ(mixer->name(), "log_linear_gated_delta");
  EXPECT_THROW(mixbench::make_token_mixer("log_linear_gated_delta", {{"gated_delta", "{}"}}), std::invalid_argument);
  EXPECT_THROW(mixbench::make_token_mixer("log_linear_gated_delta", {{"log_linear_gated_delta", "chunk_size: 24\n"}}),
               std::invalid_argument);
  EXPECT_THROW(log_linear::LogLinearGatedDeltaMixer(settings_with(64, 0)), std::invalid_argument);
}
