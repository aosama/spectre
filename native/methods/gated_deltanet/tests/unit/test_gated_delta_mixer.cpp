#include "mixbench/gated_deltanet/gated_delta_mixer.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "gated_delta_reference.hpp"
#include "mixbench/gated_deltanet/gated_delta_parameters.hpp"
#include "mixbench/gated_deltanet/head_transitions.hpp"
#include "mixbench/gpt2_model.hpp"
#include "mixbench/mixer_registry.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/transplant.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace gated_deltanet = mixbench::gated_deltanet;

namespace {

class GatedDeltaMixerTest : public support::DeviceTest {};

constexpr const char* kNewTensorLeaves[] = {"decay_gate_weight", "decay_gate_bias", "decay_rate_log", "write_gate_weight",
                                            "write_gate_bias", "readout_scale", "output_gate_weight"};

gated_deltanet::GatedDeltaSettings settings_with_chunk(int chunk_size) {
  gated_deltanet::GatedDeltaSettings settings;
  settings.chunk_size = chunk_size;
  return settings;
}

mixbench::ImportedGpt2 transplant_gated_delta(const support::TinyGpt2Shape& shape, int chunk_size, const mx::Device& device) {
  return mixbench::transplant_mixers(support::make_tiny_hugging_face_weights(shape, 4, device), shape.head_count,
                                     gated_deltanet::GatedDeltaMixer(settings_with_chunk(chunk_size)), device);
}

mx::array random_hidden(int batch_size, int token_count, int d_model, unsigned seed, const mx::Device& device) {
  return support::to_device_array(support::random_float_values(batch_size * token_count * d_model, seed),
                                  {batch_size, token_count, d_model}, device);
}

std::vector<double> host_tensor(const mixbench::NamedParameters& parameters, const std::string& leaf) {
  return support::widen_to_double(support::to_host_floats(parameters.at("blocks.0.mixer." + leaf)));
}

gated_delta_oracle::MixerWeights oracle_weights(const mixbench::ImportedGpt2& imported) {
  const mixbench::NamedParameters& parameters = imported.parameters;
  return {imported.architecture.d_model,         imported.architecture.head_count,
          host_tensor(parameters, "qkv_weight"),  host_tensor(parameters, "qkv_bias"),
          host_tensor(parameters, "output_weight"), host_tensor(parameters, "output_bias"),
          host_tensor(parameters, "decay_gate_weight"), host_tensor(parameters, "decay_gate_bias"),
          host_tensor(parameters, "decay_rate_log"), host_tensor(parameters, "write_gate_weight"),
          host_tensor(parameters, "write_gate_bias"), host_tensor(parameters, "readout_scale"),
          host_tensor(parameters, "output_gate_weight")};
}

// Every new tensor re-drawn at small random values (the readout scale around 1), so no gate sits at
// an identity where a wiring mistake would be invisible.
void randomize_new_tensors(mixbench::NamedParameters& parameters, const mx::Device& device) {
  unsigned seed = 300;
  for (const char* leaf : kNewTensorLeaves) {
    const std::string name = std::string("blocks.0.mixer.") + leaf;
    const mx::Shape shape = parameters.at(name).shape();
    std::vector<float> values = support::random_float_values(parameters.at(name).size(), seed++);
    for (float& value : values) value = std::string(leaf) == "readout_scale" ? 1.0f + 0.3f * value : 0.5f * value;
    parameters.erase(name);
    parameters.emplace(name, support::to_device_array(values, shape, device));
  }
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(GatedDeltaMixerTest);

TEST_P(GatedDeltaMixerTest, should_describe_itself_as_a_causal_mixer_without_attention_weights) {
  const gated_deltanet::GatedDeltaMixer mixer(settings_with_chunk(64));
  EXPECT_EQ(mixer.name(), "gated_delta");
  EXPECT_FALSE(mixer.supports_attention_dropout());
  EXPECT_TRUE(mixer.claims_causality());
}

TEST_P(GatedDeltaMixerTest, should_copy_the_pretrained_projections_exactly_and_add_the_gate_tensors) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported = transplant_gated_delta(shape, 4, GetParam());
  const mixbench::NamedParameters softmax_import = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 4, GetParam()), shape.head_count,
      mixbench::softmax_attention::SoftmaxAttentionMixer(), GetParam()).parameters;
  for (const char* pretrained_leaf : {"qkv_weight", "qkv_bias", "output_weight", "output_bias"}) {
    const std::string name = std::string("blocks.0.mixer.") + pretrained_leaf;
    EXPECT_EQ(support::to_host_floats(imported.parameters.at(name)), support::to_host_floats(softmax_import.at(name)))
        << pretrained_leaf;
  }
  const mixbench::NamedParameters& parameters = imported.parameters;
  EXPECT_EQ(parameters.at("blocks.0.mixer.decay_gate_weight").shape(), (mx::Shape{8, 2}));
  EXPECT_EQ(parameters.at("blocks.0.mixer.output_gate_weight").shape(), (mx::Shape{8, 8}));
  for (const char* zero_leaf : {"decay_gate_weight", "write_gate_weight", "output_gate_weight", "decay_rate_log", "write_gate_bias"}) {
    for (const double entry : host_tensor(parameters, zero_leaf)) EXPECT_EQ(entry, 0.0) << zero_leaf;
  }
  for (const double scale : host_tensor(parameters, "readout_scale")) EXPECT_EQ(scale, 1.0);
}

TEST_P(GatedDeltaMixerTest, should_start_with_an_output_gate_of_exactly_one_and_match_the_double_oracle) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported = transplant_gated_delta(shape, 4, GetParam());
  const mx::array hidden = random_hidden(1, 11, shape.d_model, 9, GetParam());
  const mx::array gate_factors = gated_deltanet::output_gate_factors(
      imported.parameters.at("blocks.0.mixer.output_gate_weight"), hidden, GetParam());
  for (const float factor : support::to_host_floats(gate_factors)) EXPECT_EQ(factor, 1.0f);
  const mx::array mixed = gated_deltanet::GatedDeltaMixer(settings_with_chunk(4))
                              .mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam());
  EXPECT_TRUE(support::is_close(support::to_host_floats(mixed),
                                gated_delta_oracle::mixer_output(oracle_weights(imported),
                                                                 support::widen_to_double(support::to_host_floats(hidden)), 11),
                                1e-4, 1e-4));
}

TEST_P(GatedDeltaMixerTest, should_match_the_double_oracle_with_every_new_tensor_randomized) {
  const support::TinyGpt2Shape shape;
  mixbench::ImportedGpt2 imported = transplant_gated_delta(shape, 4, GetParam());
  randomize_new_tensors(imported.parameters, GetParam());
  const mx::array hidden = random_hidden(1, 13, shape.d_model, 10, GetParam());
  const mx::array mixed = gated_deltanet::GatedDeltaMixer(settings_with_chunk(4))
                              .mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam());
  EXPECT_TRUE(support::is_close(support::to_host_floats(mixed),
                                gated_delta_oracle::mixer_output(oracle_weights(imported),
                                                                 support::widen_to_double(support::to_host_floats(hidden)), 13),
                                1e-4, 1e-4));
}

TEST_P(GatedDeltaMixerTest, should_apply_residual_dropout_only_when_training) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported = transplant_gated_delta(shape, 4, GetParam());
  const gated_deltanet::GatedDeltaMixer mixer(settings_with_chunk(4));
  const mx::array hidden = random_hidden(2, 6, shape.d_model, 9, GetParam());
  mixbench::Gpt2ForwardOptions evaluating;
  evaluating.residual_dropout_probability = 0.5f;
  mixbench::Gpt2ForwardOptions training = evaluating;
  training.is_training = true;
  EXPECT_EQ(support::to_host_floats(mixer.mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam())),
            support::to_host_floats(mixer.mix(imported.parameters, 0, imported.architecture, hidden, evaluating, GetParam())));
  EXPECT_NE(support::to_host_floats(mixer.mix(imported.parameters, 0, imported.architecture, hidden, evaluating, GetParam())),
            support::to_host_floats(mixer.mix(imported.parameters, 0, imported.architecture, hidden, training, GetParam())));
}

TEST_P(GatedDeltaMixerTest, should_reject_attention_dropout_and_missing_or_misshapen_tensors) {
  const support::TinyGpt2Shape shape;
  const gated_deltanet::GatedDeltaMixer mixer(settings_with_chunk(4));
  const mixbench::ImportedGpt2 imported = transplant_gated_delta(shape, 4, GetParam());
  const mx::array hidden = random_hidden(1, 3, shape.d_model, 1, GetParam());
  mixbench::Gpt2ForwardOptions options;
  options.attention_dropout_probability = 0.1f;
  EXPECT_THROW(mixer.mix(imported.parameters, 0, imported.architecture, hidden, options, GetParam()), std::invalid_argument);
  for (const char* leaf : kNewTensorLeaves) {
    mixbench::NamedParameters broken = imported.parameters;
    broken.erase(std::string("blocks.0.mixer.") + leaf);
    EXPECT_THROW(mixer.mix(broken, 0, imported.architecture, hidden, {}, GetParam()), std::invalid_argument) << leaf;
  }
  mixbench::NamedParameters misshapen = imported.parameters;
  misshapen.erase("blocks.0.mixer.decay_gate_weight");
  misshapen.emplace("blocks.0.mixer.decay_gate_weight", mx::zeros({8, 3}, mx::float32, GetParam()));
  EXPECT_THROW(mixer.mix(misshapen, 0, imported.architecture, hidden, {}, GetParam()), std::invalid_argument);
  mixbench::NamedParameters without_projections = imported.parameters;
  without_projections.erase("blocks.0.mixer.qkv_weight");
  EXPECT_THROW(mixer.transplant_block(without_projections, 0, imported.architecture, GetParam()), std::invalid_argument);
}

TEST(GatedDeltaMixerFactory, should_build_from_an_empty_section_and_reject_a_missing_or_invalid_one) {
  const auto mixer = mixbench::make_token_mixer("gated_delta", {{"gated_delta", "{}"}});
  EXPECT_EQ(mixer->name(), "gated_delta");
  EXPECT_THROW(mixbench::make_token_mixer("gated_delta", {}), std::invalid_argument);
  EXPECT_THROW(mixbench::make_token_mixer("gated_delta", {{"gated_delta", "chunk_size: 0\n"}}), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::GatedDeltaMixer(settings_with_chunk(-1)), std::invalid_argument);
}
