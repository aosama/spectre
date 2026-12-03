// Parity of the C++ GPT-2 forward, one AdamW step, and a SPECTRE transplant
// against tiny fixtures written by the Python reference's
// tools/gpt2_fixtures/export_gpt2_fixtures.py, which T6.1 removed; the committed
// files are now the permanent record of what Python computed.
#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "mlx_test_support.hpp"
#include "mixbench/gpt2_model.hpp"
#include "mixbench/parameter_io.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/spectre/spectre_mixer.hpp"
#include "mixbench/trainer.hpp"
#include "mixbench/transplant.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

constexpr double kLogitTolerance = 1e-3;
constexpr double kLossTolerance = 1e-4;
constexpr double kParameterRelativeTolerance = 1e-3;
constexpr double kParameterAbsoluteTolerance = 1e-5;
constexpr char kFixtureProvenanceHint[] =
    "fixtures are the committed record of the Python reference removed in Issue #5 T6.1; "
    "restore them from git instead of regenerating them";

class Gpt2Fixtures : public support::DeviceTest {};

struct FixtureParts {
  mixbench::NamedParameters hugging_face;
  mixbench::NamedParameters example;
  mixbench::NamedParameters updated;
};

FixtureParts split_fixture(const mixbench::NamedParameters& tensors) {
  FixtureParts parts;
  for (const auto& [tensor_name, tensor] : tensors) {
    if (tensor_name.rfind("example.", 0) == 0) {
      parts.example.emplace(tensor_name, tensor);
    } else if (tensor_name.rfind("after.", 0) == 0) {
      parts.updated.emplace(tensor_name.substr(6), tensor);
    } else {
      parts.hugging_face.emplace(tensor_name, tensor);
    }
  }
  return parts;
}

mixbench::NamedParameters load_fixture(const char* file_name) {
  const std::filesystem::path fixture_path = std::filesystem::path(MIXBENCH_FIXTURE_DIR) / file_name;
  return mixbench::load_named_parameters(fixture_path);
}

int scalar_int(const mixbench::NamedParameters& tensors, const std::string& tensor_name) {
  mx::array value = mx::contiguous(tensors.at(tensor_name));
  mx::eval(value);
  if (value.dtype() != mx::int32 || value.size() != 1) {
    throw std::invalid_argument(tensor_name + " must be one int32 value");
  }
  return static_cast<int>(value.data<int32_t>()[0]);
}

float scalar_float(const mixbench::NamedParameters& tensors, const std::string& tensor_name) {
  const std::vector<float> values = support::to_host_floats(tensors.at(tensor_name));
  if (values.size() != 1) {
    throw std::invalid_argument(tensor_name + " must be one float value");
  }
  return values[0];
}

mx::array tokens_on(const mixbench::NamedParameters& example, const mx::Device& device) {
  return mx::copy(example.at("example.tokens"), device);
}

}  // namespace

TEST_P(Gpt2Fixtures, should_match_eager_softmax_logits) {
  const FixtureParts fixture = split_fixture(load_fixture("gpt2_tiny_softmax.safetensors"));
  const int head_count = scalar_int(fixture.example, "example.head_count");
  const mixbench::ImportedGpt2 imported =
      mixbench::import_hugging_face_gpt2(fixture.hugging_face, head_count, GetParam());
  const mixbench::Gpt2ModelSpec spec{imported.architecture,
                                     std::make_shared<mixbench::softmax_attention::SoftmaxAttentionMixer>()};
  const std::vector<float> logits = support::to_host_floats(
      mixbench::gpt2_logits(spec, imported.parameters, tokens_on(fixture.example, GetParam()), {}, GetParam()));
  EXPECT_TRUE(support::is_close(logits, support::widen_to_double(support::to_host_floats(fixture.example.at("example.logits"))),
                                kLogitTolerance, kLogitTolerance))
      << kFixtureProvenanceHint;
}

TEST_P(Gpt2Fixtures, should_match_one_frozen_backbone_adamw_step) {
  const FixtureParts fixture = split_fixture(load_fixture("gpt2_tiny_adamw_step.safetensors"));
  const int head_count = scalar_int(fixture.example, "example.head_count");
  mixbench::ImportedGpt2 imported = mixbench::import_hugging_face_gpt2(fixture.hugging_face, head_count, GetParam());
  mixbench::OptimizerStepRequest request;
  request.spec.architecture = imported.architecture;
  request.spec.mixer = std::make_shared<mixbench::softmax_attention::SoftmaxAttentionMixer>();
  request.learning_rate = scalar_float(fixture.example, "example.learning_rate");
  request.weight_decay = scalar_float(fixture.example, "example.weight_decay");
  request.gradient_clip_norm = scalar_float(fixture.example, "example.gradient_clip_norm");
  request.adam_step_index = scalar_int(fixture.example, "example.adam_step_index");
  mixbench::OptimizerMoments moments;
  const mixbench::OptimizerStepOutcome outcome = mixbench::one_optimizer_step(
      imported.parameters, moments, {tokens_on(fixture.example, GetParam())}, request, {}, GetParam());
  EXPECT_NEAR(outcome.mean_loss, scalar_float(fixture.example, "example.loss"), kLossTolerance)
      << kFixtureProvenanceHint;
  ASSERT_FALSE(fixture.updated.empty());
  for (const auto& [parameter_name, expected] : fixture.updated) {
    EXPECT_TRUE(support::is_close(support::to_host_floats(imported.parameters.at(parameter_name)),
                                  support::widen_to_double(support::to_host_floats(expected)),
                                  kParameterAbsoluteTolerance, kParameterRelativeTolerance))
        << parameter_name;
  }
}

TEST_P(Gpt2Fixtures, should_match_all_pass_spectre_logits) {
  const FixtureParts fixture = split_fixture(load_fixture("gpt2_tiny_spectre.safetensors"));
  const int head_count = scalar_int(fixture.example, "example.head_count");
  mixbench::spectre::SpectreLayerConfig layer_config;
  layer_config.d_model = static_cast<int>(fixture.hugging_face.at("wte.weight").shape(1));
  layer_config.head_count = head_count;
  layer_config.n_fft = scalar_int(fixture.example, "example.n_fft");
  layer_config.gate_hidden_width = scalar_int(fixture.example, "example.gate_hidden");
  layer_config.causal_chunk_count = scalar_int(fixture.example, "example.causal_chunks");
  layer_config.gate_pooling = mixbench::spectre::GatePooling::CausalPrefixMean;
  const auto mixer =
      std::make_shared<mixbench::spectre::SpectreMixer>(mixbench::spectre::SpectreMethodSettings{layer_config, false});
  const mixbench::ImportedGpt2 transplanted =
      mixbench::transplant_mixers(fixture.hugging_face, head_count, *mixer, GetParam());
  const mixbench::Gpt2ModelSpec spec{transplanted.architecture, mixer};
  const std::vector<float> logits = support::to_host_floats(mixbench::gpt2_logits(
      spec, transplanted.parameters, tokens_on(fixture.example, GetParam()), {}, GetParam()));
  EXPECT_TRUE(support::is_close(logits, support::widen_to_double(support::to_host_floats(fixture.example.at("example.logits"))),
                                kLogitTolerance, kLogitTolerance))
      << kFixtureProvenanceHint;
}

TEST_P(Gpt2Fixtures, should_reject_a_fixture_that_still_contains_the_language_model_head) {
  FixtureParts fixture = split_fixture(load_fixture("gpt2_tiny_softmax.safetensors"));
  const int vocabulary = fixture.hugging_face.at("wte.weight").shape(0);
  const int d_model = fixture.hugging_face.at("wte.weight").shape(1);
  fixture.hugging_face.emplace("lm_head.weight", mx::zeros({vocabulary, d_model}, mx::float32));
  EXPECT_THROW(mixbench::import_hugging_face_gpt2(fixture.hugging_face, scalar_int(fixture.example, "example.head_count"),
                                                 GetParam()),
               std::invalid_argument);
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(Gpt2Fixtures);
