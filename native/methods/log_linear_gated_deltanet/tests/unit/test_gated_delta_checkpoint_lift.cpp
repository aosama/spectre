#include "mixbench/log_linear_gated_deltanet/gated_delta_checkpoint_lift.hpp"

#include <gtest/gtest.h>

#include <stdexcept>

#include "mixbench/gated_deltanet/gated_delta_mixer.hpp"
#include "mixbench/log_linear_gated_deltanet/log_linear_gated_delta_mixer.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/transplant.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace log_linear = mixbench::log_linear_gated_deltanet;

namespace {

mixbench::ImportedGpt2 tiny_model(const mixbench::TokenMixer& mixer) {
  support::TinyGpt2Shape shape;
  shape.layer_count = 2;
  return mixbench::transplant_mixers(support::make_tiny_hugging_face_weights(shape, 4, mx::Device::cpu), shape.head_count,
                                     mixer, mx::Device::cpu);
}

}  // namespace

TEST(GatedDeltaCheckpointLift, should_turn_an_e2_model_into_the_freshly_transplanted_e3_model) {
  mixbench::ImportedGpt2 lifted = tiny_model(mixbench::gated_deltanet::GatedDeltaMixer({}));
  const log_linear::LogLinearGatedDeltaSettings settings;
  log_linear::add_level_mix_to_gated_delta_model(lifted.parameters, lifted.architecture, settings, mx::Device::cpu);
  const mixbench::ImportedGpt2 transplanted = tiny_model(log_linear::LogLinearGatedDeltaMixer(settings));
  ASSERT_EQ(lifted.parameters.size(), transplanted.parameters.size());
  for (const auto& [name, tensor] : transplanted.parameters) {
    ASSERT_EQ(lifted.parameters.count(name), 1u) << name;
    EXPECT_EQ(support::to_host_floats(lifted.parameters.at(name)), support::to_host_floats(tensor)) << name;
  }
}

TEST(GatedDeltaCheckpointLift, should_refuse_a_model_of_another_mixer_or_one_already_lifted) {
  const log_linear::LogLinearGatedDeltaSettings settings;
  mixbench::ImportedGpt2 softmax = tiny_model(mixbench::softmax_attention::SoftmaxAttentionMixer());
  EXPECT_THROW(log_linear::add_level_mix_to_gated_delta_model(softmax.parameters, softmax.architecture, settings),
               std::invalid_argument);
  mixbench::ImportedGpt2 already_lifted = tiny_model(log_linear::LogLinearGatedDeltaMixer(settings));
  EXPECT_THROW(log_linear::add_level_mix_to_gated_delta_model(already_lifted.parameters, already_lifted.architecture, settings),
               std::invalid_argument);
  log_linear::LogLinearGatedDeltaSettings bad_chunk;
  bad_chunk.gated_delta.chunk_size = 12;
  mixbench::ImportedGpt2 e2 = tiny_model(mixbench::gated_deltanet::GatedDeltaMixer({}));
  EXPECT_THROW(log_linear::add_level_mix_to_gated_delta_model(e2.parameters, e2.architecture, bad_chunk), std::invalid_argument);
}

TEST(GatedDeltaCheckpointLift, should_write_the_lifted_copy_beside_the_e2_checkpoint) {
  EXPECT_EQ(log_linear::lifted_checkpoint_path("checkpoints/e2-gated-delta.stage-C.safetensors"),
            std::filesystem::path("checkpoints/e2-gated-delta.stage-C.log-linear.safetensors"));
  EXPECT_EQ(log_linear::lifted_checkpoint_path("model"), std::filesystem::path("model.log-linear"));
  EXPECT_THROW(log_linear::lifted_checkpoint_path(""), std::invalid_argument);
}
