#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>

#include "mlx_test_support.hpp"
#include "mixbench/affine.hpp"
#include "mixbench/mixer_comparison.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class MixerComparisonTest : public support::DeviceTest {};

struct TinySoftmaxModel {
  mixbench::Gpt2ModelSpec spec;
  mixbench::NamedParameters parameters;
};

TinySoftmaxModel two_layer_softmax_model(const mx::Device& device) {
  support::TinyGpt2Shape shape;
  shape.layer_count = 2;
  const mixbench::ImportedGpt2 imported = mixbench::import_hugging_face_gpt2(
      support::make_tiny_hugging_face_weights(shape, 13, device), shape.head_count, device);
  return TinySoftmaxModel{
      {imported.architecture, std::make_shared<mixbench::softmax_attention::SoftmaxAttentionMixer>()},
      imported.parameters};
}

}  // namespace

TEST_P(MixerComparisonTest, should_tap_every_block_and_leave_the_logits_bit_identical) {
  const TinySoftmaxModel model = two_layer_softmax_model(GetParam());
  const mx::array token_ids = support::tiny_token_batch(2, 8, 16, 3, GetParam());
  const mixbench::Gpt2TappedForward tapped =
      mixbench::gpt2_logits_with_mixer_taps(model.spec, model.parameters, token_ids, {}, GetParam());
  ASSERT_EQ(tapped.taps.mixer_inputs.size(), 2u);
  ASSERT_EQ(tapped.taps.mixer_outputs.size(), 2u);
  EXPECT_EQ(tapped.taps.mixer_inputs[1].shape(), (mx::Shape{2, 8, 8}));
  EXPECT_EQ(support::to_host_floats(tapped.logits),
            support::to_host_floats(mixbench::gpt2_logits(model.spec, model.parameters, token_ids, {}, GetParam())));
}

TEST_P(MixerComparisonTest, should_reproduce_the_tapped_output_when_teacher_forced_after_the_output_projection) {
  const TinySoftmaxModel model = two_layer_softmax_model(GetParam());
  const mx::array token_ids = support::tiny_token_batch(2, 8, 16, 4, GetParam());
  const mixbench::Gpt2TappedForward tapped =
      mixbench::gpt2_logits_with_mixer_taps(model.spec, model.parameters, token_ids, {}, GetParam());
  for (int layer_index = 0; layer_index < 2; ++layer_index) {
    const mx::array teacher_forced = mixbench::mixer_output_at(
        model.spec, model.parameters, layer_index, tapped.taps.mixer_inputs[static_cast<std::size_t>(layer_index)],
        mixbench::MixerComparisonPoint::AfterOutputProjection, GetParam());
    EXPECT_EQ(support::to_host_floats(teacher_forced),
              support::to_host_floats(tapped.taps.mixer_outputs[static_cast<std::size_t>(layer_index)]))
        << "layer " << layer_index;
  }
}

TEST_P(MixerComparisonTest, should_return_the_merged_heads_that_the_output_projection_maps_to_the_mixer_output) {
  const TinySoftmaxModel model = two_layer_softmax_model(GetParam());
  const mx::array mixer_input = support::to_device_array(support::random_float_values(2 * 5 * 8, 6), {2, 5, 8},
                                                         GetParam());
  const mx::array merged_heads = mixbench::mixer_output_at(
      model.spec, model.parameters, 1, mixer_input, mixbench::MixerComparisonPoint::BeforeOutputProjection, GetParam());
  const mx::array projected = mixbench::affine(merged_heads, model.parameters.at("blocks.1.mixer.output_weight"),
                                               model.parameters.at("blocks.1.mixer.output_bias"), GetParam());
  const mx::array mixer_output = mixbench::mixer_output_at(
      model.spec, model.parameters, 1, mixer_input, mixbench::MixerComparisonPoint::AfterOutputProjection, GetParam());
  EXPECT_TRUE(support::is_close(support::to_host_floats(projected),
                                support::widen_to_double(support::to_host_floats(mixer_output)), 1e-5, 1e-5));
  EXPECT_NE(support::to_host_floats(merged_heads), support::to_host_floats(mixer_output));
}

TEST_P(MixerComparisonTest, should_reject_matching_before_the_projection_for_a_mixer_without_one) {
  TinySoftmaxModel model = two_layer_softmax_model(GetParam());
  model.parameters.erase("blocks.0.mixer.output_weight");
  const mx::array mixer_input = mx::zeros({1, 4, 8}, mx::float32);
  EXPECT_THROW(mixbench::mixer_output_at(model.spec, model.parameters, 0, mixer_input,
                                         mixbench::MixerComparisonPoint::BeforeOutputProjection, GetParam()),
               std::invalid_argument);
}

TEST(MixerComparisonPoint, should_round_trip_the_yaml_names_and_reject_others) {
  EXPECT_EQ(mixbench::parse_mixer_comparison_point("before_output_projection"),
            mixbench::MixerComparisonPoint::BeforeOutputProjection);
  EXPECT_EQ(mixbench::mixer_comparison_point_name(mixbench::parse_mixer_comparison_point("after_output_projection")),
            "after_output_projection");
  EXPECT_THROW(mixbench::parse_mixer_comparison_point("per_head"), std::invalid_argument);
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(MixerComparisonTest);
