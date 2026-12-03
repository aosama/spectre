// The LayeredMixer class: routing by layer, the all-layers rules for dropout and causality, and the
// check of its layer count against the model. Parsing `methods.layered` is covered by
// test_layered_mixer_section.cpp and the YAML-to-mixer path by test_layered_mixer_factory.cpp.
#include "mixbench/layered_mixer.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/caracal/caracal_mixer.hpp"
#include "mixbench/gpt2_model.hpp"
#include "mixbench/sliding_window_attention/sliding_window_attention.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/transplant.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class LayeredMixerTest : public support::DeviceTest {};

const char* const kCaracalSection = "d_model: 8\nhead_count: 2\n";
// Smaller than the 8 tokens of the tiny batch, so the window really cuts keys off.
const char* const kSlidingWindowSection = "window_size: 3\n";

std::shared_ptr<const mixbench::TokenMixer> make_caracal() {
  return mixbench::caracal::make_caracal_mixer({{"caracal", kCaracalSection}});
}

std::shared_ptr<const mixbench::TokenMixer> make_softmax() {
  return std::make_shared<mixbench::softmax_attention::SoftmaxAttentionMixer>();
}

std::shared_ptr<const mixbench::TokenMixer> make_sliding_window() {
  return mixbench::sliding_window_attention::make_sliding_window_mixer({{"sliding_window", kSlidingWindowSection}});
}

// A mixer that admits it is not causal, which the real mixers never do; it exists only so the
// "every layer must claim causality" rule can be seen to return false.
class NonCausalStubMixer : public mixbench::TokenMixer {
 public:
  std::string name() const override { return "non_causal_stub"; }
  void transplant_block(mixbench::NamedParameters&, int, const mixbench::Gpt2Architecture&,
                        mx::StreamOrDevice) const override {}
  mx::array mix(const mixbench::NamedParameters&, int, const mixbench::Gpt2Architecture&,
                const mx::array& normalized_hidden, const mixbench::Gpt2ForwardOptions&,
                mx::StreamOrDevice) const override {
    return normalized_hidden;
  }
  bool supports_attention_dropout() const override { return true; }
  bool claims_causality() const override { return false; }
};

std::shared_ptr<const mixbench::TokenMixer> make_non_causal_stub() { return std::make_shared<NonCausalStubMixer>(); }

support::TinyGpt2Shape two_layer_shape() {
  support::TinyGpt2Shape shape;
  shape.layer_count = 2;
  return shape;
}

std::vector<float> logits_of(const std::shared_ptr<const mixbench::TokenMixer>& mixer,
                             const support::TinyGpt2Shape& shape, const mx::Device& device) {
  const mixbench::ImportedGpt2 transplanted = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 11, device), shape.head_count, *mixer, device);
  const mixbench::Gpt2ModelSpec spec{transplanted.architecture, mixer};
  return support::to_host_floats(mixbench::gpt2_logits(
      spec, transplanted.parameters, support::tiny_token_batch(1, 8, shape.vocabulary_size, 5, device), {}, device));
}

std::shared_ptr<const mixbench::TokenMixer> layered_of(std::vector<std::shared_ptr<const mixbench::TokenMixer>> mixers) {
  return std::make_shared<mixbench::LayeredMixer>(std::move(mixers));
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(LayeredMixerTest);

TEST(LayeredMixerRules, should_reject_an_empty_or_null_layer_list_in_the_constructor) {
  EXPECT_THROW(mixbench::LayeredMixer(std::vector<std::shared_ptr<const mixbench::TokenMixer>>{}), std::invalid_argument);
  EXPECT_THROW(mixbench::LayeredMixer({make_caracal(), nullptr}), std::invalid_argument);
}

TEST(LayeredMixerRules, should_support_attention_dropout_only_when_every_layer_does) {
  EXPECT_TRUE(mixbench::LayeredMixer({make_softmax(), make_softmax()}).supports_attention_dropout());
  EXPECT_FALSE(mixbench::LayeredMixer({make_softmax(), make_caracal()}).supports_attention_dropout());
  EXPECT_FALSE(mixbench::LayeredMixer({make_caracal(), make_softmax()}).supports_attention_dropout());
}

TEST(LayeredMixerRules, should_claim_causality_only_when_every_layer_does) {
  EXPECT_TRUE(mixbench::LayeredMixer({make_softmax(), make_caracal()}).claims_causality());
  // The one non-causal layer must be found wherever it sits, first, last or alone.
  EXPECT_FALSE(mixbench::LayeredMixer({make_non_causal_stub(), make_softmax()}).claims_causality());
  EXPECT_FALSE(mixbench::LayeredMixer({make_softmax(), make_non_causal_stub()}).claims_causality());
  EXPECT_FALSE(mixbench::LayeredMixer({make_non_causal_stub()}).claims_causality());
}

TEST(LayeredMixerRules, should_name_itself_layered_and_expose_each_layers_mixer_in_block_order) {
  const mixbench::LayeredMixer mixer({make_caracal(), make_softmax(), make_sliding_window()});
  EXPECT_EQ(mixer.name(), "layered");
  ASSERT_EQ(mixer.layer_count(), 3);
  EXPECT_EQ(mixer.mixer_for_layer(0).name(), "caracal");
  EXPECT_EQ(mixer.mixer_for_layer(1).name(), "softmax");
  EXPECT_EQ(mixer.mixer_for_layer(2).name(), "sliding_window");
  EXPECT_THROW(mixer.mixer_for_layer(3), std::invalid_argument);
  EXPECT_THROW(mixer.mixer_for_layer(-1), std::invalid_argument);
}

TEST(LayeredMixerRules, should_want_a_teacher_calibration_only_when_some_layer_does) {
  const std::shared_ptr<const mixbench::TokenMixer> calibrated_caracal = mixbench::caracal::make_caracal_mixer(
      {{"caracal", std::string(kCaracalSection) + "output_calibration: least_squares\n"}});
  EXPECT_TRUE(mixbench::LayeredMixer({make_softmax(), calibrated_caracal}).wants_teacher_calibration());
  EXPECT_FALSE(mixbench::LayeredMixer({make_softmax(), make_caracal()}).wants_teacher_calibration());
  EXPECT_FALSE(mixbench::LayeredMixer({make_softmax()}).wants_teacher_calibration());
}

TEST_P(LayeredMixerTest, should_route_a_calibration_to_the_layers_own_mixer_and_reject_an_index_outside_the_list) {
  const support::TinyGpt2Shape shape = two_layer_shape();
  const mixbench::LayeredMixer mixer({mixbench::caracal::make_caracal_mixer(
                                          {{"caracal", std::string(kCaracalSection) + "output_calibration: least_squares\n"}}),
                                      make_softmax()});
  mixbench::ImportedGpt2 transplanted = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 4, GetParam()), shape.head_count, mixer, GetParam());
  const mixbench::NamedParameters before = transplanted.parameters;
  const mx::array mixer_input =
      support::to_device_array(support::random_float_values(6 * shape.d_model, 5), {1, 6, shape.d_model}, GetParam());
  const mx::array teacher_output =
      support::to_device_array(support::random_float_values(6 * shape.d_model, 6), {1, 6, shape.d_model}, GetParam());
  for (const int layer_index : {0, 1}) {
    mixer.calibrate_block(transplanted.parameters, layer_index, transplanted.architecture, mixer_input, teacher_output,
                          GetParam());
  }
  EXPECT_NE(support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.output_bias")),
            support::to_host_floats(before.at("blocks.0.mixer.output_bias")));
  EXPECT_EQ(support::to_host_floats(transplanted.parameters.at("blocks.1.mixer.output_bias")),
            support::to_host_floats(before.at("blocks.1.mixer.output_bias")));
  EXPECT_THROW(mixer.calibrate_block(transplanted.parameters, 2, transplanted.architecture, mixer_input, teacher_output,
                                     GetParam()),
               std::invalid_argument);
}

TEST_P(LayeredMixerTest, should_reject_mixing_a_layer_index_outside_the_list) {
  const mixbench::LayeredMixer mixer({make_caracal(), make_softmax()});
  const mixbench::Gpt2Architecture matching_architecture{16, 8, 8, 2, 2, 16};
  const mx::array hidden_states = mx::zeros({1, 4, 8}, mx::float32, GetParam());
  // The range check runs before any tensor is read, so empty parameters are enough to reach it.
  const mixbench::NamedParameters no_parameters;
  for (const int layer_index : {-1, 2, 12}) {
    try {
      mixer.mix(no_parameters, layer_index, matching_architecture, hidden_states, {}, GetParam());
      FAIL() << "layer_index " << layer_index << " must be rejected";
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(std::string(error.what()).find("outside the layered mixer"), std::string::npos) << error.what();
    }
  }
}

TEST_P(LayeredMixerTest, should_reject_mixing_in_a_model_whose_layer_count_differs_from_the_list) {
  const mixbench::LayeredMixer mixer({make_caracal(), make_softmax()});
  const mixbench::Gpt2Architecture twelve_block_architecture{16, 8, 8, 12, 2, 16};
  const mx::array hidden_states = mx::zeros({1, 4, 8}, mx::float32, GetParam());
  try {
    mixer.mix(mixbench::NamedParameters{}, 0, twelve_block_architecture, hidden_states, {}, GetParam());
    FAIL() << "a layer-count mismatch must be rejected at mix time too";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("lists 2 layers but the GPT-2 model has 12"), std::string::npos)
        << error.what();
  }
}

TEST_P(LayeredMixerTest, should_transplant_each_block_with_the_mixer_chosen_for_that_layer) {
  const support::TinyGpt2Shape shape = two_layer_shape();
  const mixbench::LayeredMixer mixer({make_caracal(), make_softmax()});
  const mixbench::ImportedGpt2 transplanted = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 3, GetParam()), shape.head_count, mixer, GetParam());
  EXPECT_NE(transplanted.parameters.find("blocks.0.mixer.gate_input_weight"), transplanted.parameters.end());
  EXPECT_EQ(transplanted.parameters.find("blocks.0.mixer.qkv_weight"), transplanted.parameters.end());
  EXPECT_NE(transplanted.parameters.find("blocks.1.mixer.qkv_weight"), transplanted.parameters.end());
  EXPECT_EQ(transplanted.parameters.find("blocks.1.mixer.gate_input_weight"), transplanted.parameters.end());
}

TEST_P(LayeredMixerTest, should_reproduce_a_plain_softmax_model_when_every_layer_is_softmax) {
  const support::TinyGpt2Shape shape = two_layer_shape();
  EXPECT_EQ(logits_of(layered_of({make_softmax(), make_softmax()}), shape, GetParam()),
            logits_of(make_softmax(), shape, GetParam()));
}

TEST_P(LayeredMixerTest, should_reproduce_a_plain_caracal_model_when_every_layer_is_caracal) {
  const support::TinyGpt2Shape shape = two_layer_shape();
  EXPECT_EQ(logits_of(layered_of({make_caracal(), make_caracal()}), shape, GetParam()),
            logits_of(make_caracal(), shape, GetParam()));
}

TEST_P(LayeredMixerTest, should_run_a_caracal_softmax_hybrid_to_finite_logits_that_differ_from_pure_softmax) {
  const support::TinyGpt2Shape shape = two_layer_shape();
  const std::vector<float> hybrid_logits = logits_of(layered_of({make_caracal(), make_softmax()}), shape, GetParam());
  for (const float logit : hybrid_logits) ASSERT_TRUE(std::isfinite(logit));
  EXPECT_NE(hybrid_logits, logits_of(make_softmax(), shape, GetParam()));
}

// Sliding window and softmax keep the same pretrained tensors, so every difference between the three
// models below comes from which keys each layer reads, which makes both comparisons meaningful.
TEST_P(LayeredMixerTest, should_run_a_window_softmax_hybrid_to_finite_logits_that_differ_from_both_pure_models) {
  const support::TinyGpt2Shape shape = two_layer_shape();
  const std::vector<float> hybrid_logits =
      logits_of(layered_of({make_sliding_window(), make_softmax()}), shape, GetParam());
  for (const float logit : hybrid_logits) ASSERT_TRUE(std::isfinite(logit));
  EXPECT_NE(hybrid_logits, logits_of(make_softmax(), shape, GetParam()));
  EXPECT_NE(hybrid_logits, logits_of(make_sliding_window(), shape, GetParam()));
}

TEST_P(LayeredMixerTest, should_reject_a_model_whose_layer_count_differs_from_the_list) {
  support::TinyGpt2Shape shape;
  shape.layer_count = 3;
  const mixbench::LayeredMixer mixer({make_caracal(), make_softmax()});
  const mixbench::NamedParameters hugging_face = support::make_tiny_hugging_face_weights(shape, 4, GetParam());
  try {
    mixbench::transplant_mixers(hugging_face, shape.head_count, mixer, GetParam());
    FAIL() << "a layer-count mismatch must be rejected";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("lists 2 layers"), std::string::npos);
  }
}
