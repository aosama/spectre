// The YAML-to-mixer path of `layered`: sections in, a LayeredMixer out, then a real forward pass.
// The list length is deliberately not tied to GPT-2 small's 12 blocks; a mismatch with the model is
// reported when the model is met, at transplant time.
#include "mixbench/layered_mixer_factory.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/gpt2_model.hpp"
#include "mixbench/layered_mixer.hpp"
#include "mixbench/mixer_registry.hpp"
#include "mixbench/transplant.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class LayeredMixerFactory : public support::DeviceTest {};

const char* const kCaracalSection = "d_model: 8\nhead_count: 2\n";
const char* const kSlidingWindowSection = "window_size: 3\n";

std::string layer_mixers_yaml(const std::vector<std::string>& mixer_names) {
  std::string list_text;
  for (const std::string& mixer_name : mixer_names) {
    list_text += (list_text.empty() ? "" : ", ") + mixer_name;
  }
  return "layer_mixers: [" + list_text + "]\n";
}

mixbench::MethodSections sections_for(const std::vector<std::string>& mixer_names) {
  return {{"layered", layer_mixers_yaml(mixer_names)},
          {"caracal", kCaracalSection},
          {"sliding_window", kSlidingWindowSection}};
}

std::string error_text_of(const mixbench::MethodSections& method_sections) {
  try {
    mixbench::make_layered_mixer(method_sections);
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  return "";
}

std::vector<float> logits_of(const std::shared_ptr<const mixbench::TokenMixer>& mixer,
                             const support::TinyGpt2Shape& shape, const mx::Device& device) {
  const mixbench::ImportedGpt2 transplanted = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 11, device), shape.head_count, *mixer, device);
  const mixbench::Gpt2ModelSpec spec{transplanted.architecture, mixer};
  return support::to_host_floats(mixbench::gpt2_logits(
      spec, transplanted.parameters, support::tiny_token_batch(1, 8, shape.vocabulary_size, 5, device), {}, device));
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(LayeredMixerFactory);

TEST(LayeredMixerFactoryConfig, should_build_each_layer_from_the_yaml_list_in_block_order) {
  std::vector<std::string> twelve_names(12, "caracal");
  for (const int softmax_layer : {2, 5, 8, 11}) twelve_names[softmax_layer] = "softmax";
  const std::shared_ptr<const mixbench::TokenMixer> mixer = mixbench::make_layered_mixer(sections_for(twelve_names));
  const auto& layered = dynamic_cast<const mixbench::LayeredMixer&>(*mixer);
  ASSERT_EQ(layered.layer_count(), 12);
  for (int layer_index = 0; layer_index < 12; ++layer_index) {
    EXPECT_EQ(layered.mixer_for_layer(layer_index).name(), twelve_names[layer_index]) << layer_index;
  }
  EXPECT_EQ(mixer->name(), "layered");
}

TEST(LayeredMixerFactoryConfig, should_be_reachable_through_the_registry) {
  const auto mixer = mixbench::make_token_mixer("layered", sections_for({"caracal", "softmax"}));
  EXPECT_EQ(mixer->name(), "layered");
}

TEST(LayeredMixerFactoryConfig, should_build_a_list_of_any_length_instead_of_insisting_on_twelve) {
  for (const int list_length : {1, 2, 11, 13}) {
    const std::shared_ptr<const mixbench::TokenMixer> mixer =
        mixbench::make_layered_mixer(sections_for(std::vector<std::string>(list_length, "softmax")));
    EXPECT_EQ(dynamic_cast<const mixbench::LayeredMixer&>(*mixer).layer_count(), list_length);
  }
}

TEST(LayeredMixerFactoryConfig, should_reject_an_empty_list_and_a_missing_section) {
  EXPECT_NE(error_text_of(sections_for({})).find("at least one"), std::string::npos);
  EXPECT_NE(error_text_of({{"caracal", kCaracalSection}}).find("methods.layered"), std::string::npos);
}

TEST(LayeredMixerFactoryConfig, should_reject_nesting_unknown_mixers_and_a_named_mixer_without_its_section) {
  EXPECT_NE(error_text_of(sections_for({"softmax", "layered"})).find("itself"), std::string::npos);

  const std::string unknown_message = error_text_of(sections_for({"softmax", "hyena"}));
  EXPECT_NE(unknown_message.find("hyena"), std::string::npos);
  EXPECT_NE(unknown_message.find("registered mixers"), std::string::npos);

  EXPECT_NE(error_text_of({{"layered", layer_mixers_yaml({"caracal", "softmax"})}}).find("methods.caracal"),
            std::string::npos);
}

TEST_P(LayeredMixerFactory, should_run_a_two_block_model_from_a_two_name_yaml_list) {
  support::TinyGpt2Shape shape;
  shape.layer_count = 2;
  const std::shared_ptr<const mixbench::TokenMixer> mixer =
      mixbench::make_layered_mixer(sections_for({"caracal", "softmax"}));
  for (const float logit : logits_of(mixer, shape, GetParam())) ASSERT_TRUE(std::isfinite(logit));
}

// The shape of the shipped train-caracal-hybrid config: Fourier blocks interleaved with sliding-window
// attention blocks, here two blocks long so it fits the tiny model.
TEST_P(LayeredMixerFactory, should_run_the_shipped_non_softmax_plus_sliding_window_shape_from_yaml) {
  support::TinyGpt2Shape shape;
  shape.layer_count = 2;
  const std::shared_ptr<const mixbench::TokenMixer> mixer =
      mixbench::make_layered_mixer(sections_for({"caracal", "sliding_window"}));
  const std::vector<float> hybrid_logits = logits_of(mixer, shape, GetParam());
  for (const float logit : hybrid_logits) ASSERT_TRUE(std::isfinite(logit));
  const std::shared_ptr<const mixbench::TokenMixer> swapped =
      mixbench::make_layered_mixer(sections_for({"sliding_window", "caracal"}));
  EXPECT_NE(hybrid_logits, logits_of(swapped, shape, GetParam()));
}

TEST_P(LayeredMixerFactory, should_report_a_list_that_does_not_match_the_model_at_transplant_time) {
  support::TinyGpt2Shape shape;
  shape.layer_count = 2;
  const std::shared_ptr<const mixbench::TokenMixer> twelve_name_mixer =
      mixbench::make_layered_mixer(sections_for(std::vector<std::string>(12, "softmax")));
  try {
    logits_of(twelve_name_mixer, shape, GetParam());
    FAIL() << "a 12-name list on a 2-block model must be rejected";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("lists 12 layers but the GPT-2 model has 2"), std::string::npos)
        << error.what();
  }
}
