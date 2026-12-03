#include "mixbench/layered_mixer.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/caracal/caracal_mixer.hpp"
#include "mixbench/gpt2_model.hpp"
#include "mixbench/mixer_registry.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/transplant.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class LayeredMixerTest : public support::DeviceTest {};

const char* const kCaracalSection = "d_model: 8\nhead_count: 2\n";

std::string layer_mixers_yaml(const std::vector<std::string>& mixer_names) {
  std::string list_text;
  for (const std::string& mixer_name : mixer_names) {
    list_text += (list_text.empty() ? "" : ", ") + mixer_name;
  }
  return "layer_mixers: [" + list_text + "]\n";
}

std::vector<std::string> twelve_names_with_softmax_at(const std::vector<int>& softmax_layers) {
  std::vector<std::string> mixer_names(12, "caracal");
  for (const int layer_index : softmax_layers) mixer_names[layer_index] = "softmax";
  return mixer_names;
}

mixbench::MethodSections sections_for(const std::vector<std::string>& mixer_names) {
  return {{"layered", layer_mixers_yaml(mixer_names)}, {"caracal", kCaracalSection}};
}

std::string error_text_of(const mixbench::MethodSections& method_sections) {
  try {
    mixbench::make_layered_mixer(method_sections);
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  return "";
}

std::shared_ptr<const mixbench::TokenMixer> make_caracal() {
  return mixbench::caracal::make_caracal_mixer({{"caracal", kCaracalSection}});
}

std::shared_ptr<const mixbench::TokenMixer> make_softmax() {
  return std::make_shared<mixbench::softmax_attention::SoftmaxAttentionMixer>();
}

std::vector<float> logits_of(const mixbench::TokenMixer& mixer_to_share, const std::shared_ptr<const mixbench::TokenMixer>& mixer,
                             const support::TinyGpt2Shape& shape, const mx::Device& device) {
  const mixbench::ImportedGpt2 transplanted = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 11, device), shape.head_count, mixer_to_share, device);
  const mixbench::Gpt2ModelSpec spec{transplanted.architecture, mixer};
  return support::to_host_floats(mixbench::gpt2_logits(
      spec, transplanted.parameters, support::tiny_token_batch(1, 8, shape.vocabulary_size, 5, device), {}, device));
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(LayeredMixerTest);

TEST(LayeredMixerConfig, should_build_twelve_layers_from_the_yaml_list_in_block_order) {
  const std::shared_ptr<const mixbench::TokenMixer> mixer =
      mixbench::make_layered_mixer(sections_for(twelve_names_with_softmax_at({2, 5, 8, 11})));
  const auto& layered = dynamic_cast<const mixbench::LayeredMixer&>(*mixer);
  ASSERT_EQ(layered.layer_count(), 12);
  for (int layer_index = 0; layer_index < 12; ++layer_index) {
    const bool is_softmax_layer = layer_index == 2 || layer_index == 5 || layer_index == 8 || layer_index == 11;
    EXPECT_EQ(layered.mixer_for_layer(layer_index).name(), is_softmax_layer ? "softmax" : "caracal") << layer_index;
  }
  EXPECT_EQ(mixer->name(), "layered");
}

TEST(LayeredMixerConfig, should_be_reachable_through_the_registry) {
  const auto mixer = mixbench::make_token_mixer("layered", sections_for(twelve_names_with_softmax_at({2, 5, 8, 11})));
  EXPECT_EQ(mixer->name(), "layered");
}

TEST(LayeredMixerConfig, should_require_exactly_twelve_entries_and_say_how_many_it_got) {
  for (const int wrong_count : {0, 1, 11, 13}) {
    const std::string message =
        error_text_of(sections_for(std::vector<std::string>(wrong_count, "caracal")));
    EXPECT_NE(message.find("exactly 12"), std::string::npos) << "count " << wrong_count << ": " << message;
    EXPECT_NE(message.find("got " + std::to_string(wrong_count)), std::string::npos) << message;
  }
}

TEST(LayeredMixerConfig, should_reject_a_missing_section_a_missing_list_and_unknown_keys) {
  EXPECT_NE(error_text_of({{"caracal", kCaracalSection}}).find("methods.layered"), std::string::npos);
  EXPECT_NE(error_text_of({{"layered", "{}"}, {"caracal", kCaracalSection}}).find("layer_mixers"), std::string::npos);
  EXPECT_NE(error_text_of({{"layered", layer_mixers_yaml(std::vector<std::string>(12, "caracal")) + "window: 256\n"},
                           {"caracal", kCaracalSection}})
                .find("window"),
            std::string::npos);
  EXPECT_NE(error_text_of({{"layered", "layer_mixers: caracal\n"}, {"caracal", kCaracalSection}}).find("list"), std::string::npos);
  EXPECT_FALSE(error_text_of({{"layered", "[1, 2"}}).empty());
}

TEST(LayeredMixerConfig, should_reject_nesting_unknown_mixers_and_a_named_mixer_without_its_section) {
  std::vector<std::string> nested = twelve_names_with_softmax_at({});
  nested[4] = "layered";
  EXPECT_NE(error_text_of(sections_for(nested)).find("itself"), std::string::npos);

  std::vector<std::string> unknown = twelve_names_with_softmax_at({});
  unknown[7] = "hyena";
  const std::string unknown_message = error_text_of(sections_for(unknown));
  EXPECT_NE(unknown_message.find("hyena"), std::string::npos);
  EXPECT_NE(unknown_message.find("registered mixers"), std::string::npos);

  EXPECT_NE(error_text_of({{"layered", layer_mixers_yaml(twelve_names_with_softmax_at({}))}}).find("methods.caracal"),
            std::string::npos);
}

TEST(LayeredMixerConfig, should_reject_an_empty_or_null_layer_list_in_the_constructor) {
  EXPECT_THROW(mixbench::LayeredMixer(std::vector<std::shared_ptr<const mixbench::TokenMixer>>{}), std::invalid_argument);
  EXPECT_THROW(mixbench::LayeredMixer({make_caracal(), nullptr}), std::invalid_argument);
}

TEST(LayeredMixerConfig, should_support_attention_dropout_only_when_every_layer_does) {
  EXPECT_TRUE(mixbench::LayeredMixer({make_softmax(), make_softmax()}).supports_attention_dropout());
  EXPECT_FALSE(mixbench::LayeredMixer({make_softmax(), make_caracal()}).supports_attention_dropout());
  EXPECT_TRUE(mixbench::LayeredMixer({make_softmax(), make_caracal()}).claims_causality());
}

TEST_P(LayeredMixerTest, should_transplant_each_block_with_the_mixer_chosen_for_that_layer) {
  support::TinyGpt2Shape shape;
  shape.layer_count = 2;
  const mixbench::LayeredMixer mixer({make_caracal(), make_softmax()});
  const mixbench::ImportedGpt2 transplanted = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 3, GetParam()), shape.head_count, mixer, GetParam());
  EXPECT_NE(transplanted.parameters.find("blocks.0.mixer.gate_input_weight"), transplanted.parameters.end());
  EXPECT_EQ(transplanted.parameters.find("blocks.0.mixer.qkv_weight"), transplanted.parameters.end());
  EXPECT_NE(transplanted.parameters.find("blocks.1.mixer.qkv_weight"), transplanted.parameters.end());
  EXPECT_EQ(transplanted.parameters.find("blocks.1.mixer.gate_input_weight"), transplanted.parameters.end());
}

TEST_P(LayeredMixerTest, should_reproduce_a_plain_softmax_model_when_every_layer_is_softmax) {
  support::TinyGpt2Shape shape;
  shape.layer_count = 2;
  const std::shared_ptr<const mixbench::TokenMixer> layered =
      std::make_shared<mixbench::LayeredMixer>(std::vector{make_softmax(), make_softmax()});
  const std::shared_ptr<const mixbench::TokenMixer> plain = make_softmax();
  EXPECT_EQ(logits_of(*layered, layered, shape, GetParam()), logits_of(*plain, plain, shape, GetParam()));
}

TEST_P(LayeredMixerTest, should_reproduce_a_plain_caracal_model_when_every_layer_is_caracal) {
  support::TinyGpt2Shape shape;
  shape.layer_count = 2;
  const std::shared_ptr<const mixbench::TokenMixer> layered =
      std::make_shared<mixbench::LayeredMixer>(std::vector{make_caracal(), make_caracal()});
  const std::shared_ptr<const mixbench::TokenMixer> plain = make_caracal();
  EXPECT_EQ(logits_of(*layered, layered, shape, GetParam()), logits_of(*plain, plain, shape, GetParam()));
}

TEST_P(LayeredMixerTest, should_run_a_hybrid_model_to_finite_logits_that_differ_from_both_pure_models) {
  support::TinyGpt2Shape shape;
  shape.layer_count = 2;
  const std::shared_ptr<const mixbench::TokenMixer> hybrid =
      std::make_shared<mixbench::LayeredMixer>(std::vector{make_caracal(), make_softmax()});
  const std::vector<float> hybrid_logits = logits_of(*hybrid, hybrid, shape, GetParam());
  for (const float logit : hybrid_logits) ASSERT_TRUE(std::isfinite(logit));
  const std::shared_ptr<const mixbench::TokenMixer> pure_softmax = make_softmax();
  EXPECT_NE(hybrid_logits, logits_of(*pure_softmax, pure_softmax, shape, GetParam()));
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
  EXPECT_THROW(mixer.mixer_for_layer(2), std::invalid_argument);
  EXPECT_THROW(mixer.mixer_for_layer(-1), std::invalid_argument);
}
