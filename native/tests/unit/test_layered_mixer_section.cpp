// Parsing of `methods.layered`. The list is read as written, whatever its length: the check against a
// model's block count belongs to LayeredMixer, which is where the model is known.
#include "mixbench/layered_mixer_section.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string error_text_of(const std::string& section_yaml) {
  try {
    mixbench::parse_layered_mixer_section(section_yaml);
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  return "";
}

}  // namespace

TEST(LayeredMixerSection, should_return_the_names_in_block_order) {
  EXPECT_EQ(mixbench::parse_layered_mixer_section("layer_mixers: [caracal, softmax, sliding_window]\n"),
            (std::vector<std::string>{"caracal", "softmax", "sliding_window"}));
}

TEST(LayeredMixerSection, should_accept_a_list_of_any_positive_length) {
  for (const std::size_t list_length : {1U, 2U, 12U, 24U}) {
    std::string section_yaml = "layer_mixers:\n";
    for (std::size_t layer_index = 0; layer_index < list_length; ++layer_index) section_yaml += "  - softmax\n";
    EXPECT_EQ(mixbench::parse_layered_mixer_section(section_yaml).size(), list_length) << list_length;
  }
}

TEST(LayeredMixerSection, should_reject_an_empty_list_and_say_it_got_none) {
  const std::string message = error_text_of("layer_mixers: []\n");
  EXPECT_NE(message.find("at least one"), std::string::npos) << message;
  EXPECT_NE(message.find("got 0"), std::string::npos) << message;
}

TEST(LayeredMixerSection, should_reject_a_missing_or_non_list_layer_mixers) {
  EXPECT_NE(error_text_of("{}").find("layer_mixers"), std::string::npos);
  EXPECT_NE(error_text_of("layer_mixers: caracal\n").find("list"), std::string::npos);
}

TEST(LayeredMixerSection, should_reject_unknown_keys_naming_the_key) {
  const std::string message = error_text_of("layer_mixers: [softmax]\nwindow: 256\n");
  EXPECT_NE(message.find("'window'"), std::string::npos) << message;
  EXPECT_NE(message.find("methods.layered"), std::string::npos) << message;
}

TEST(LayeredMixerSection, should_reject_malformed_yaml_and_text_that_is_not_a_mapping) {
  EXPECT_NE(error_text_of("[1, 2").find("methods.layered"), std::string::npos);
  EXPECT_NE(error_text_of("softmax").find("must be a mapping"), std::string::npos);
}

TEST(LayeredMixerSection, should_reject_nesting_and_entries_that_are_not_names_saying_which_entry) {
  const std::string nested_message = error_text_of("layer_mixers: [softmax, softmax, layered]\n");
  EXPECT_NE(nested_message.find("itself"), std::string::npos) << nested_message;
  EXPECT_NE(nested_message.find("entry 2"), std::string::npos) << nested_message;
  const std::string not_a_name_message = error_text_of("layer_mixers: [softmax, [caracal]]\n");
  EXPECT_NE(not_a_name_message.find("entry 1"), std::string::npos) << not_a_name_message;
}
