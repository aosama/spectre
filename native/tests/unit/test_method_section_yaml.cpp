// The parse-a-mapping and refuse-unknown-keys steps that hedgehog, sliding_window, softmax and layered
// share. Their own parser tests check each method's keys; these check the shared behavior and messages.
#include "mixbench/method_section_yaml.hpp"

#include <gtest/gtest.h>

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

#include <yaml-cpp/yaml.h>

namespace {

constexpr std::array<std::string_view, 2> kKnownKeys = {"window_size", "seed"};

std::string parse_error_text(const std::string& section_yaml) {
  try {
    mixbench::parse_method_section_mapping("demo", section_yaml);
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  return "";
}

std::string unknown_key_error_text(const std::string& section_yaml) {
  try {
    mixbench::reject_unknown_method_keys(mixbench::parse_method_section_mapping("demo", section_yaml), "demo",
                                         kKnownKeys);
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  return "";
}

}  // namespace

TEST(MethodSectionYaml, should_return_the_mapping_so_the_caller_can_read_its_keys) {
  const YAML::Node section = mixbench::parse_method_section_mapping("demo", "window_size: 64\nseed: 3\n");
  EXPECT_EQ(section["window_size"].as<int>(), 64);
  EXPECT_EQ(section["seed"].as<int>(), 3);
}

TEST(MethodSectionYaml, should_accept_an_empty_mapping) {
  EXPECT_TRUE(mixbench::parse_method_section_mapping("demo", "{}").IsMap());
}

TEST(MethodSectionYaml, should_reject_malformed_yaml_naming_the_section) {
  const std::string message = parse_error_text("window_size: [1, 2");
  EXPECT_NE(message.find("invalid YAML in methods.demo"), std::string::npos) << message;
}

TEST(MethodSectionYaml, should_reject_text_that_is_not_a_mapping_naming_the_section) {
  for (const char* not_a_mapping : {"pretrained", "[1, 2]", "", "42"}) {
    const std::string message = parse_error_text(not_a_mapping);
    EXPECT_NE(message.find("methods.demo must be a mapping"), std::string::npos) << "'" << not_a_mapping << "': " << message;
  }
}

TEST(MethodSectionYaml, should_accept_a_mapping_that_uses_only_known_keys) {
  EXPECT_EQ(unknown_key_error_text("window_size: 64\n"), "");
  EXPECT_EQ(unknown_key_error_text("seed: 1\nwindow_size: 2\n"), "");
  EXPECT_EQ(unknown_key_error_text("{}"), "");
}

TEST(MethodSectionYaml, should_reject_a_misspelled_key_naming_the_key_and_the_section) {
  const std::string message = unknown_key_error_text("window_sise: 64\n");
  EXPECT_NE(message.find("unknown key 'window_sise' in methods.demo"), std::string::npos) << message;
}

TEST(MethodSectionYaml, should_reject_an_unknown_key_even_when_known_keys_come_first) {
  EXPECT_NE(unknown_key_error_text("window_size: 64\nextra: 1\n").find("'extra'"), std::string::npos);
}

TEST(MethodSectionYaml, should_say_so_when_a_key_is_not_a_plain_name) {
  const std::string message = unknown_key_error_text("? [a, b]\n: 1\n");
  EXPECT_NE(message.find("(not a name)"), std::string::npos) << message;
}
