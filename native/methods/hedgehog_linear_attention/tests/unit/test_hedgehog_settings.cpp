#include "mixbench/hedgehog_linear_attention/hedgehog_settings.hpp"

#include <gtest/gtest.h>

#include <stdexcept>

namespace hedgehog = mixbench::hedgehog_linear_attention;

TEST(HedgehogSettings, should_apply_defaults_when_only_the_window_is_given) {
  const hedgehog::HedgehogSettings settings = hedgehog::parse_hedgehog_method_section("window_size: 64\n");
  EXPECT_EQ(settings.window_size, 64);
  EXPECT_EQ(settings.sink_token_count, 0);
  EXPECT_EQ(settings.feature_map_initialization, hedgehog::FeatureMapInitialization::Kaiming);
  EXPECT_DOUBLE_EQ(settings.window_gate_initial_value, 0.1);
}

TEST(HedgehogSettings, should_read_every_key) {
  const hedgehog::HedgehogSettings settings = hedgehog::parse_hedgehog_method_section(
      "window_size: 1\nsink_tokens: 4\nfeature_map_init: identity\nwindow_gate_initial_value: 0.5\n");
  EXPECT_EQ(settings.window_size, 1);
  EXPECT_EQ(settings.sink_token_count, 4);
  EXPECT_EQ(settings.feature_map_initialization, hedgehog::FeatureMapInitialization::Identity);
  EXPECT_DOUBLE_EQ(settings.window_gate_initial_value, 0.5);
}

TEST(HedgehogSettings, should_reject_a_window_below_one) {
  EXPECT_THROW(hedgehog::parse_hedgehog_method_section("window_size: 0\n"), std::invalid_argument);
  EXPECT_THROW(hedgehog::parse_hedgehog_method_section("window_size: -64\n"), std::invalid_argument);
  EXPECT_NO_THROW(hedgehog::parse_hedgehog_method_section("window_size: 1\n"));
}

TEST(HedgehogSettings, should_accept_zero_sinks_and_reject_a_negative_or_non_integer_sink_count) {
  EXPECT_EQ(hedgehog::parse_hedgehog_method_section("window_size: 8\nsink_tokens: 0\n").sink_token_count, 0);
  EXPECT_THROW(hedgehog::parse_hedgehog_method_section("window_size: 8\nsink_tokens: -1\n"), std::invalid_argument);
  EXPECT_THROW(hedgehog::parse_hedgehog_method_section("window_size: 8\nsink_tokens: some\n"), std::invalid_argument);
  hedgehog::HedgehogSettings settings;
  settings.sink_token_count = -4;
  EXPECT_THROW(hedgehog::validate_hedgehog_settings(settings), std::invalid_argument);
}

TEST(HedgehogSettings, should_reject_a_gate_value_outside_the_open_unit_interval) {
  EXPECT_THROW(hedgehog::parse_hedgehog_method_section("window_size: 8\nwindow_gate_initial_value: 0\n"), std::invalid_argument);
  EXPECT_THROW(hedgehog::parse_hedgehog_method_section("window_size: 8\nwindow_gate_initial_value: 1\n"), std::invalid_argument);
  EXPECT_THROW(hedgehog::parse_hedgehog_method_section("window_size: 8\nwindow_gate_initial_value: 1.5\n"), std::invalid_argument);
}

TEST(HedgehogSettings, should_reject_missing_unknown_and_mistyped_keys) {
  EXPECT_THROW(hedgehog::parse_hedgehog_method_section("feature_map_init: kaiming\n"), std::invalid_argument);
  EXPECT_THROW(hedgehog::parse_hedgehog_method_section("window_size: 8\nwindow: 8\n"), std::invalid_argument);
  EXPECT_THROW(hedgehog::parse_hedgehog_method_section("window_size: many\n"), std::invalid_argument);
  EXPECT_THROW(hedgehog::parse_hedgehog_method_section("window_size: 8\nfeature_map_init: xavier\n"), std::invalid_argument);
  EXPECT_THROW(hedgehog::parse_hedgehog_method_section("- window_size\n"), std::invalid_argument);
  EXPECT_THROW(hedgehog::parse_hedgehog_method_section(""), std::invalid_argument);
}
