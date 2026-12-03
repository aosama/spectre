#include "mixbench/gated_deltanet/gated_delta_settings.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

namespace gated_deltanet = mixbench::gated_deltanet;

TEST(GatedDeltaSettings, should_apply_every_default_for_an_empty_mapping) {
  const gated_deltanet::GatedDeltaSettings settings = gated_deltanet::parse_gated_delta_method_section("{}");
  EXPECT_EQ(settings.chunk_size, 64);
  EXPECT_DOUBLE_EQ(settings.shortest_half_life_tokens, 16.0);
  EXPECT_DOUBLE_EQ(settings.longest_half_life_tokens, 1024.0);
  EXPECT_DOUBLE_EQ(settings.initial_write_strength, 0.5);
  EXPECT_DOUBLE_EQ(settings.initial_readout_scale, 1.0);
}

TEST(GatedDeltaSettings, should_read_every_key) {
  const gated_deltanet::GatedDeltaSettings settings = gated_deltanet::parse_gated_delta_method_section(
      "chunk_size: 1\nshortest_half_life_tokens: 8\nlongest_half_life_tokens: 8\ninitial_write_strength: 0.25\n"
      "initial_readout_scale: 2.5\n");
  EXPECT_EQ(settings.chunk_size, 1);
  EXPECT_DOUBLE_EQ(settings.shortest_half_life_tokens, 8.0);
  EXPECT_DOUBLE_EQ(settings.longest_half_life_tokens, 8.0);
  EXPECT_DOUBLE_EQ(settings.initial_write_strength, 0.25);
  EXPECT_DOUBLE_EQ(settings.initial_readout_scale, 2.5);
}

TEST(GatedDeltaSettings, should_reject_a_chunk_below_one) {
  EXPECT_THROW(gated_deltanet::parse_gated_delta_method_section("chunk_size: 0\n"), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::parse_gated_delta_method_section("chunk_size: -64\n"), std::invalid_argument);
}

TEST(GatedDeltaSettings, should_reject_an_empty_or_inverted_half_life_range) {
  EXPECT_THROW(gated_deltanet::parse_gated_delta_method_section("shortest_half_life_tokens: 0\n"), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::parse_gated_delta_method_section(
                   "shortest_half_life_tokens: 64\nlongest_half_life_tokens: 32\n"),
               std::invalid_argument);
  EXPECT_THROW(gated_deltanet::parse_gated_delta_method_section("longest_half_life_tokens: .inf\n"), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::parse_gated_delta_method_section("shortest_half_life_tokens: .nan\n"), std::invalid_argument);
}

TEST(GatedDeltaSettings, should_reject_a_write_strength_outside_the_open_unit_interval_and_a_bad_scale) {
  for (const char* write_strength : {"0", "1", "1.5", "-0.1"}) {
    EXPECT_THROW(gated_deltanet::parse_gated_delta_method_section(std::string("initial_write_strength: ") + write_strength),
                 std::invalid_argument)
        << write_strength;
  }
  EXPECT_THROW(gated_deltanet::parse_gated_delta_method_section("initial_readout_scale: 0\n"), std::invalid_argument);
}

TEST(GatedDeltaSettings, should_reject_unknown_and_mistyped_keys_and_non_mappings) {
  EXPECT_THROW(gated_deltanet::parse_gated_delta_method_section("chunk: 64\n"), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::parse_gated_delta_method_section("chunk_size: many\n"), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::parse_gated_delta_method_section("- chunk_size\n"), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::parse_gated_delta_method_section(""), std::invalid_argument);
}
