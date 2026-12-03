// E0.2 (#25): parsing of the softmax mixer's `methods.softmax` section.
#include "mixbench/softmax_attention/softmax_settings.hpp"

#include <gtest/gtest.h>

#include <stdexcept>

#include "mixbench/softmax_attention/softmax_attention.hpp"

namespace softmax = mixbench::softmax_attention;

TEST(SoftmaxSettings, should_parse_both_initializations_and_a_seed) {
  EXPECT_EQ(softmax::parse_softmax_method_section("attention_initialization: pretrained\n").initialization,
            softmax::AttentionInitialization::Pretrained);
  const softmax::SoftmaxMethodSettings random_settings =
      softmax::parse_softmax_method_section("attention_initialization: random_normal\nseed: 7\n");
  EXPECT_EQ(random_settings.initialization, softmax::AttentionInitialization::RandomNormal);
  EXPECT_EQ(random_settings.seed, 7U);
}

TEST(SoftmaxSettings, should_reject_missing_unknown_and_malformed_entries) {
  EXPECT_THROW(softmax::parse_softmax_method_section("{}"), std::invalid_argument);
  EXPECT_THROW(softmax::parse_softmax_method_section("attention_initialization: xavier\n"), std::invalid_argument);
  EXPECT_THROW(softmax::parse_softmax_method_section("atention_initialization: random_normal\n"),
               std::invalid_argument);
  EXPECT_THROW(softmax::parse_softmax_method_section("attention_initialization: random_normal\nseed: -1\n"),
               std::invalid_argument);
  EXPECT_THROW(softmax::parse_softmax_method_section("attention_initialization: random_normal\nseed: lots\n"),
               std::invalid_argument);
  EXPECT_THROW(softmax::parse_softmax_method_section("pretrained"), std::invalid_argument);
}

TEST(SoftmaxSettings, should_keep_the_pretrained_mixer_when_no_section_is_given) {
  EXPECT_EQ(softmax::make_softmax_attention_mixer({})->name(), "softmax");
  EXPECT_EQ(softmax::make_softmax_attention_mixer({{"softmax", "attention_initialization: random_normal\n"}})->name(),
            "softmax");
}
