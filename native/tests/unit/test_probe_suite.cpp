#include "mixbench/probe_suite.hpp"

#include <gtest/gtest.h>

namespace {

mixbench::ProbeSuiteConfig suite_for(const std::string& mixer_name, const std::string& checkpoint_path) {
  mixbench::ProbeSuiteConfig suite;
  suite.mixer_name = mixer_name;
  suite.checkpoint_path = checkpoint_path;
  return suite;
}

}  // namespace

TEST(ProbeSuite, should_treat_pretrained_softmax_without_a_checkpoint_as_the_teacher) {
  EXPECT_TRUE(mixbench::probe_subject_is_pretrained_teacher(suite_for("softmax", ""), {}));
  EXPECT_TRUE(mixbench::probe_subject_is_pretrained_teacher(suite_for("softmax", ""),
                                                            {{"sliding_window", "window_size: 64\n"}}))
      << "another method's section does not change the softmax subject";
}

// Before the fix the MQAR gate was applied to every subject, so a window model
// that cannot recall was reported as "probe not informative".
TEST(ProbeSuite, should_not_treat_a_converted_or_fine_tuned_or_redrawn_model_as_the_teacher) {
  EXPECT_FALSE(mixbench::probe_subject_is_pretrained_teacher(suite_for("sliding_window", ""), {}));
  EXPECT_FALSE(mixbench::probe_subject_is_pretrained_teacher(suite_for("hedgehog", ""), {}));
  EXPECT_FALSE(
      mixbench::probe_subject_is_pretrained_teacher(suite_for("softmax", "checkpoints/control.best.safetensors"), {}))
      << "a fine-tuned control is not the pretrained teacher";
  EXPECT_FALSE(mixbench::probe_subject_is_pretrained_teacher(
      suite_for("softmax", ""), {{"softmax", "attention_initialization: random_normal\n"}}))
      << "a re-drawn softmax (E0.2) is not the pretrained teacher";
}
