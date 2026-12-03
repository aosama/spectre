#include "mixbench/mixer_registry.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/experiment_config.hpp"

namespace {

// `layered` needs twelve entries; only the names matter for building, so one alternating pair repeated is enough.
const char* const kLayeredSection =
    "layer_mixers: [caracal, softmax, caracal, softmax, caracal, softmax, caracal, softmax, caracal, softmax, caracal, softmax]\n";
const char* const kSlidingWindowSection = "window_size: 4\n";

const char* const kSpectreSection = R"(d_model: 8
head_count: 2
n_fft: 8
gate_hidden_width: 4
causal_chunk_count: 2
)";

}  // namespace

TEST(MixerRegistry, should_list_every_registered_mixer_in_a_stable_order) {
  EXPECT_EQ(mixbench::registered_mixer_names(),
            (std::vector<std::string>{"softmax", "spectre", "caracal", "layered", "hedgehog", "sliding_window", "gated_delta", "log_linear_gated_delta"}));
}

TEST(MixerRegistry, should_build_every_registered_mixer_under_its_own_name) {
  const mixbench::MethodSections method_sections = {
      {"spectre", kSpectreSection}, {"caracal", "d_model: 8\nhead_count: 2\n"}, {"layered", kLayeredSection}, {"hedgehog", "window_size: 64\n"}, {"sliding_window", kSlidingWindowSection}, {"gated_delta", "{}"}, {"log_linear_gated_delta", "{}"}};
  for (const std::string& mixer_name : mixbench::registered_mixer_names()) {
    EXPECT_EQ(mixbench::make_token_mixer(mixer_name, method_sections)->name(), mixer_name);
  }
}

TEST(MixerRegistry, should_reject_an_unknown_name_and_list_the_registered_ones) {
  try {
    mixbench::make_token_mixer("hyena", {});
    FAIL() << "an unregistered mixer must not build";
  } catch (const std::invalid_argument& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("hyena"), std::string::npos);
    EXPECT_NE(message.find("softmax, spectre, caracal, layered, hedgehog, sliding_window, gated_delta, log_linear_gated_delta"), std::string::npos);
  }
  EXPECT_THROW(mixbench::make_token_mixer("", {}), std::invalid_argument);
}

TEST(MixerRegistry, should_pass_the_sections_through_so_the_method_can_reject_them) {
  EXPECT_THROW(mixbench::make_token_mixer("spectre", {}), std::invalid_argument);
  EXPECT_THROW(mixbench::make_token_mixer("softmax", {{"softmax", "{}"}}), std::invalid_argument);
  EXPECT_THROW(mixbench::make_token_mixer("sliding_window", {}), std::invalid_argument);
  EXPECT_THROW(mixbench::make_token_mixer("gated_delta", {}), std::invalid_argument);
  EXPECT_THROW(mixbench::make_token_mixer("log_linear_gated_delta", {}), std::invalid_argument);
}

TEST(MixerRegistry, should_build_the_mixer_of_every_shipped_recipe) {
  // The recipes only name a mixer; this proves each name and its methods section build.
  for (const auto& recipe : std::filesystem::directory_iterator(MIXBENCH_CONFIG_DIR)) {
    const mixbench::ExperimentConfig experiment = mixbench::load_experiment_config(recipe.path());
    // A benchmark config names its mixers inside `scaling.cases` rather than a
    // single training/eval/leakage mixer, so it is not a recipe this test covers.
    if (!experiment.training && !experiment.evaluation && !experiment.leakage) {
      continue;
    }
    const std::string mixer_name = experiment.training     ? experiment.training->mixer_name
                                   : experiment.evaluation ? experiment.evaluation->mixer_name
                                                           : mixbench::require_leakage(experiment).mixer_name;
    EXPECT_EQ(mixbench::make_token_mixer(mixer_name, experiment.method_sections)->name(), mixer_name)
        << recipe.path().filename();
  }
}
