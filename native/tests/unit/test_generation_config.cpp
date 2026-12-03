#include "mixbench/generation_config.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>

#include "mixbench/experiment_config.hpp"

namespace {

const std::string kTokenizerPaths =
    "vocabulary_path: weights/gpt2-tokenizer/vocab.json\nmerges_path: weights/gpt2-tokenizer/merges.txt\n";
const std::string kPrompts = "prompts: [\"The Eiffel Tower is\", \"Once upon a time\"]\n";
const std::string kGreedy = "sampling: {strategy: greedy}\n";
const std::string kOutput = "output_path: runs/generate/test.md\n";
const std::string kModels = R"(models:
  - {name: GPT-2 original, mixer: softmax, checkpoint_path: ""}
  - name: Window 64
    mixer: sliding_window
    checkpoint_path: ""
    methods:
      sliding_window: {window_size: 64}
)";

// The section is read from the experiment document's `generation` node, so each body is indented under it.
mixbench::GenerationConfig parse_generation(const std::string& section_body) {
  std::istringstream body_lines(section_body);
  std::string indented_body;
  for (std::string body_line; std::getline(body_lines, body_line);) {
    indented_body += "  " + body_line + "\n";
  }
  return mixbench::require_generation(mixbench::parse_experiment_config("generation:\n" + indented_body));
}

std::string complete_section_with(const std::string& sampling_text) {
  return kTokenizerPaths + kPrompts + sampling_text + kOutput + kModels;
}

}  // namespace

TEST(GenerationConfig, should_parse_a_greedy_comparison_with_defaults_and_per_model_methods) {
  const mixbench::GenerationConfig generation = parse_generation(complete_section_with(kGreedy));
  EXPECT_EQ(generation.prompts.size(), 2U);
  EXPECT_EQ(generation.prompts.at(0), "The Eiffel Tower is");
  EXPECT_EQ(generation.max_new_tokens, 60) << "60 new tokens is the documented default";
  EXPECT_EQ(generation.seed, 1);
  EXPECT_EQ(generation.sampling.strategy, mixbench::SamplingStrategy::Greedy);
  EXPECT_EQ(generation.output_path, "runs/generate/test.md");
  ASSERT_EQ(generation.models.size(), 2U);
  EXPECT_EQ(generation.models.at(0).display_name, "GPT-2 original");
  EXPECT_TRUE(generation.models.at(0).checkpoint_path.empty());
  EXPECT_TRUE(generation.models.at(0).method_sections.empty());
  EXPECT_EQ(generation.models.at(1).mixer_name, "sliding_window");
  ASSERT_TRUE(generation.models.at(1).method_sections.contains("sliding_window"));
  EXPECT_NE(generation.models.at(1).method_sections.at("sliding_window").find("window_size: 64"), std::string::npos);
}

TEST(GenerationConfig, should_parse_top_k_sampling_with_its_temperature_k_and_seed) {
  const mixbench::GenerationConfig generation = parse_generation(
      complete_section_with("sampling: {strategy: top_k, temperature: 0.8, top_k: 40}\nseed: 0\nmax_new_tokens: 1\n"));
  EXPECT_EQ(generation.sampling.strategy, mixbench::SamplingStrategy::TopK);
  EXPECT_DOUBLE_EQ(generation.sampling.temperature, 0.8);
  EXPECT_EQ(generation.sampling.top_k, 40);
  EXPECT_EQ(generation.seed, 0) << "seed 0 is a valid seed";
  EXPECT_EQ(generation.max_new_tokens, 1) << "one new token is the smallest valid request";
}

TEST(GenerationConfig, should_reject_missing_or_empty_prompts) {
  EXPECT_THROW(parse_generation(kTokenizerPaths + kGreedy + kOutput + kModels), std::invalid_argument);
  EXPECT_THROW(parse_generation(kTokenizerPaths + "prompts: []\n" + kGreedy + kOutput + kModels),
               std::invalid_argument);
  EXPECT_THROW(parse_generation(kTokenizerPaths + "prompts: [\"\"]\n" + kGreedy + kOutput + kModels),
               std::invalid_argument)
      << "an empty prompt has no token to continue from";
}

TEST(GenerationConfig, should_reject_a_missing_or_empty_model_list) {
  EXPECT_THROW(parse_generation(kTokenizerPaths + kPrompts + kGreedy + kOutput), std::invalid_argument);
  EXPECT_THROW(parse_generation(kTokenizerPaths + kPrompts + kGreedy + kOutput + "models: []\n"),
               std::invalid_argument);
}

TEST(GenerationConfig, should_reject_bad_sampling_blocks) {
  EXPECT_THROW(parse_generation(complete_section_with("")), std::invalid_argument) << "sampling is required";
  EXPECT_THROW(parse_generation(complete_section_with("sampling: greedy\n")), std::invalid_argument)
      << "sampling is a mapping with a strategy";
  EXPECT_THROW(parse_generation(complete_section_with("sampling: {strategy: beam}\n")), std::invalid_argument);
  EXPECT_THROW(parse_generation(complete_section_with("sampling: {strategy: greedy, temperature: 0.7}\n")),
               std::invalid_argument)
      << "a temperature greedy would ignore is refused";
  EXPECT_THROW(parse_generation(complete_section_with("sampling: {strategy: top_k, temperature: 0.8}\n")),
               std::invalid_argument);
  EXPECT_THROW(parse_generation(complete_section_with("sampling: {strategy: top_k, temperature: 0.8, top_k: 0}\n")),
               std::invalid_argument);
  EXPECT_THROW(parse_generation(complete_section_with("sampling: {strategy: top_k, temperature: 0, top_k: 5}\n")),
               std::invalid_argument);
  EXPECT_THROW(parse_generation(complete_section_with("sampling: {strategy: top_k, temperature: -1, top_k: 5}\n")),
               std::invalid_argument);
}

TEST(GenerationConfig, should_reject_unknown_keys_at_every_level) {
  EXPECT_THROW(parse_generation(complete_section_with(kGreedy) + "beam_width: 4\n"), std::invalid_argument);
  EXPECT_THROW(parse_generation(complete_section_with("sampling: {strategy: greedy, top_p: 0.9}\n")),
               std::invalid_argument);
  EXPECT_THROW(parse_generation(kTokenizerPaths + kPrompts + kGreedy + kOutput +
                                "models:\n  - {name: a, mixer: softmax, checkpoint_path: \"\", window: 3}\n"),
               std::invalid_argument);
}

TEST(GenerationConfig, should_reject_out_of_range_counts_and_seeds) {
  EXPECT_THROW(parse_generation(complete_section_with(kGreedy) + "max_new_tokens: 0\n"), std::invalid_argument);
  EXPECT_THROW(parse_generation(complete_section_with(kGreedy) + "seed: -1\n"), std::invalid_argument);
}

TEST(GenerationConfig, should_reject_model_entries_that_cannot_be_told_apart_or_built) {
  EXPECT_THROW(parse_generation(kTokenizerPaths + kPrompts + kGreedy + kOutput +
                                "models:\n  - {name: a, mixer: softmax, checkpoint_path: \"\"}\n"
                                "  - {name: a, mixer: softmax, checkpoint_path: \"\"}\n"),
               std::invalid_argument)
      << "two models with one name would share a heading";
  EXPECT_THROW(parse_generation(kTokenizerPaths + kPrompts + kGreedy + kOutput +
                                "models:\n  - {name: a, mixer: \"\", checkpoint_path: \"\"}\n"),
               std::invalid_argument);
  EXPECT_THROW(parse_generation(kTokenizerPaths + kPrompts + kGreedy + kOutput +
                                "models:\n  - {name: a, mixer: softmax}\n"),
               std::invalid_argument)
      << "checkpoint_path is required, empty or not, so a forgotten checkpoint is never silently zero-shot";
  EXPECT_THROW(parse_generation(kTokenizerPaths + kPrompts + kGreedy + kOutput +
                                "models:\n  - {name: a, mixer: softmax, checkpoint_path: \"\", methods: [x]}\n"),
               std::invalid_argument);
}

TEST(GenerationConfig, should_reject_missing_tokenizer_and_output_paths) {
  EXPECT_THROW(parse_generation(kPrompts + kGreedy + kOutput + kModels), std::invalid_argument);
  EXPECT_THROW(parse_generation(kTokenizerPaths + kPrompts + kGreedy + kModels), std::invalid_argument);
}

TEST(GenerationConfig, should_load_the_shipped_comparison_on_the_cpu_with_every_model_built_to_its_recipe) {
  const mixbench::ExperimentConfig experiment =
      mixbench::load_experiment_config(std::filesystem::path(MIXBENCH_CONFIG_DIR) / "generate-compare.yaml");
  EXPECT_EQ(experiment.compute.device, mixbench::ComputeDeviceKind::Cpu);
  const mixbench::GenerationConfig& generation = mixbench::require_generation(experiment);
  EXPECT_EQ(generation.prompts.size(), 4U);
  EXPECT_EQ(generation.max_new_tokens, 60);
  EXPECT_EQ(generation.sampling.strategy, mixbench::SamplingStrategy::Greedy);
  ASSERT_EQ(generation.models.size(), 6U);
  for (const mixbench::GenerationModelConfig& model_config : generation.models) {
    if (model_config.mixer_name != "softmax") {
      EXPECT_TRUE(model_config.method_sections.contains(model_config.mixer_name)) << model_config.display_name;
    }
  }
}

TEST(GenerationConfig, should_report_a_missing_generation_section_to_the_app) {
  const mixbench::ExperimentConfig experiment = mixbench::parse_experiment_config("compute:\n  device: cpu\n");
  EXPECT_FALSE(experiment.generation);
  EXPECT_THROW(mixbench::require_generation(experiment), std::invalid_argument);
}
