#pragma once

#include <string>
#include <vector>

#include "mixbench/method_sections.hpp"

namespace mixbench {

// The `generation` section, read by mixbench_generate. Perplexity is one number per model; reading what
// each model writes after the same prompt shows the owner what a perplexity gap looks like as text. The
// section reader lives in src/config/generation_section.cpp; the experiment loader hands it the node.

enum class SamplingStrategy { Greedy, TopK };

// `greedy` always takes the most likely next token. `top_k` draws from the k most likely tokens with
// probabilities softmax(logit / temperature), from a generator seeded by `GenerationConfig::seed`.
struct SamplingConfig {
  SamplingStrategy strategy = SamplingStrategy::Greedy;
  double temperature = 1.0;
  int top_k = 1;
};

// One model to compare: a registered mixer, with its checkpoint ("" means the Hugging Face weights
// transplanted to the mixer, no training).
struct GenerationModelConfig {
  std::string display_name;
  std::string mixer_name;
  std::string checkpoint_path;
  // The model's own `methods.<name>` sections. A name listed here replaces the top-level `methods.<name>`
  // for this model only; names it does not list come from the top-level section
  // (generation_method_sections in generation_models.hpp does the merge).
  MethodSections method_sections;
};

struct GenerationConfig {
  // GPT-2's vocab.json and merges.txt: prompts are encoded and continuations decoded with them.
  std::string vocabulary_path;
  std::string merges_path;
  std::vector<std::string> prompts;
  int max_new_tokens = 60;
  SamplingConfig sampling;
  int seed = 1;
  std::string output_path;
  std::vector<GenerationModelConfig> models;
};

}  // namespace mixbench
