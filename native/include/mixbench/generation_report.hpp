#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "mixbench/generation_config.hpp"

namespace mixbench {

// What one model wrote after one prompt, already decoded to display text (valid UTF-8).
struct ModelContinuation {
  std::string model_name;
  std::string continuation_text;
  int generated_token_count = 0;
  bool stopped_at_context_limit = false;
};

struct PromptComparison {
  std::string prompt_text;
  // In the order the config lists the models.
  std::vector<ModelContinuation> continuations;
};

struct GenerationReport {
  // Lines of the "Setup" list: sampling, device, and one line per model saying what it is.
  std::vector<std::string> setup_lines;
  std::vector<PromptComparison> prompt_comparisons;
};

// The Markdown the owner reads: a setup list, then per prompt each model's text as a quote, the prompt
// in bold followed by the continuation, so the models can be compared by reading down the page. Model
// text is escaped (escape_markdown_text) so that "<|endoftext|>", a stray "*" or a line starting with "#"
// shows as written instead of turning into HTML or formatting.
std::string generation_markdown(const GenerationReport& report);

// Backslash-escapes the ASCII punctuation Markdown could act on (CommonMark allows any of it to be
// escaped), and leaves every other character as it is.
std::string escape_markdown_text(std::string_view display_text);

// "greedy, at most 60 new tokens" or "top-k (k = 40, temperature 0.8, seed 1), at most 60 new tokens".
std::string sampling_description(const SamplingConfig& sampling, int max_new_tokens, int seed);

// "`hedgehog`, checkpoint `checkpoints/x.safetensors`" or "`softmax`, GPT-2 weights transplanted, no training".
std::string model_description(const GenerationModelConfig& model_config);

}  // namespace mixbench
