#pragma once

#include <optional>
#include <string>
#include <vector>

namespace mixbench {

// The `probes` section, read by mixbench_probes (#25, E0.4). The closeness probes ask what a model
// can do that its perplexity hides: copy a repeated random string (induction), look up values bound
// to keys (multi-query associative recall), and where in the context its loss and its distance from
// a reference model sit. Each probe is its own optional subsection, so a run asks only for the ones
// it wants. The section parser lives in probe_config.cpp so the shared experiment loader only
// forwards the text, as it does for `methods`.

// A built-in negative control: a model whose window cannot span `failing_repeat_length` must score
// below `top1_threshold` there and at or above it at `passing_repeat_length`. If the probe cannot
// tell those apart, its numbers mean nothing.
struct InductionControlConfig {
  int passing_repeat_length = 0;
  int failing_repeat_length = 0;
  double top1_threshold = 0.5;
};

struct InductionProbeConfig {
  int sequence_count = 0;
  std::vector<int> repeat_lengths;
  int micro_batch = 0;
  int bos_token_id = 0;
  std::optional<InductionControlConfig> control = std::nullopt;
};

struct MqarProbeConfig {
  std::vector<int> pair_counts;
  int max_queries = 0;
  int sequence_count = 0;
  int micro_batch = 0;
  int bos_token_id = 0;
  // The probe is informative only if the model reaches `informative_accuracy_floor` with
  // `informative_pair_count` pairs; below that the report says so instead of drawing conclusions.
  int informative_pair_count = 0;
  double informative_accuracy_floor = 0.5;
};

// A softmax-attention model to measure the subject's logits against: pretrained GPT-2 (empty
// checkpoint path) or a trained control checkpoint.
struct ReferenceModelConfig {
  std::string label;
  std::string checkpoint_path;
};

struct PositionLossProbeConfig {
  std::string split;
  int block_count = 0;
  int micro_batch = 0;
  // Exclusive upper edges of the position buckets: [64, 256, 1024] gives 0-63, 64-255, 256-1023.
  std::vector<int> bucket_edges;
  std::vector<ReferenceModelConfig> references;
};

struct ProbeSuiteConfig {
  // The subject model: a registered mixer, with its checkpoint (empty means Hugging Face weights transplanted).
  std::string mixer_name;
  std::string checkpoint_path;
  int seed = 0;
  std::string output_directory;
  std::optional<InductionProbeConfig> induction = std::nullopt;
  std::optional<MqarProbeConfig> mqar = std::nullopt;
  std::optional<PositionLossProbeConfig> position_loss = std::nullopt;
};

// Parses the text of the `probes` mapping. Unknown keys, missing keys and out-of-range values throw
// std::invalid_argument naming the key. A suite with no probe subsection is rejected: it would do nothing.
ProbeSuiteConfig parse_probe_suite_section(const std::string& section_yaml);

}  // namespace mixbench
