#pragma once

#include <ostream>
#include <string>

#include "mixbench/experiment_config.hpp"

namespace mixbench {

// mixbench_generate's whole job: applies the compute section, encodes every prompt with GPT-2's BPE,
// builds each listed model in turn (generation_models.hpp), lets it continue every prompt
// (text_generation.hpp), decodes the new tokens, and writes the comparison as Markdown to
// generation.output_path (creating its folder) and to `output`. Progress, elapsed time and ETA go to
// `output` at least every five seconds. Returns the Markdown.
std::string run_text_generation(const ExperimentConfig& experiment, std::ostream& output);

}  // namespace mixbench
