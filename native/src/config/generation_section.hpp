#pragma once

// Internal to src/config: experiment_config.cpp hands the `generation` mapping to this reader, as it
// does the `probes` and `distillation` mappings, so the section's keys and rules live in one file.

#include <yaml-cpp/yaml.h>

#include "mixbench/generation_config.hpp"

namespace mixbench {

// Throws std::invalid_argument naming the key for an unknown key, a missing required key, an empty
// prompt or model list, or a sampling block outside the rules documented in generation_config.hpp.
GenerationConfig read_generation_section(const YAML::Node& section);

}  // namespace mixbench
