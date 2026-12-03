#pragma once

// Internal to src/config: experiment_config.cpp hands the `distillation`
// mapping to this reader, which owns the section's keys and rules.

#include <yaml-cpp/yaml.h>

#include "mixbench/distillation_config.hpp"

namespace mixbench {

// Throws std::invalid_argument for an unknown key, a missing required key, or a
// value outside the rules documented in distillation_config.hpp.
DistillationConfig read_distillation_section(const YAML::Node& section);

}  // namespace mixbench
