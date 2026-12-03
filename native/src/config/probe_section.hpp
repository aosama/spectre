#pragma once

// Internal to src/config: experiment_config.cpp hands the `probes` mapping to
// this reader, as it does the `distillation` mapping, so the section is parsed
// once from the node and its errors keep their YAML context.

#include <yaml-cpp/yaml.h>

#include "mixbench/probe_config.hpp"

namespace mixbench {

// Throws std::invalid_argument naming the key for an unknown key, a missing
// required key, or a value outside the rules documented in probe_config.hpp.
ProbeSuiteConfig read_probe_suite_section(const YAML::Node& section);

}  // namespace mixbench
