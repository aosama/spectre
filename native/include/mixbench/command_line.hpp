#pragma once

#include <optional>
#include <ostream>

#include "mixbench/experiment_config.hpp"

namespace mixbench {

// Exactly two arguments: --config <file.yaml>. Prints usage and returns
// nullopt otherwise. A missing or invalid file throws, so the app can
// distinguish a usage mistake from a bad config.
std::optional<ExperimentConfig> load_experiment_from_command(int argument_count, char** arguments,
                                                             std::ostream& usage_error);

}  // namespace mixbench
