#include "mixbench/command_line.hpp"

#include <string>

namespace mixbench {

std::optional<ExperimentConfig> load_experiment_from_command(int argument_count, char** arguments,
                                                             std::ostream& usage_error) {
  const std::string program_name = argument_count > 0 && arguments[0] != nullptr ? arguments[0] : "spectre";
  if (argument_count != 3 || std::string(arguments[1]) != "--config") {
    usage_error << "usage: " << program_name << " --config <file.yaml>\n";
    return std::nullopt;
  }
  return load_experiment_config(arguments[2]);
}

}  // namespace mixbench
