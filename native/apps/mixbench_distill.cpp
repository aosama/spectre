#include <iostream>

#include "mixbench/command_line.hpp"
#include "mixbench/distillation_runner.hpp"

int main(int argc, char** argv) {
  try {
    const auto experiment = mixbench::load_experiment_from_command(argc, argv, std::cerr);
    if (!experiment) {
      return 2;
    }
    // Issue #26: the staged distillation protocol of the config's `distillation` section.
    const mixbench::DistillationReport report = mixbench::run_distillation(*experiment, std::cout);
    std::cout << "distillation stopped: " << report.stop_reason << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
