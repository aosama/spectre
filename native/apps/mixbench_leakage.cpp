#include <iostream>

#include "mixbench/command_line.hpp"
#include "mixbench/leakage_probe.hpp"

int main(int argc, char** argv) {
  try {
    const auto experiment = mixbench::load_experiment_from_command(argc, argv, std::cerr);
    if (!experiment) {
      return 2;
    }
    const mixbench::LeakageReport report = mixbench::run_leakage_probe(*experiment, std::cout);
    // Exit status 3 lets a script tell "the model leaks" from "the probe failed to run" (1).
    return mixbench::is_causal_consistent(report) ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
