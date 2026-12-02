#include <iostream>

#include "mixbench/command_line.hpp"
#include "mixbench/scaling_benchmark.hpp"

int main(int argc, char** argv) {
  try {
    const auto experiment = mixbench::load_experiment_from_command(argc, argv, std::cerr);
    if (!experiment) {
      return 2;  // bad invocation, not a measurement outcome
    }
    // The sweep times forward + backward at growing lengths, then writes
    // scaling.csv and scaling.md and prints the slope summary.
    mixbench::run_scaling_benchmark(*experiment, std::cout);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
