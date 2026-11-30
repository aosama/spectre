#include <iostream>

#include "mixbench/command_line.hpp"
#include "mixbench/trainer.hpp"

int main(int argc, char** argv) {
  try {
    const auto experiment = mixbench::load_experiment_from_command(argc, argv, std::cerr);
    if (!experiment) {
      return 2;
    }
    const mixbench::TrainingReport report = mixbench::run_training(*experiment, std::cout);
    std::cout << "training stopped: " << report.stop_reason << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
