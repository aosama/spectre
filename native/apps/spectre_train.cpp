#include <iostream>

#include <mlx/mlx.h>

#include "spectre/command_line.hpp"
#include "spectre/trainer.hpp"

int main(int argc, char** argv) {
  try {
    const auto experiment = spectre::load_experiment_from_command(argc, argv, std::cerr);
    if (!experiment) {
      return 2;
    }
    spectre::apply_compute_config(*experiment);
    const spectre::TrainingReport report = spectre::run_training(*experiment, std::cout);
    std::cout << "training stopped: " << report.stop_reason << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
