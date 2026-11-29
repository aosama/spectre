#include <iostream>

#include <mlx/mlx.h>

#include "spectre/command_line.hpp"
#include "spectre/perplexity.hpp"

int main(int argc, char** argv) {
  try {
    const auto experiment = spectre::load_experiment_from_command(argc, argv, std::cerr);
    if (!experiment) {
      return 2;
    }
    spectre::apply_compute_config(*experiment);
    const spectre::PerplexityMeasurement measurement = spectre::run_evaluation(*experiment, std::cout);
    std::cout << "perplexity " << measurement.perplexity << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
