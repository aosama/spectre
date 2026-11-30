#include <iostream>

#include "mixbench/command_line.hpp"
#include "mixbench/perplexity.hpp"

int main(int argc, char** argv) {
  try {
    const auto experiment = mixbench::load_experiment_from_command(argc, argv, std::cerr);
    if (!experiment) {
      return 2;
    }
    const mixbench::PerplexityMeasurement measurement = mixbench::run_evaluation(*experiment, std::cout);
    std::cout << "perplexity " << measurement.perplexity << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
