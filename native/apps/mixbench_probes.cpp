#include <iostream>

#include "mixbench/command_line.hpp"
#include "mixbench/probe_suite.hpp"

// #25 E0.4: the closeness probes (induction, MQAR, per-position loss and logit KL) on one model.
// Exit status 0: probes ran; 3: a configured negative control failed, so the numbers must not be
// trusted; 1: the suite could not run; 2: usage. An MQAR curve that is not informative is stated in
// the report and exits 0, because it is a finding about the model, not a failed run.
int main(int argc, char** argv) {
  try {
    const auto experiment = mixbench::load_experiment_from_command(argc, argv, std::cerr);
    if (!experiment) {
      return 2;
    }
    const mixbench::ProbeSuiteOutcome outcome = mixbench::run_probe_suite(*experiment, std::cout);
    return outcome.induction_control_held ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
