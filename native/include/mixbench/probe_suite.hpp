#pragma once

#include <ostream>
#include <string>

#include "mixbench/experiment_config.hpp"

namespace mixbench {

// What the suite concluded, for the app's exit status. The text report and CSV files are written to the
// configured output directory and the Markdown is also printed.
struct ProbeSuiteOutcome {
  // False only when an induction negative control was configured and the probe failed to separate the
  // passing length from the failing one: the numbers of this run must not be trusted.
  bool induction_control_held = true;
  // False when MQAR was run and the accuracy at the informative pair count was below its floor.
  bool mqar_informative = true;
  std::string markdown;
};

// Applies the compute section, loads the subject model (a checkpoint, or Hugging Face weights
// transplanted to the mixer), runs the probes the `probes` section asks for and writes
// induction.csv, mqar.csv, position_loss.csv and probes.md into its output directory.
ProbeSuiteOutcome run_probe_suite(const ExperimentConfig& experiment, std::ostream& output);

}  // namespace mixbench
