#pragma once

#include <optional>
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
  // Set only when MQAR ran on the pretrained softmax teacher, the one model the informative gate is
  // defined on: false when its accuracy at the informative pair count was below the floor.
  std::optional<bool> mqar_informative;
  std::string markdown;
};

// True when the probe subject is pretrained GPT-2 itself: the softmax mixer, no checkpoint, and no
// `methods.softmax` section (which can re-draw the attention, E0.2). A section that asks for the
// pretrained weights explicitly is treated as not-the-teacher too: the suite does not parse another
// method's settings, and the cost of that conservative answer is only a report without the gate.
bool probe_subject_is_pretrained_teacher(const ProbeSuiteConfig& suite, const MethodSections& method_sections);

// Applies the compute section, loads the subject model (a checkpoint, or Hugging Face weights
// transplanted to the mixer), runs the probes the `probes` section asks for and writes
// induction.csv, mqar.csv, position_loss.csv and probes.md into its output directory. Throws
// std::runtime_error when an output file cannot be written.
ProbeSuiteOutcome run_probe_suite(const ExperimentConfig& experiment, std::ostream& output);

}  // namespace mixbench
