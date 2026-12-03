#pragma once

#include <limits>
#include <ostream>
#include <string>
#include <vector>

#include "mixbench/experiment_config.hpp"

namespace mixbench {

// What one stage did in this invocation (a resumed stage reports only its
// remaining steps). Losses are the logged, unscaled stage loss.
struct DistillationStageReport {
  std::string name;
  int completed_steps = 0;
  double first_loss = std::numeric_limits<double>::quiet_NaN();
  double last_loss = std::numeric_limits<double>::quiet_NaN();
  double max_loss = -std::numeric_limits<double>::infinity();
  double last_validation_perplexity = std::numeric_limits<double>::quiet_NaN();
  double last_validation_kl = std::numeric_limits<double>::quiet_NaN();
  double tokens_per_second = 0;
};

struct DistillationReport {
  int completed_steps = 0;   // global, including steps before a resume
  int total_steps = 0;
  std::string stop_reason;   // completed | signal | time budget | stop_after_steps
  std::vector<DistillationStageReport> stages;
};

// mixbench_distill's whole job (Issue #26): applies the compute section, loads
// teacher, student and token blocks, then runs the enabled stages in order,
// logging percent, elapsed and ETA at least every 5 s, tokens/s at every log
// step, and validating free-running perplexity and KL as configured. Writes the
// latest checkpoint every save_every_steps, at every stage end and on stop, and
// the student at each stage end.
DistillationReport run_distillation(const ExperimentConfig& experiment, std::ostream& output);

}  // namespace mixbench
