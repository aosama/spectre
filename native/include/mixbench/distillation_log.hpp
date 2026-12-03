#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "mixbench/distillation_stage_plan.hpp"
#include "mixbench/distillation_step.hpp"
#include "mixbench/distillation_validation.hpp"

namespace mixbench {

// Text for distillation's log lines, kept apart from the loop that decides
// when to print them.

// Training tokens per second of optimizer-step time. Every run measures this
// before committing to a budget (Issue #26: softmax runs at about half R5's
// 19M tokens/h, so budgets must come from a measurement, not the issue). Only
// step time counts, so validation and checkpoint writes do not lower the rate.
class ThroughputMeter {
 public:
  explicit ThroughputMeter(std::int64_t tokens_per_step);
  void count_step(double step_seconds);
  // Rate over the steps counted since the previous call, then starts a new window.
  double take_tokens_per_second();

 private:
  std::int64_t tokens_per_step_;
  int steps_in_window_ = 0;
  double seconds_in_window_ = 0;
};

struct StepLogFields {
  const PlannedStage* stage = nullptr;
  int stage_completed_steps = 0;
  int completed_steps = 0;
  int total_steps = 0;
  const DistillationStepOutcome* outcome = nullptr;
  double tokens_per_second = 0;
  std::vector<std::string> group_names;
  std::vector<double> group_learning_rates;
};

// "stage A step 10/20 global 10/40 loss 1.2e-03 tok/s 5123 lr mixer=1.0e-03
//  relmse 1.0e-03 2.0e-03 ..." (relmse only for layer matching).
std::string step_log_line(const StepLogFields& fields);

std::string validation_log_line(const std::string& stage_name, int stage_completed_steps,
                                const DistillationValidation& validation);

}  // namespace mixbench
