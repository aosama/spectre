#include "mixbench/lr_schedule.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace mixbench {

double learning_rate_at_step(int step_index, int total_steps, const LearningRateSchedule& schedule) {
  if (step_index < 0) {
    throw std::invalid_argument("step_index must be >= 0, got " + std::to_string(step_index));
  }
  if (total_steps <= 0) {
    throw std::invalid_argument("total_steps must be positive, got " + std::to_string(total_steps));
  }
  if (schedule.warmup_steps < 0) {
    throw std::invalid_argument("warmup_steps must be >= 0, got " + std::to_string(schedule.warmup_steps));
  }
  if (!(schedule.peak > 0.0) || schedule.floor < 0.0 || schedule.floor > schedule.peak) {
    throw std::invalid_argument("learning-rate floor must be in [0, peak] and peak must be positive");
  }
  if (step_index < schedule.warmup_steps) {
    return schedule.peak * static_cast<double>(step_index + 1) / static_cast<double>(schedule.warmup_steps);
  }
  const double cosine_span = static_cast<double>(std::max(total_steps - schedule.warmup_steps, 1));
  const double progress = static_cast<double>(step_index - schedule.warmup_steps) / cosine_span;
  return schedule.floor + 0.5 * (schedule.peak - schedule.floor) * (1.0 + std::cos(M_PI * progress));
}

}  // namespace mixbench
