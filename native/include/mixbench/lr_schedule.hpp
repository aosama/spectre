#pragma once

namespace mixbench {

// Linear warmup, then cosine from peak down to floor. Step 0 is the first
// optimizer step. This is the Python `_lr_at` schedule: during warmup the rate
// is peak * (step + 1) / warmup_steps, so step 0 is not zero.
struct LearningRateSchedule {
  int warmup_steps = 100;
  double peak = 3e-4;
  double floor = 2e-5;
};

// Throws std::invalid_argument for a negative step, a non-positive total, or a
// schedule whose floor sits above its peak.
double learning_rate_at_step(int step_index, int total_steps, const LearningRateSchedule& schedule);

}  // namespace mixbench
