#include "mixbench/distillation_log.hpp"

#include <iomanip>
#include <sstream>

namespace mixbench {

ThroughputMeter::ThroughputMeter(std::int64_t tokens_per_step) : tokens_per_step_(tokens_per_step) {}

void ThroughputMeter::count_step(double step_seconds) {
  ++steps_in_window_;
  seconds_in_window_ += step_seconds;
}

double ThroughputMeter::take_tokens_per_second() {
  const double tokens_per_second =
      seconds_in_window_ > 0.0
          ? static_cast<double>(steps_in_window_) * static_cast<double>(tokens_per_step_) / seconds_in_window_
          : 0.0;
  steps_in_window_ = 0;
  seconds_in_window_ = 0.0;
  return tokens_per_second;
}

std::string step_log_line(const StepLogFields& fields) {
  std::ostringstream line;
  line << "stage " << fields.stage->name << " step " << fields.stage_completed_steps << "/"
       << fields.stage->step_count << " global " << fields.completed_steps << "/" << fields.total_steps
       << std::scientific << std::setprecision(4) << " loss " << fields.outcome->mean_loss << std::fixed
       << std::setprecision(0) << " tok/s " << fields.tokens_per_second << std::scientific << std::setprecision(2)
       << " lr";
  for (std::size_t group_index = 0; group_index < fields.group_names.size(); ++group_index) {
    line << " " << fields.group_names[group_index] << "=" << fields.group_learning_rates[group_index];
  }
  if (!fields.outcome->mean_layer_losses.empty()) {
    line << " relmse";
    for (const double layer_loss : fields.outcome->mean_layer_losses) {
      line << " " << layer_loss;
    }
  }
  return line.str();
}

std::string validation_log_line(const std::string& stage_name, int stage_completed_steps,
                                const DistillationValidation& validation) {
  std::ostringstream line;
  line << "stage " << stage_name << " step " << stage_completed_steps << " val nll " << std::fixed
       << std::setprecision(4) << validation.mean_negative_log_likelihood << " ppl " << validation.perplexity
       << std::scientific << std::setprecision(4) << " kl " << validation.mean_teacher_student_kl << " tokens "
       << validation.predicted_token_count;
  return line.str();
}

}  // namespace mixbench
