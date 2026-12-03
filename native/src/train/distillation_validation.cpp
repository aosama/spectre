#include "mixbench/distillation_validation.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/logit_divergence.hpp"
#include "mixbench/progress_reporter.hpp"
#include "mixbench/token_blocks.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

struct ValidationSums {
  double negative_log_likelihood = 0;
  double teacher_student_kl = 0;
};

double host_sum(const mx::array& values) {
  mx::array contiguous_values = mx::contiguous(values);
  mx::eval(contiguous_values);
  const float* host_values = contiguous_values.data<float>();
  double sum_of_values = 0.0;
  for (std::size_t value_index = 0; value_index < contiguous_values.size(); ++value_index) {
    sum_of_values += static_cast<double>(host_values[value_index]);
  }
  return sum_of_values;
}

ValidationSums batch_sums(const DistillationModel& teacher, const DistillationModel& student,
                          const mx::array& token_ids, mx::StreamOrDevice stream) {
  const mx::array teacher_logits = gpt2_logits(teacher.spec, teacher.parameters, token_ids, {}, stream);
  const mx::array student_logits = gpt2_logits(student.spec, student.parameters, token_ids, {}, stream);
  const int batch_size = token_ids.shape(0);
  const int sequence_length = token_ids.shape(1);
  const mx::array next_logits = mx::slice(
      student_logits, {0, 0, 0}, {batch_size, sequence_length - 1, student.spec.architecture.vocabulary_size}, stream);
  const mx::array next_tokens = mx::slice(token_ids, {0, 1}, {batch_size, sequence_length}, stream);
  return ValidationSums{host_sum(mx::fast::cross_entropy(next_logits, next_tokens, stream)),
                        host_sum(teacher_student_kl_per_position(teacher_logits, student_logits, stream))};
}

void validate_blocks(const mx::array& validation_blocks, int micro_batch) {
  if (micro_batch < 1 || validation_blocks.ndim() != 2 || validation_blocks.dtype() != mx::int32 ||
      validation_blocks.shape(0) < 1 || validation_blocks.shape(1) < 2) {
    throw std::invalid_argument("validation needs micro_batch >= 1 and int32 blocks (block_count, length >= 2)");
  }
}

}  // namespace

DistillationValidation validate_student(const DistillationModel& teacher, const DistillationModel& student,
                                        const mx::array& validation_blocks, int micro_batch, std::ostream& output,
                                        mx::StreamOrDevice stream) {
  validate_blocks(validation_blocks, micro_batch);
  const int block_count = validation_blocks.shape(0);
  const int block_length = validation_blocks.shape(1);
  ProgressReporter reporter("validate", output, true);
  ValidationSums sums;
  for (int block_start = 0; block_start < block_count; block_start += micro_batch) {
    const int batch_count = std::min(micro_batch, block_count - block_start);
    std::vector<int> block_indices(static_cast<std::size_t>(batch_count));
    for (int batch_index = 0; batch_index < batch_count; ++batch_index) {
      block_indices[static_cast<std::size_t>(batch_index)] = block_start + batch_index;
    }
    const ValidationSums batch =
        batch_sums(teacher, student, gather_token_blocks(validation_blocks, block_indices, stream), stream);
    sums.negative_log_likelihood += batch.negative_log_likelihood;
    sums.teacher_student_kl += batch.teacher_student_kl;
    reporter.update(static_cast<double>(block_start + batch_count) / static_cast<double>(block_count),
                    "blocks " + std::to_string(block_start + batch_count) + "/" + std::to_string(block_count));
  }
  if (!std::isfinite(sums.negative_log_likelihood) || !std::isfinite(sums.teacher_student_kl)) {
    throw std::runtime_error("validation sums are not finite");
  }
  DistillationValidation validation;
  validation.predicted_token_count = static_cast<std::int64_t>(block_count) * (block_length - 1);
  validation.mean_negative_log_likelihood =
      sums.negative_log_likelihood / static_cast<double>(validation.predicted_token_count);
  validation.perplexity = std::exp(validation.mean_negative_log_likelihood);
  // Every position of the block, the last included: validation tracks the stage B
  // loss, which is KL over all positions (#26). The position-loss probe drops the
  // last position so its KL rows line up with its NLL rows; the two means are
  // deliberately different statistics (see position_loss_probe.hpp).
  validation.mean_teacher_student_kl =
      sums.teacher_student_kl / (static_cast<double>(block_count) * static_cast<double>(block_length));
  return validation;
}

}  // namespace mixbench
