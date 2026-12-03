#include "mixbench/logit_divergence.hpp"

#include <stdexcept>

namespace mx = mlx::core;

namespace mixbench {

namespace {

void validate_logit_pair(const mx::array& teacher_logits, const mx::array& student_logits) {
  if (teacher_logits.ndim() < 1 || teacher_logits.shape() != student_logits.shape()) {
    throw std::invalid_argument("teacher and student logits must have the same shape (..., vocabulary)");
  }
  if (teacher_logits.shape(-1) < 1) {
    throw std::invalid_argument("logits need a vocabulary of at least one token");
  }
}

// log softmax as logits - logsumexp: MLX's logsumexp subtracts the row maximum,
// so a logit of +-80 does not overflow exp in float32.
mx::array float32_log_softmax(const mx::array& logits, mx::StreamOrDevice stream) {
  const mx::array float_logits = mx::astype(logits, mx::float32, stream);
  return mx::subtract(float_logits, mx::logsumexp(float_logits, -1, /*keepdims=*/true, stream), stream);
}

}  // namespace

mx::array teacher_student_kl_per_position(const mx::array& teacher_logits, const mx::array& student_logits,
                                          mx::StreamOrDevice stream) {
  validate_logit_pair(teacher_logits, student_logits);
  const mx::array teacher_log_probabilities =
      mx::stop_gradient(float32_log_softmax(teacher_logits, stream), stream);
  const mx::array student_log_probabilities = float32_log_softmax(student_logits, stream);
  const mx::array teacher_probabilities = mx::exp(teacher_log_probabilities, stream);
  const mx::array log_ratio = mx::subtract(teacher_log_probabilities, student_log_probabilities, stream);
  return mx::sum(mx::multiply(teacher_probabilities, log_ratio, stream), -1, /*keepdims=*/false, stream);
}

mx::array mean_teacher_student_kl(const mx::array& teacher_logits, const mx::array& student_logits,
                                  mx::StreamOrDevice stream) {
  return mx::mean(teacher_student_kl_per_position(teacher_logits, student_logits, stream), stream);
}

}  // namespace mixbench
