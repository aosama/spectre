#include "mixbench/caracal/caracal_output_calibration.hpp"

#include <cmath>
#include <stdexcept>

#include "mixbench/caracal/caracal_layer.hpp"

namespace mx = mlx::core;

namespace mixbench::caracal {

namespace {

// Below this share of its total energy, the student's centred output is float32
// rounding of a constant (for example a zero gate stream plus a bias), and a
// scale fitted to it would be an arbitrary, possibly huge, number.
constexpr double kMinimumCentredEnergyShare = 1e-10;

void validate_fit_operands(const mx::array& projected_output, const mx::array& teacher_output) {
  if (projected_output.ndim() != 3 || projected_output.shape() != teacher_output.shape() ||
      projected_output.shape(1) < 2) {
    throw std::invalid_argument(
        "the output calibration needs student and teacher outputs of the same shape (batch, sequence >= 2, width)");
  }
  if (projected_output.dtype() != mx::float32 || teacher_output.dtype() != mx::float32) {
    throw std::invalid_argument("the output calibration expects float32 outputs");
  }
}

// (B, n, D) -> (B * (n - 1), D). Position 0 is left out because stage A's
// relative MSE leaves it out: every causal mixer sees only token 0 there.
mx::array positions_after_first_as_rows(const mx::array& layer_output, mx::StreamOrDevice stream) {
  const mx::array after_first = mx::slice(layer_output, {0, 1, 0}, layer_output.shape(), stream);
  return mx::reshape(after_first, {-1, layer_output.shape(2)}, stream);
}

float host_float(mx::array scalar) {
  mx::eval(scalar);
  return scalar.item<float>();
}

}  // namespace

OutputProjectionFit fit_output_projection(const mx::array& projected_output, const mx::array& teacher_output,
                                          mx::StreamOrDevice stream) {
  validate_fit_operands(projected_output, teacher_output);
  const mx::array student_rows = positions_after_first_as_rows(projected_output, stream);
  const mx::array teacher_rows = positions_after_first_as_rows(teacher_output, stream);
  const mx::array student_channel_mean = mx::mean(student_rows, 0, /*keepdims=*/false, stream);
  const mx::array teacher_channel_mean = mx::mean(teacher_rows, 0, /*keepdims=*/false, stream);
  const mx::array student_centred = mx::subtract(student_rows, student_channel_mean, stream);
  const mx::array teacher_centred = mx::subtract(teacher_rows, teacher_channel_mean, stream);
  const double cross_energy = host_float(mx::sum(mx::multiply(student_centred, teacher_centred, stream), stream));
  const double centred_energy = host_float(mx::sum(mx::square(student_centred, stream), stream));
  const double total_energy = host_float(mx::sum(mx::square(student_rows, stream), stream));
  const bool has_usable_direction =
      std::isfinite(centred_energy) && centred_energy > kMinimumCentredEnergyShare * total_energy;
  const float output_scale = has_usable_direction ? static_cast<float>(cross_energy / centred_energy) : 0.0f;
  const mx::array output_bias = mx::subtract(
      teacher_channel_mean, mx::multiply(student_channel_mean, mx::array(output_scale), stream), stream);
  mx::eval(output_bias);
  return OutputProjectionFit{output_scale, output_bias};
}

CaracalLayerParameters calibrate_output_projection(const CaracalLayerConfig& layer_config,
                                                   const CaracalLayerParameters& parameters,
                                                   const mx::array& mixer_input, const mx::array& teacher_output,
                                                   mx::StreamOrDevice stream) {
  const mx::array mixed = caracal_mixed_channels(layer_config, parameters, mixer_input, stream);
  const mx::array projected_output = mx::matmul(mixed, parameters.output_weight, stream);
  const OutputProjectionFit fit = fit_output_projection(projected_output, teacher_output, stream);
  CaracalLayerParameters calibrated = parameters;
  calibrated.output_weight = mx::multiply(parameters.output_weight, mx::array(fit.output_scale), stream);
  calibrated.output_bias = fit.output_bias;
  mx::eval(calibrated.output_weight);
  return calibrated;
}

}  // namespace mixbench::caracal
