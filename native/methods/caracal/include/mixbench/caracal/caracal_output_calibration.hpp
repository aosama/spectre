#pragma once

#include <mlx/mlx.h>

#include "mixbench/caracal/caracal_config.hpp"
#include "mixbench/caracal/caracal_parameters.hpp"

namespace mixbench::caracal {

// One-shot, data-dependent start for a transplanted layer's output projection
// (methods.caracal.output_calibration: least_squares, Issue #4).
//
// Why it is needed: GPT-2's c_proj is applied to a convolution output of
// uncontrolled scale. The kernel g is the gate stream itself, so its L1 mass
// grows with position (about 0.045 per token at gate_init_stddev 0.02, ~46 at
// t = 1023, against attention's 1), and the inner LayerNorm re-normalizes GPT-2's
// ln_1 output (per-token std 0.12-0.39) to 1, enlarging v 2.5-8x. On GPT-2 small
// the result is 23-95x the teacher's RMS. Normalizing the kernel alone still
// leaves relMSE 1.2-6, because the transplanted output is nearly uncorrelated
// with the teacher's (centred cosine -0.04 to 0.19): no kernel or scale choice
// can start it below relMSE 1 except by shrinking it toward the teacher's mean.
//
// Why least squares and not RMS matching: for an uncorrelated output, matching
// the teacher's RMS doubles the error (measured relMSE 1.4-2.7), while the
// least-squares scale and bias can never do worse than the constant teacher
// mean, whose relMSE is at most 1.

// teacher_output ~= output_scale * projected_output + output_bias, fitted over
// every batch row and every position after the first (the positions stage A's
// relative MSE compares): one scalar scale and one bias per channel.
struct OutputProjectionFit {
  float output_scale = 0.0f;
  mlx::core::array output_bias = mlx::core::array(0.0f);  // (d_model)
};

// Both inputs (B, n, d_model) float32 with n >= 2. When the student's output
// barely varies (its centred energy is below 1e-10 of its total), its direction
// is rounding noise, so the scale is 0 and the bias is the teacher's mean.
// Throws std::invalid_argument for other shapes or dtypes.
OutputProjectionFit fit_output_projection(const mlx::core::array& projected_output,
                                          const mlx::core::array& teacher_output,
                                          mlx::core::StreamOrDevice stream = {});

// The layer with output_weight multiplied by the fitted scale and output_bias
// replaced by the fitted bias; every other tensor is shared unchanged. The fit
// uses this layer's own output on mixer_input (B, n, d_model), the teacher's
// mixer input, against teacher_output, the teacher's attention output there.
// On the calibration batch the result's relMSE is at most the teacher-mean
// relMSE, so at most 1. Throws std::invalid_argument for mismatched shapes.
CaracalLayerParameters calibrate_output_projection(const CaracalLayerConfig& layer_config,
                                                   const CaracalLayerParameters& parameters,
                                                   const mlx::core::array& mixer_input,
                                                   const mlx::core::array& teacher_output,
                                                   mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::caracal
