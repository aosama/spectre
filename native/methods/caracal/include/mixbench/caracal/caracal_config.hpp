#pragma once

#include <string>

namespace mixbench::caracal {

// Width of the depthwise causal pre-convolution, fixed by the paper's design
// (arXiv:2605.00292): each channel sees itself and the two tokens before it.
constexpr int kPreConvolutionTapCount = 3;

// How step 5, r_t = sum_{j <= t} v_j * g_{t - j}, is computed. All give the same
// numbers in exact arithmetic; they differ in cost and in float32 causality.
//   blocked: FFTs over an online-multiplication tiling, O(L log^2 L); bit-for-bit
//            causal, so it passes the leakage probe. The default.
//   fft:     one FFT of length next_power_of_two(2L - 1), O(L log L), as in the
//            paper. Its rounding error is spread over every output, so later
//            tokens move earlier outputs by ~1e-7 of the largest |r|; on
//            transplanted GPT-2 that fails the probe (docs/deviations.md).
//   direct:  the masked O(L^2) Toeplitz product; bit-for-bit causal. A reference.
enum class CaracalConvolution { blocked, fft, direct };

// How a freshly transplanted layer's output projection is set before distillation.
//   none:          GPT-2's c_proj as copied by the transplant. The default, so
//                  existing recipes and checkpoints keep their meaning.
//   least_squares: one scale for output_weight and a new output_bias, fitted by
//                  least squares to the teacher's attention output on a calibration
//                  batch (caracal_output_calibration.hpp). Only mixbench_distill
//                  runs it, because only distillation has a teacher to fit to.
// Why: on GPT-2 small the transplanted layer's output is 23-95x the teacher's
// RMS (step-0 relMSE 550-9800) and nearly uncorrelated with it, so no kernel or
// scale fix alone brings relMSE under 1 (docs/deviations.md, Issue #4 initial scale).
enum class CaracalOutputCalibration { none, least_squares };

// One Multi-Head Fourier layer. The heads only shape the gate stream (W_G2 is
// block-diagonal per head); the mixing itself is per channel.
struct CaracalLayerConfig {
  int d_model = 0;     // 0 only in parsed settings: "take it from the GPT-2 weights"
  int head_count = 0;  // likewise
  // Standard deviation of the fresh W_G1 and W_G2 weights. Small, so a new layer
  // starts close to zero output and does not shock the frozen backbone.
  float gate_init_stddev = 0.02f;
  CaracalConvolution convolution = CaracalConvolution::blocked;
  CaracalOutputCalibration output_calibration = CaracalOutputCalibration::none;

  int head_width() const { return d_model / head_count; }
};

// Throws std::invalid_argument describing the first violated rule.
void validate_caracal_layer_config(const CaracalLayerConfig& layer_config);

// Like validate_caracal_layer_config, but a 0 size means "from the weights" and passes.
void validate_caracal_section_settings(const CaracalLayerConfig& section_settings);

// Parses the text of `methods.caracal`. Every key is optional: gate_init_stddev,
// convolution (blocked | fft | direct), output_calibration (none | least_squares),
// and d_model and head_count, which the GPT-2 weights already fix; an absent size is left 0 for
// resolve_caracal_layer_config to fill. Unknown keys, wrong value types,
// non-positive sizes and rule violations throw std::invalid_argument.
CaracalLayerConfig parse_caracal_method_section(const std::string& section_yaml);

// The layer config for a model of the given size: sizes left 0 by the section
// are taken from the model; sizes it did give must match. Throws
// std::invalid_argument on a mismatch or an invalid result.
CaracalLayerConfig resolve_caracal_layer_config(const CaracalLayerConfig& section_settings, int model_d_model,
                                                int model_head_count);

}  // namespace mixbench::caracal
