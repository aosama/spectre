#pragma once

#include <string>

#include <mlx/mlx.h>

#include "mixbench/gpt2_model.hpp"

namespace mixbench {

// Where stage A compares a student mixer with the teacher's attention
// (Issue #26 design, compared on E1 #27):
//   AfterOutputProjection   the mixer's output, what the residual stream receives.
//   BeforeOutputProjection  the concatenated per-head outputs, before the shared
//                           output projection (LoLCATs Eq. 5).
enum class MixerComparisonPoint { AfterOutputProjection, BeforeOutputProjection };

// YAML spelling: after_output_projection | before_output_projection.
// Throws std::invalid_argument for anything else.
MixerComparisonPoint parse_mixer_comparison_point(const std::string& point_name);
std::string mixer_comparison_point_name(MixerComparisonPoint point);

// Block layer_index's mixer applied to `mixer_input` (B, n, d_model), in eval
// mode (no dropout), at the comparison point. Teacher forcing passes the
// teacher's tapped mixer input here for both models.
//
// BeforeOutputProjection runs the mixer with its output projection swapped for
// the identity (mixer.output_weight = I, mixer.output_bias = 0), which returns
// the merged heads exactly: x @ I adds only exact zeros. That works for every
// mixer that ends in the shared output projection the GPT-2 transplant starts
// from (softmax, SPECTRE, and the linear-attention family of #27), without a
// method-specific hook. A mixer without a (d_model, d_model) mixer.output_weight
// is rejected with std::invalid_argument.
mlx::core::array mixer_output_at(const Gpt2ModelSpec& spec, const NamedParameters& parameters, int layer_index,
                                 const mlx::core::array& mixer_input, MixerComparisonPoint point,
                                 mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
