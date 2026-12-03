#pragma once

#include <string>

#include <mlx/mlx.h>

#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/named_parameters.hpp"

namespace mixbench {

// The seam every attention replacement plugs into (Issue #5, T3.6). The GPT-2
// harness, trainer, evaluation, leakage probe and scaling benchmark talk only to
// this interface, so adding a paper's method means adding one folder under
// native/methods/ and one line in the mixer registry.
//
// A mixer owns the tensors under "blocks.{i}.mixer." and nothing else. It is
// stateless: its settings are fixed at construction and its weights travel in
// NamedParameters, so one instance serves every block, checkpoint and device.
class TokenMixer {
 public:
  virtual ~TokenMixer() = default;

  // The registry name, as written in YAML (`mixer: spectre`).
  virtual std::string name() const = 0;

  // Warm start: replace block layer_index's pretrained softmax-attention tensors
  // (mixer.qkv_weight, mixer.qkv_bias, mixer.output_weight, mixer.output_bias)
  // with this mixer's tensors under the same prefix. The softmax mixer keeps them.
  virtual void transplant_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                                mlx::core::StreamOrDevice stream) const = 0;

  // normalized_hidden (B, n, d_model) -> mixed (B, n, d_model), before the
  // residual add. Any dropout the method applies to its own output is applied here.
  virtual mlx::core::array mix(const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                               const mlx::core::array& normalized_hidden, const Gpt2ForwardOptions& options,
                               mlx::core::StreamOrDevice stream) const = 0;

  // True only for mixers with an explicit attention-weight matrix. The others
  // reject a non-zero attention dropout instead of ignoring it.
  virtual bool supports_attention_dropout() const = 0;

  // True when output at position t depends only on inputs at positions <= t.
  // The leakage probe tests the claim; it does not trust it.
  virtual bool claims_causality() const = 0;

  // Optional one-shot start from data, after transplant_block and before
  // training, for a mixer whose transplanted tensors alone start it far from the
  // teacher (Caracal's output_calibration, Issue #4). Only distillation calls it,
  // because only distillation has a teacher. True when calibrate_block would
  // change anything, so the caller can skip the teacher pass otherwise.
  virtual bool wants_teacher_calibration() const { return false; }

  // Adjusts block layer_index's tensors from the teacher's mixer input
  // (B, n, d_model) and the teacher's mixer output there. The default keeps them.
  virtual void calibrate_block(NamedParameters& /*parameters*/, int /*layer_index*/,
                               const Gpt2Architecture& /*architecture*/, const mlx::core::array& /*teacher_mixer_input*/,
                               const mlx::core::array& /*teacher_mixer_output*/,
                               mlx::core::StreamOrDevice /*stream*/) const {}
};

}  // namespace mixbench
