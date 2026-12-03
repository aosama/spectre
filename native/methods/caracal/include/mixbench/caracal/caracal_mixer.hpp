#pragma once

#include <memory>

#include <mlx/mlx.h>

#include "mixbench/caracal/caracal_config.hpp"
#include "mixbench/method_sections.hpp"
#include "mixbench/token_mixer.hpp"

namespace mixbench::caracal {

// Caracal's Multi-Head Fourier layer (arXiv:2605.00292) as a TokenMixer.
class CaracalMixer : public TokenMixer {
 public:
  // section_settings as parse_caracal_method_section returns them: a 0 d_model
  // or head_count is taken from the GPT-2 weights at transplant and forward time.
  // Throws std::invalid_argument for invalid settings.
  explicit CaracalMixer(CaracalLayerConfig section_settings);

  std::string name() const override;

  // Warm start from the block's softmax attention. Value columns are c_attn
  // [2 * d_model, 3 * d_model) and the output projection is c_proj as stored
  // (in, out); both are copied exactly, biases included. Q and K are discarded.
  // The pre-convolution, inner LayerNorm and gate stream start fresh (identity
  // tap, (1, 0), small normals). This is not function-preserving: a Toeplitz
  // kernel cannot express attention's 1/(t+1) average or content lookup.
  // Throws std::invalid_argument when a d_model or head_count the settings give
  // differs from GPT-2's.
  void transplant_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                        mlx::core::StreamOrDevice stream) const override;

  // Applies GPT-2's residual dropout to the layer output, exactly as the softmax
  // mixer does, so a comparison under one dropout recipe stays like for like.
  mlx::core::array mix(const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                       const mlx::core::array& normalized_hidden, const Gpt2ForwardOptions& options,
                       mlx::core::StreamOrDevice stream) const override;

  bool supports_attention_dropout() const override;
  bool claims_causality() const override;

  // True when methods.caracal.output_calibration is not none. calibrate_block then
  // refits the block's output_weight scale and output_bias to the teacher
  // (calibrate_output_projection); with none it leaves the tensors untouched.
  bool wants_teacher_calibration() const override;
  void calibrate_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                       const mlx::core::array& teacher_mixer_input, const mlx::core::array& teacher_mixer_output,
                       mlx::core::StreamOrDevice stream) const override;

  const CaracalLayerConfig& section_settings() const;

 private:
  CaracalLayerConfig section_settings_;
};

// Registry factory: parses `methods.caracal`. Throws std::invalid_argument when
// the section is missing or invalid.
std::shared_ptr<const TokenMixer> make_caracal_mixer(const MethodSections& method_sections);

}  // namespace mixbench::caracal
