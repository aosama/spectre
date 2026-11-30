#pragma once

#include <memory>

#include <mlx/mlx.h>

#include "mixbench/method_sections.hpp"
#include "mixbench/spectre/config_types.hpp"
#include "mixbench/token_mixer.hpp"

namespace mixbench::spectre {

// The SPECTRE layer (arXiv:2502.18394, with this repo's causal R10/R11 gate) as a TokenMixer.
class SpectreMixer : public TokenMixer {
 public:
  // Throws std::invalid_argument for an invalid layer config, or for
  // chunk0_initialization without at least two causal chunks.
  explicit SpectreMixer(SpectreMethodSettings settings);

  std::string name() const override;

  // Warm start from the block's softmax attention. Query columns are c_attn
  // [0, d_model), value columns are [2 * d_model, 3 * d_model), and the key
  // columns are discarded. The output projection is c_proj as stored (in, out):
  // it is not transposed, because the layer multiplies x @ W. The gate is the
  // all-pass gate. With chunk0_initialization the empty-prefix gate logits go
  // into the output bias and the output weight is zeroed; on an all-pass gate
  // that weight is already zero, so the bias does not move. Throws
  // std::invalid_argument when the layer's d_model or head count differ from GPT-2's.
  void transplant_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                        mlx::core::StreamOrDevice stream) const override;

  // Returns the layer output as-is: the Python transplant applies no residual dropout to it.
  mlx::core::array mix(const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                       const mlx::core::array& normalized_hidden, const Gpt2ForwardOptions& options,
                       mlx::core::StreamOrDevice stream) const override;

  bool supports_attention_dropout() const override;

  // True for the causal gate; false for the legacy whole-window gate, which reads the future.
  bool claims_causality() const override;

  const SpectreMethodSettings& settings() const;

 private:
  SpectreMethodSettings settings_;
};

// Registry factory: parses `methods.spectre`. Throws std::invalid_argument when
// the section is missing or invalid.
std::shared_ptr<const TokenMixer> make_spectre_mixer(const MethodSections& method_sections);

}  // namespace mixbench::spectre
