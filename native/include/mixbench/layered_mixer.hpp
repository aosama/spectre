#pragma once

#include <memory>
#include <string>
#include <vector>

#include <mlx/mlx.h>

#include "mixbench/method_sections.hpp"
#include "mixbench/token_mixer.hpp"

namespace mixbench {

// GPT-2 small has 12 blocks; the YAML form of the layered mixer must list exactly one mixer per block.
constexpr int kLayeredMixerLayerCount = 12;

// A mixer that picks a different registered mixer per block (hybrid models such
// as Caracal's, where most blocks use the Fourier mixer and a few keep attention).
// Each layer's tensors live under "blocks.{i}.mixer." and belong to the mixer
// chosen for that layer; this class only routes calls by layer_index.
class LayeredMixer : public TokenMixer {
 public:
  // One entry per block, in block order. Throws std::invalid_argument for an
  // empty list or a null entry.
  explicit LayeredMixer(std::vector<std::shared_ptr<const TokenMixer>> mixer_for_each_layer);

  std::string name() const override;

  // Both throw std::invalid_argument when the architecture's layer count is
  // not the number of layers this mixer was built for, or layer_index is out of range.
  void transplant_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                        mlx::core::StreamOrDevice stream) const override;
  mlx::core::array mix(const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                       const mlx::core::array& normalized_hidden, const Gpt2ForwardOptions& options,
                       mlx::core::StreamOrDevice stream) const override;

  // True only when every layer's mixer has attention weights: a non-zero
  // attention dropout would otherwise be silently ignored by the other layers.
  bool supports_attention_dropout() const override;
  // True only when every layer's mixer claims causality.
  bool claims_causality() const override;

  int layer_count() const;
  const TokenMixer& mixer_for_layer(int layer_index) const;

 private:
  std::vector<std::shared_ptr<const TokenMixer>> mixer_for_each_layer_;
};

// Parses `methods.layered`:
//
//   layered:
//     layer_mixers: [caracal, caracal, softmax, ...]   # exactly 12 registered names
//
// and builds each named mixer from the same MethodSections, so every named
// method reads its own `methods.<name>` section. Throws std::invalid_argument
// for a missing section, an unknown key, a list that is not exactly 12 names,
// the name `layered` itself (nesting has no meaning), or any error the named mixers raise.
std::shared_ptr<const TokenMixer> make_layered_mixer(const MethodSections& method_sections);

}  // namespace mixbench
