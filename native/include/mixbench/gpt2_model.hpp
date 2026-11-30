#pragma once

#include <memory>

#include <mlx/mlx.h>

#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/gpt2_weights.hpp"
#include "mixbench/named_parameters.hpp"
#include "mixbench/token_mixer.hpp"

namespace mixbench {

// How a loaded model is run: its shape and the token mixer every block uses.
// The mixer is shared, not copied, because a spec is copied into every
// optimizer step and loss closure.
struct Gpt2ModelSpec {
  Gpt2Architecture architecture;
  std::shared_ptr<const TokenMixer> mixer;
};

// token_ids (batch, sequence) int32 -> logits (batch, sequence, vocabulary).
// Position embeddings are 0 .. sequence-1. A sequence longer than the position
// table, a missing mixer, or a non-zero attention dropout for a mixer without
// attention weights throws std::invalid_argument.
mlx::core::array gpt2_logits(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                             const mlx::core::array& token_ids, const Gpt2ForwardOptions& options,
                             mlx::core::StreamOrDevice stream = {});

// Mean next-token negative log likelihood. Sequence length must be at least 2.
mlx::core::array language_model_mean_nll(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                         const mlx::core::array& token_ids, const Gpt2ForwardOptions& options,
                                         mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
