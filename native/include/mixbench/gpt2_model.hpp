#pragma once

#include <memory>
#include <vector>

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

// What one forward saw at every block's mixer (Issue #26, D1, the teacher tap):
// the mixer's input, which is the block's ln_1 output, and its output before
// the residual add. Index = layer. Distillation feeds the teacher's inputs to
// the student's mixers (teacher forcing) and matches the outputs.
struct Gpt2MixerTaps {
  std::vector<mlx::core::array> mixer_inputs;
  std::vector<mlx::core::array> mixer_outputs;
};

struct Gpt2TappedForward {
  mlx::core::array logits;
  Gpt2MixerTaps taps;
};

// gpt2_logits plus the taps; the logits are the same computation, so they are
// bit-identical to gpt2_logits on the same inputs.
Gpt2TappedForward gpt2_logits_with_mixer_taps(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                              const mlx::core::array& token_ids, const Gpt2ForwardOptions& options,
                                              mlx::core::StreamOrDevice stream = {});

// Mean next-token negative log likelihood. Sequence length must be at least 2.
mlx::core::array language_model_mean_nll(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                         const mlx::core::array& token_ids, const Gpt2ForwardOptions& options,
                                         mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
