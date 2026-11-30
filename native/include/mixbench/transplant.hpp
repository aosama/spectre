#pragma once

#include <mlx/mlx.h>

#include "mixbench/gpt2_weights.hpp"
#include "mixbench/token_mixer.hpp"

namespace mixbench {

// Imports Hugging Face GPT-2 weights and lets `mixer` replace every block's
// softmax-attention tensors with its own (TokenMixer::transplant_block). All
// tensors are evaluated before returning, so the source file can be dropped.
ImportedGpt2 transplant_mixers(const NamedParameters& hugging_face_weights, int head_count, const TokenMixer& mixer,
                               mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
