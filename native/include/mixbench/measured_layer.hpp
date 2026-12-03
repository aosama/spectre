#pragma once

#include <cstdint>

#include <mlx/mlx.h>

#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/named_parameters.hpp"
#include "mixbench/token_mixer.hpp"

namespace mixbench {

// The one mixer layer that the scaling benchmark (T4.2) and the GPU kernel
// profile (T4.3) measure. Both tools must build it identically, or a profile
// would explain a different graph than the one the slope was fitted on.
inline constexpr int kMeasuredLayerIndex = 0;

// Standard normal values times `scale`, from a fixed seed so every run measures the same tensors.
mlx::core::array scaled_normal(const mlx::core::Shape& shape, float scale, std::uint64_t seed,
                               mlx::core::StreamOrDevice stream = {});

// One GPT-2-shaped softmax-attention block with random weights, handed to the
// mixer's own transplant_block: the path the GPT-2 harness takes, so every
// registered mixer is measured the way it is trained, with no per-mixer code.
NamedParameters measured_layer_parameters(const TokenMixer& mixer, const Gpt2Architecture& architecture,
                                          mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
