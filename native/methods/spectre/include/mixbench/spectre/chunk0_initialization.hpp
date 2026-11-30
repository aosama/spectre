#pragma once

#include <mlx/mlx.h>

#include "mixbench/spectre/v1_spectral_gate.hpp"

namespace mixbench::spectre {

// R11: start every causal chunk from the gate output for the empty prefix (chunk 0).
//
// Chunk 0's descriptor is all zeros (nothing before it), so its gate output is
// a fixed function of the LayerNorm shift and the hidden layers. This copies
// that pre-modReLU output into the output bias and zeroes the output weight, so
// every chunk initially emits the same kernel (the cold-start one) whatever its
// descriptor. The gate stays trainable and diverges per chunk as it learns.
//
// Returns new parameters; the input is not modified. causal_chunk_count must be
// >= 2: with fewer than two chunks no chunk follows chunk 0, so there is
// nothing to initialize (std::invalid_argument).
SpectralGateParameters initialize_gate_from_empty_prefix(const SpectralGateParameters& parameters,
                                                         int causal_chunk_count,
                                                         mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::spectre
