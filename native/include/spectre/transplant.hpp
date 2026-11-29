#pragma once

#include "spectre/gpt2_model.hpp"

namespace spectre {

// Replace each softmax mixer with a SPECTRE mixer warm-started from that block.
// Query columns are c_attn [0, d_model), value columns are [2 * d_model, 3 * d_model),
// and the key columns are discarded. The output projection is c_proj as stored
// (in, out): this is not transposed, because the C++ layer multiplies x @ W.
// The gate is the all-pass gate. chunk0_initialization then copies the empty-prefix
// gate logits into the output bias and zeros the output weight. On an all-pass
// gate that weight is already zero, so the bias does not move; a gate whose
// output weight is still random does move, which is the Python R11 path.
ImportedGpt2 transplant_spectre_mixers(const NamedParameters& hugging_face_weights, int head_count,
                                        const SpectreLayerConfig& layer_config, bool chunk0_initialization,
                                        mlx::core::StreamOrDevice stream = {});

}  // namespace spectre
