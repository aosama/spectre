#pragma once

#include <mlx/mlx.h>

#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/named_parameters.hpp"

namespace mixbench {

struct ImportedGpt2 {
  Gpt2Architecture architecture;
  NamedParameters parameters;
};

// Reads vocabulary, context, width, layer count and MLP width from our parameter
// names. Works for every mixer: it does not require softmax qkv tensors.
// head_count is not in the shapes, so the caller passes it.
Gpt2Architecture read_gpt2_architecture(const NamedParameters& parameters, int head_count);

// Hugging Face GPT-2 safetensors: Conv1D weights stay (in, out). `h.{i}.attn.bias`
// is the causal mask buffer, not a parameter, and is dropped. Every weight is
// copied to `stream` as float32 and evaluated, so the caller can drop the file.
// The attention block lands under "blocks.{i}.mixer." as qkv_weight, qkv_bias,
// output_weight and output_bias: the softmax mixer's tensors, which every other
// mixer's transplant starts from.
// Throws std::invalid_argument for a missing tensor, a bad shape, a head count
// that does not divide d_model, or a key this importer does not know.
ImportedGpt2 import_hugging_face_gpt2(const NamedParameters& hugging_face_weights, int head_count,
                                       mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
