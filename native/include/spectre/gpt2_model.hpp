#pragma once

#include <string>

#include <mlx/mlx.h>

#include "spectre/config_types.hpp"
#include "spectre/named_parameters.hpp"

namespace spectre {

// GPT-2 small's shape, read from the weight tensors plus the head count (the
// head count is not stored in any tensor). MLP width comes from c_fc, not from
// assuming 4 * d_model.
struct Gpt2Architecture {
  int vocabulary_size = 0;
  int context_length = 0;
  int d_model = 0;
  int layer_count = 0;
  int head_count = 0;
  int mlp_width = 0;
};

enum class Gpt2MixerKind { SoftmaxAttention, Spectre };

struct Gpt2ForwardOptions {
  bool is_training = false;
  float embedding_dropout_probability = 0.0f;
  float residual_dropout_probability = 0.0f;
  float attention_dropout_probability = 0.0f;
};

// How a loaded model is run. spectre_layer is read only when mixer is Spectre.
struct Gpt2ModelSpec {
  Gpt2Architecture architecture;
  Gpt2MixerKind mixer = Gpt2MixerKind::SoftmaxAttention;
  SpectreLayerConfig spectre_layer;
};

struct ImportedGpt2 {
  Gpt2Architecture architecture;
  NamedParameters parameters;
};

// "blocks.{layer}.{leaf}", the name used in checkpoints and in the trainer.
std::string block_parameter_name(int layer_index, const std::string& leaf_name);

// Reads vocabulary, context, width, layer count and MLP width from our parameter
// names. Works for both mixers: it does not require softmax qkv tensors.
// head_count is not in the shapes, so the caller passes it.
Gpt2Architecture read_gpt2_architecture(const NamedParameters& parameters, int head_count);

// Hugging Face GPT-2 safetensors: Conv1D weights stay (in, out). `h.{i}.attn.bias`
// is the causal mask buffer, not a parameter, and is dropped. Every weight is
// copied to `stream` as float32 and evaluated, so the caller can drop the file.
// Throws std::invalid_argument for a missing tensor, a bad shape, a head count
// that does not divide d_model, or a key this importer does not know.
ImportedGpt2 import_hugging_face_gpt2(const NamedParameters& hugging_face_weights, int head_count,
                                       mlx::core::StreamOrDevice stream = {});

// token_ids (batch, sequence) int32 -> logits (batch, sequence, vocabulary).
// Position embeddings are 0 .. sequence-1. A sequence longer than the position
// table throws. SPECTRE mixers do not drop their residual; the softmax mixer does.
mlx::core::array gpt2_logits(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                             const mlx::core::array& token_ids, const Gpt2ForwardOptions& options,
                             mlx::core::StreamOrDevice stream = {});

// Mean next-token negative log likelihood. Sequence length must be at least 2.
mlx::core::array language_model_mean_nll(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                         const mlx::core::array& token_ids, const Gpt2ForwardOptions& options,
                                         mlx::core::StreamOrDevice stream = {});

}  // namespace spectre
