#include "mixbench/gpt2_model.hpp"

#include <stdexcept>
#include <string>
#include <utility>

#include "mixbench/activations.hpp"
#include "mixbench/affine.hpp"
#include "mixbench/dropout.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

// GPT-2 LayerNorm uses this epsilon. MLX's fast layer norm is the biased
// population variance, which is the same estimator.
constexpr float kLayerNormEpsilon = 1e-5f;

mx::array layer_norm(const mx::array& hidden_states, const mx::array& weight, const mx::array& bias,
                     mx::StreamOrDevice stream) {
  return mx::fast::layer_norm(hidden_states, weight, bias, kLayerNormEpsilon, stream);
}

void validate_token_ids(const mx::array& token_ids, const Gpt2Architecture& architecture) {
  if (token_ids.ndim() != 2 || token_ids.dtype() != mx::int32) {
    throw std::invalid_argument("token_ids must be rank-2 int32");
  }
  if (token_ids.shape(0) < 1 || token_ids.shape(1) < 1) {
    throw std::invalid_argument("token_ids must have a positive batch and sequence length");
  }
  if (token_ids.shape(1) > architecture.context_length) {
    throw std::invalid_argument("sequence length " + std::to_string(token_ids.shape(1)) +
                                " exceeds the position table of length " +
                                std::to_string(architecture.context_length));
  }
}

mx::array embed_tokens(const Gpt2Architecture& architecture, const NamedParameters& parameters,
                       const mx::array& token_ids, const Gpt2ForwardOptions& options, mx::StreamOrDevice stream) {
  const mx::array& token_embedding =
      require_parameter(parameters, "token_embedding.weight", {architecture.vocabulary_size, architecture.d_model});
  const mx::array& position_embedding = require_parameter(
      parameters, "position_embedding.weight", {architecture.context_length, architecture.d_model});
  const int sequence_length = token_ids.shape(1);
  const mx::array position_ids = mx::reshape(mx::arange(sequence_length, stream), {1, sequence_length});
  const mx::array token_vectors = mx::take(token_embedding, token_ids, 0, stream);
  const mx::array position_vectors = mx::take(position_embedding, position_ids, 0, stream);
  const mx::array hidden_states = mx::add(token_vectors, position_vectors, stream);
  return apply_dropout(hidden_states, options.embedding_dropout_probability, options.is_training, stream);
}

mx::array project_mlp(const Gpt2Architecture& architecture, const NamedParameters& parameters, int layer_index,
                      const mx::array& normalized, const Gpt2ForwardOptions& options, mx::StreamOrDevice stream) {
  const int d_model = architecture.d_model;
  const int mlp_width = architecture.mlp_width;
  const mx::array hidden = gelu_tanh(
      affine(normalized, require_parameter(parameters, block_parameter_name(layer_index, "mlp.up_weight"),
                                           {d_model, mlp_width}),
             require_parameter(parameters, block_parameter_name(layer_index, "mlp.up_bias"), {mlp_width}), stream),
      stream);
  const mx::array projected = affine(
      hidden, require_parameter(parameters, block_parameter_name(layer_index, "mlp.down_weight"), {mlp_width, d_model}),
      require_parameter(parameters, block_parameter_name(layer_index, "mlp.down_bias"), {d_model}), stream);
  return apply_dropout(projected, options.residual_dropout_probability, options.is_training, stream);
}

// `taps` may be null; when set, the block appends its mixer input and output.
mx::array run_block(const Gpt2ModelSpec& spec, const NamedParameters& parameters, int layer_index,
                    const mx::array& hidden_states, const Gpt2ForwardOptions& options, Gpt2MixerTaps* taps,
                    mx::StreamOrDevice stream) {
  const int d_model = spec.architecture.d_model;
  const mx::array first_normalized = layer_norm(
      hidden_states, require_parameter(parameters, block_parameter_name(layer_index, "ln_1.weight"), {d_model}),
      require_parameter(parameters, block_parameter_name(layer_index, "ln_1.bias"), {d_model}), stream);
  // The mixer applies its own output dropout, if any: GPT-2 drops the attention
  // residual, while the SPECTRE transplant (like the Python one) does not.
  const mx::array mixed = spec.mixer->mix(parameters, layer_index, spec.architecture, first_normalized, options, stream);
  if (taps != nullptr) {
    taps->mixer_inputs.push_back(first_normalized);
    taps->mixer_outputs.push_back(mixed);
  }
  const mx::array after_mixer = mx::add(hidden_states, mixed, stream);
  const mx::array second_normalized = layer_norm(
      after_mixer, require_parameter(parameters, block_parameter_name(layer_index, "ln_2.weight"), {d_model}),
      require_parameter(parameters, block_parameter_name(layer_index, "ln_2.bias"), {d_model}), stream);
  return mx::add(after_mixer, project_mlp(spec.architecture, parameters, layer_index, second_normalized, options, stream),
                 stream);
}

void validate_mixer(const Gpt2ModelSpec& spec, const Gpt2ForwardOptions& options) {
  if (!spec.mixer) {
    throw std::invalid_argument("the model spec has no token mixer");
  }
  if (options.attention_dropout_probability != 0.0f && !spec.mixer->supports_attention_dropout()) {
    throw std::invalid_argument("the " + spec.mixer->name() + " mixer has no attention weights to drop");
  }
}

mx::array forward_logits(const Gpt2ModelSpec& spec, const NamedParameters& parameters, const mx::array& token_ids,
                         const Gpt2ForwardOptions& options, Gpt2MixerTaps* taps, mx::StreamOrDevice stream) {
  validate_token_ids(token_ids, spec.architecture);
  validate_mixer(spec, options);
  mx::array hidden_states = embed_tokens(spec.architecture, parameters, token_ids, options, stream);
  for (int layer_index = 0; layer_index < spec.architecture.layer_count; ++layer_index) {
    hidden_states = run_block(spec, parameters, layer_index, hidden_states, options, taps, stream);
  }
  const int d_model = spec.architecture.d_model;
  hidden_states = layer_norm(
      hidden_states, require_parameter(parameters, "final_layer_norm.weight", {d_model}),
      require_parameter(parameters, "final_layer_norm.bias", {d_model}), stream);
  const mx::array& token_embedding =
      require_parameter(parameters, "token_embedding.weight", {spec.architecture.vocabulary_size, d_model});
  // The language-model head is tied to the token embedding and has no bias.
  return mx::matmul(hidden_states, mx::transpose(token_embedding, stream), stream);
}

}  // namespace

mx::array gpt2_logits(const Gpt2ModelSpec& spec, const NamedParameters& parameters, const mx::array& token_ids,
                      const Gpt2ForwardOptions& options, mx::StreamOrDevice stream) {
  return forward_logits(spec, parameters, token_ids, options, nullptr, stream);
}

Gpt2TappedForward gpt2_logits_with_mixer_taps(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                              const mx::array& token_ids, const Gpt2ForwardOptions& options,
                                              mx::StreamOrDevice stream) {
  Gpt2MixerTaps taps;
  mx::array logits = forward_logits(spec, parameters, token_ids, options, &taps, stream);
  return Gpt2TappedForward{std::move(logits), std::move(taps)};
}

mx::array language_model_mean_nll(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                  const mx::array& token_ids, const Gpt2ForwardOptions& options,
                                  mx::StreamOrDevice stream) {
  if (token_ids.ndim() != 2 || token_ids.shape(1) < 2) {
    throw std::invalid_argument("next-token loss needs a sequence of length at least 2");
  }
  const mx::array logits = gpt2_logits(spec, parameters, token_ids, options, stream);
  const int batch_size = token_ids.shape(0);
  const int sequence_length = token_ids.shape(1);
  const int vocabulary_size = spec.architecture.vocabulary_size;
  const mx::array next_logits =
      mx::slice(logits, {0, 0, 0}, {batch_size, sequence_length - 1, vocabulary_size}, stream);
  const mx::array next_tokens = mx::slice(token_ids, {0, 1}, {batch_size, sequence_length}, stream);
  return mx::mean(mx::fast::cross_entropy(next_logits, next_tokens, stream), stream);
}

}  // namespace mixbench
