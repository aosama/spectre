#include "spectre/transplant.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#include "spectre/chunk0_initialization.hpp"
#include "spectre/spectre_layer.hpp"

namespace mx = mlx::core;

namespace spectre {

namespace {

void erase_softmax_mixer(NamedParameters& parameters, int layer_index) {
  parameters.erase(block_parameter_name(layer_index, "mixer.qkv_weight"));
  parameters.erase(block_parameter_name(layer_index, "mixer.qkv_bias"));
  parameters.erase(block_parameter_name(layer_index, "mixer.output_weight"));
  parameters.erase(block_parameter_name(layer_index, "mixer.output_bias"));
}

SpectreLayerParameters spectre_mixer_from_softmax(const NamedParameters& parameters, int layer_index,
                                                  const SpectreLayerConfig& layer_config, bool chunk0_initialization,
                                                  mx::StreamOrDevice stream) {
  const int d_model = layer_config.d_model;
  const mx::array& query_key_value_weight =
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.qkv_weight"), {d_model, 3 * d_model});
  const mx::array& query_key_value_bias =
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.qkv_bias"), {3 * d_model});
  const mx::array& output_weight =
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.output_weight"), {d_model, d_model});
  const mx::array& output_bias =
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.output_bias"), {d_model});

  // The fresh layer supplies the all-pass gate. Query, value and the output
  // projection are then replaced by the pretrained slices. Key columns
  // [d_model, 2 * d_model) are intentionally unread.
  SpectreLayerParameters mixer =
      make_spectre_layer_parameters(layer_config, static_cast<unsigned>(layer_index) + 1U, stream);
  mixer.query_weight = mx::copy(mx::slice(query_key_value_weight, {0, 0}, {d_model, d_model}, stream), stream);
  mixer.query_bias = mx::copy(mx::slice(query_key_value_bias, {0}, {d_model}, stream), stream);
  mixer.value_weight =
      mx::copy(mx::slice(query_key_value_weight, {0, 2 * d_model}, {d_model, 3 * d_model}, stream), stream);
  mixer.value_bias = mx::copy(mx::slice(query_key_value_bias, {2 * d_model}, {3 * d_model}, stream), stream);
  mixer.output_weight = mx::copy(output_weight, stream);
  mixer.output_bias = mx::copy(output_bias, stream);
  if (chunk0_initialization) {
    mixer.gate = initialize_gate_from_empty_prefix(mixer.gate, layer_config.causal_chunk_count, stream);
  }
  return mixer;
}

void install_spectre_mixer(NamedParameters& parameters, int layer_index, const SpectreLayerParameters& mixer) {
  erase_softmax_mixer(parameters, layer_index);
  add_with_prefix(parameters, block_parameter_name(layer_index, "mixer."), to_named_parameters(mixer));
}

}  // namespace

ImportedGpt2 transplant_spectre_mixers(const NamedParameters& hugging_face_weights, int head_count,
                                        const SpectreLayerConfig& layer_config, bool chunk0_initialization,
                                        mx::StreamOrDevice stream) {
  ImportedGpt2 transplanted = import_hugging_face_gpt2(hugging_face_weights, head_count, stream);
  if (transplanted.architecture.d_model != layer_config.d_model ||
      transplanted.architecture.head_count != layer_config.head_count) {
    throw std::invalid_argument("spectre_layer d_model and head_count must match the Hugging Face tensors");
  }
  for (int layer_index = 0; layer_index < transplanted.architecture.layer_count; ++layer_index) {
    const SpectreLayerParameters mixer =
        spectre_mixer_from_softmax(transplanted.parameters, layer_index, layer_config, chunk0_initialization, stream);
    install_spectre_mixer(transplanted.parameters, layer_index, mixer);
  }
  std::vector<mx::array> placed_parameters;
  placed_parameters.reserve(transplanted.parameters.size());
  for (const auto& [parameter_name, parameter] : transplanted.parameters) {
    placed_parameters.push_back(parameter);
  }
  mx::eval(placed_parameters);
  return transplanted;
}

}  // namespace spectre
