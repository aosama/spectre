#include "mixbench/caracal/caracal_mixer.hpp"

#include <stdexcept>
#include <string>
#include <utility>

#include "mixbench/caracal/caracal_layer.hpp"
#include "mixbench/caracal/caracal_parameters.hpp"
#include "mixbench/dropout.hpp"

namespace mx = mlx::core;

namespace mixbench::caracal {

namespace {

constexpr const char* kMixerName = "caracal";

void require_matching_architecture(const CaracalLayerConfig& layer_config, const Gpt2Architecture& architecture) {
  if (layer_config.d_model != architecture.d_model || layer_config.head_count != architecture.head_count) {
    throw std::invalid_argument("methods.caracal d_model and head_count must match the GPT-2 weights");
  }
}

void erase_softmax_tensors(NamedParameters& parameters, int layer_index) {
  parameters.erase(block_parameter_name(layer_index, "mixer.qkv_weight"));
  parameters.erase(block_parameter_name(layer_index, "mixer.qkv_bias"));
  parameters.erase(block_parameter_name(layer_index, "mixer.output_weight"));
  parameters.erase(block_parameter_name(layer_index, "mixer.output_bias"));
}

CaracalLayerParameters layer_from_softmax(const NamedParameters& parameters, int layer_index,
                                          const CaracalLayerConfig& layer_config, mx::StreamOrDevice stream) {
  const int d_model = layer_config.d_model;
  const mx::array& query_key_value_weight =
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.qkv_weight"), {d_model, 3 * d_model});
  const mx::array& query_key_value_bias =
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.qkv_bias"), {3 * d_model});
  // The fresh layer supplies the identity pre-convolution, the inner norm and
  // the gate stream; the value and output tensors are then replaced by GPT-2's.
  CaracalLayerParameters layer = make_caracal_layer_parameters(layer_config, static_cast<unsigned>(layer_index) + 1U, stream);
  layer.value_weight = mx::copy(mx::slice(query_key_value_weight, {0, 2 * d_model}, {d_model, 3 * d_model}, stream), stream);
  layer.value_bias = mx::copy(mx::slice(query_key_value_bias, {2 * d_model}, {3 * d_model}, stream), stream);
  layer.output_weight = mx::copy(
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.output_weight"), {d_model, d_model}), stream);
  layer.output_bias =
      mx::copy(require_parameter(parameters, block_parameter_name(layer_index, "mixer.output_bias"), {d_model}), stream);
  return layer;
}

}  // namespace

CaracalMixer::CaracalMixer(CaracalLayerConfig layer_config) : layer_config_(std::move(layer_config)) {
  validate_caracal_layer_config(layer_config_);
}

std::string CaracalMixer::name() const { return kMixerName; }

void CaracalMixer::transplant_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                                    mx::StreamOrDevice stream) const {
  require_matching_architecture(layer_config_, architecture);
  const CaracalLayerParameters layer = layer_from_softmax(parameters, layer_index, layer_config_, stream);
  erase_softmax_tensors(parameters, layer_index);
  add_with_prefix(parameters, block_parameter_name(layer_index, "mixer."), to_named_parameters(layer));
}

mx::array CaracalMixer::mix(const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                            const mx::array& normalized_hidden, const Gpt2ForwardOptions& options,
                            mx::StreamOrDevice stream) const {
  require_matching_architecture(layer_config_, architecture);
  const CaracalLayerParameters layer =
      caracal_layer_parameters_from_named(parameters, block_parameter_name(layer_index, "mixer."), layer_config_);
  const mx::array mixed = caracal_layer_forward(layer_config_, layer, normalized_hidden, stream);
  return apply_dropout(mixed, options.residual_dropout_probability, options.is_training, stream);
}

bool CaracalMixer::supports_attention_dropout() const { return false; }

// Every ingredient is causal: the pre-convolution is left-padded, the norm and
// the gate stream act per token, and the convolution sums only j <= t.
bool CaracalMixer::claims_causality() const { return true; }

const CaracalLayerConfig& CaracalMixer::layer_config() const { return layer_config_; }

std::shared_ptr<const TokenMixer> make_caracal_mixer(const MethodSections& method_sections) {
  const auto section = method_sections.find(kMixerName);
  if (section == method_sections.end()) {
    throw std::invalid_argument("the caracal mixer requires a methods.caracal section");
  }
  return std::make_shared<CaracalMixer>(parse_caracal_method_section(section->second));
}

}  // namespace mixbench::caracal
