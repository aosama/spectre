#include "mixbench/hedgehog_linear_attention/hedgehog_mixer.hpp"

#include <stdexcept>
#include <string>
#include <utility>

#include "mixbench/affine.hpp"
#include "mixbench/dropout.hpp"
#include "mixbench/hedgehog_linear_attention/chunkwise_hybrid_attention.hpp"
#include "mixbench/hedgehog_linear_attention/hedgehog_head_parameters.hpp"
#include "mixbench/hedgehog_linear_attention/hedgehog_settings.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"

namespace mx = mlx::core;

namespace mixbench::hedgehog_linear_attention {

namespace {

constexpr const char* kMixerName = "hedgehog";

int head_width_of(const Gpt2Architecture& architecture) {
  if (architecture.head_count < 1 || architecture.d_model % architecture.head_count != 0) {
    throw std::invalid_argument("head_count must be positive and divide d_model");
  }
  return architecture.d_model / architecture.head_count;
}

// GPT-2's four projection tensors, shape-checked under their softmax names.
struct ProjectionTensors {
  const mx::array& query_key_value_weight;
  const mx::array& query_key_value_bias;
  const mx::array& output_weight;
  const mx::array& output_bias;
};

ProjectionTensors require_projections(const NamedParameters& parameters, int layer_index, int d_model) {
  return ProjectionTensors{
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.qkv_weight"), {d_model, 3 * d_model}),
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.qkv_bias"), {3 * d_model}),
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.output_weight"), {d_model, d_model}),
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.output_bias"), {d_model})};
}

}  // namespace

HedgehogMixer::HedgehogMixer(HedgehogSettings settings) : settings_(std::move(settings)) {
  validate_hedgehog_settings(settings_);
}

std::string HedgehogMixer::name() const { return kMixerName; }

void HedgehogMixer::transplant_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                                     mx::StreamOrDevice stream) const {
  const int head_width = head_width_of(architecture);
  // The shape check runs so a broken import fails at load, not mid-training.
  require_projections(parameters, layer_index, architecture.d_model);
  // layer_index + 1 mirrors the SPECTRE transplant: layer 0 does not get the degenerate key 0.
  const HedgehogHeadParameters head_parameters = make_hedgehog_head_parameters(
      settings_, architecture.head_count, head_width, static_cast<unsigned>(layer_index) + 1U, stream);
  add_hedgehog_head_parameters(parameters, block_parameter_name(layer_index, "mixer."), head_parameters);
}

mx::array HedgehogMixer::mix(const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                             const mx::array& normalized_hidden, const Gpt2ForwardOptions& options,
                             mx::StreamOrDevice stream) const {
  if (options.attention_dropout_probability != 0.0f) {
    throw std::invalid_argument("the hedgehog mixer has no attention-weight matrix, so attention dropout must be 0");
  }
  const int d_model = architecture.d_model;
  const int head_width = head_width_of(architecture);
  const ProjectionTensors projections = require_projections(parameters, layer_index, d_model);
  const HedgehogHeadParameters head_parameters = read_hedgehog_head_parameters(
      parameters, block_parameter_name(layer_index, "mixer."), architecture.head_count, head_width);
  // GPT-2's own head split and merge, so hedgehog and softmax can never disagree on the c_attn column order.
  const softmax_attention::AttentionHeads attention_heads = softmax_attention::project_attention_heads(
      projections.query_key_value_weight, projections.query_key_value_bias, normalized_hidden,
      architecture.head_count, stream);
  const mx::array mixed_heads =
      hedgehog_attention(attention_heads.queries, attention_heads.keys, attention_heads.values, head_parameters,
                         settings_.window_size, settings_.sink_token_count, stream);
  const mx::array attended = affine(softmax_attention::merge_attention_heads(mixed_heads, stream),
                                    projections.output_weight, projections.output_bias, stream);
  return apply_dropout(attended, options.residual_dropout_probability, options.is_training, stream);
}

bool HedgehogMixer::supports_attention_dropout() const { return false; }

bool HedgehogMixer::claims_causality() const { return true; }

const HedgehogSettings& HedgehogMixer::settings() const { return settings_; }

std::shared_ptr<const TokenMixer> make_hedgehog_mixer(const MethodSections& method_sections) {
  const auto section = method_sections.find(kMixerName);
  if (section == method_sections.end()) {
    throw std::invalid_argument("the hedgehog mixer requires a methods.hedgehog section");
  }
  return std::make_shared<HedgehogMixer>(parse_hedgehog_method_section(section->second));
}

}  // namespace mixbench::hedgehog_linear_attention
