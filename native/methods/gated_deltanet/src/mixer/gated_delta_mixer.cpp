#include "mixbench/gated_deltanet/gated_delta_mixer.hpp"

#include <stdexcept>
#include <string>
#include <utility>

#include "mixbench/affine.hpp"
#include "mixbench/dropout.hpp"
#include "mixbench/gated_deltanet/chunkwise_gated_delta_rule.hpp"
#include "mixbench/gated_deltanet/gated_delta_parameters.hpp"
#include "mixbench/gated_deltanet/head_transitions.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

namespace {

constexpr const char* kMixerName = "gated_delta";

void require_head_layout(const Gpt2Architecture& architecture) {
  if (architecture.head_count < 1 || architecture.d_model % architecture.head_count != 0) {
    throw std::invalid_argument("head_count must be positive and divide d_model");
  }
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

GatedDeltaMixer::GatedDeltaMixer(GatedDeltaSettings settings) : settings_(std::move(settings)) {
  validate_gated_delta_settings(settings_);
}

std::string GatedDeltaMixer::name() const { return kMixerName; }

void GatedDeltaMixer::transplant_block(NamedParameters& parameters, int layer_index,
                                       const Gpt2Architecture& architecture, mx::StreamOrDevice stream) const {
  require_head_layout(architecture);
  // The shape check runs so a broken import fails at load, not mid-training.
  require_projections(parameters, layer_index, architecture.d_model);
  add_gated_delta_parameters(
      parameters, block_parameter_name(layer_index, "mixer."),
      make_gated_delta_parameters(settings_, architecture.d_model, architecture.head_count, stream));
}

mx::array GatedDeltaMixer::mix(const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                               const mx::array& normalized_hidden, const Gpt2ForwardOptions& options,
                               mx::StreamOrDevice stream) const {
  if (options.attention_dropout_probability != 0.0f) {
    throw std::invalid_argument("the gated_delta mixer has no attention-weight matrix, so attention dropout must be 0");
  }
  require_head_layout(architecture);
  const ProjectionTensors projections = require_projections(parameters, layer_index, architecture.d_model);
  const GatedDeltaParameters gate_parameters = read_gated_delta_parameters(
      parameters, block_parameter_name(layer_index, "mixer."), architecture.d_model, architecture.head_count);
  // GPT-2's own head split and merge, so the transplanted Q/K/V/O keep the c_attn column order.
  const softmax_attention::AttentionHeads attention_heads = softmax_attention::project_attention_heads(
      projections.query_key_value_weight, projections.query_key_value_bias, normalized_hidden,
      architecture.head_count, stream);
  const DeltaRuleSequence sequence = delta_rule_sequence(
      attention_heads, token_gates(gate_parameters, normalized_hidden, stream), gate_parameters.readout_scale, stream);
  const mx::array mixed_heads =
      chunkwise_gated_delta_rule(sequence, settings_.chunk_size, GateValueCheck::Unchecked, stream).outputs;
  const mx::array gated = mx::multiply(softmax_attention::merge_attention_heads(mixed_heads, stream),
                                       output_gate_factors(gate_parameters.output_gate_weight, normalized_hidden, stream),
                                       stream);
  const mx::array attended = affine(gated, projections.output_weight, projections.output_bias, stream);
  return apply_dropout(attended, options.residual_dropout_probability, options.is_training, stream);
}

bool GatedDeltaMixer::supports_attention_dropout() const { return false; }

bool GatedDeltaMixer::claims_causality() const { return true; }

const GatedDeltaSettings& GatedDeltaMixer::settings() const { return settings_; }

std::shared_ptr<const TokenMixer> make_gated_delta_mixer(const MethodSections& method_sections) {
  const auto section = method_sections.find(kMixerName);
  if (section == method_sections.end()) {
    throw std::invalid_argument("the gated_delta mixer requires a methods.gated_delta section ({} for the defaults)");
  }
  return std::make_shared<GatedDeltaMixer>(parse_gated_delta_method_section(section->second));
}

}  // namespace mixbench::gated_deltanet
