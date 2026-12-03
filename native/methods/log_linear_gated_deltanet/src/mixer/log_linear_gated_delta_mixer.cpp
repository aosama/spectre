#include "mixbench/log_linear_gated_deltanet/log_linear_gated_delta_mixer.hpp"

#include <stdexcept>
#include <string>
#include <utility>

#include "mixbench/affine.hpp"
#include "mixbench/dropout.hpp"
#include "mixbench/gated_deltanet/gated_delta_parameters.hpp"
#include "mixbench/gated_deltanet/head_transitions.hpp"
#include "mixbench/log_linear_gated_deltanet/chunkwise_log_linear_gated_delta_rule.hpp"
#include "mixbench/log_linear_gated_deltanet/level_mix_parameters.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"

namespace mx = mlx::core;

namespace mixbench::log_linear_gated_deltanet {

namespace {

constexpr const char* kMixerName = "log_linear_gated_delta";

void require_head_layout(const Gpt2Architecture& architecture) {
  if (architecture.head_count < 1 || architecture.d_model % architecture.head_count != 0) {
    throw std::invalid_argument("head_count must be positive and divide d_model");
  }
}

void require_projections(const NamedParameters& parameters, int layer_index, int d_model) {
  require_parameter(parameters, block_parameter_name(layer_index, "mixer.qkv_weight"), {d_model, 3 * d_model});
  require_parameter(parameters, block_parameter_name(layer_index, "mixer.qkv_bias"), {3 * d_model});
  require_parameter(parameters, block_parameter_name(layer_index, "mixer.output_weight"), {d_model, d_model});
  require_parameter(parameters, block_parameter_name(layer_index, "mixer.output_bias"), {d_model});
}

}  // namespace

LogLinearGatedDeltaMixer::LogLinearGatedDeltaMixer(LogLinearGatedDeltaSettings settings)
    : settings_(std::move(settings)) {
  validate_log_linear_gated_delta_settings(settings_);
}

std::string LogLinearGatedDeltaMixer::name() const { return kMixerName; }

void LogLinearGatedDeltaMixer::transplant_block(NamedParameters& parameters, int layer_index,
                                                const Gpt2Architecture& architecture, mx::StreamOrDevice stream) const {
  require_head_layout(architecture);
  require_projections(parameters, layer_index, architecture.d_model);
  const std::string prefix = block_parameter_name(layer_index, "mixer.");
  gated_deltanet::add_gated_delta_parameters(
      parameters, prefix,
      gated_deltanet::make_gated_delta_parameters(settings_.gated_delta, architecture.d_model, architecture.head_count,
                                                  stream));
  add_level_mix_parameters(
      parameters, prefix,
      make_level_mix_parameters(architecture.d_model, architecture.head_count, level_count(settings_), stream));
}

mx::array LogLinearGatedDeltaMixer::mix(const NamedParameters& parameters, int layer_index,
                                        const Gpt2Architecture& architecture, const mx::array& normalized_hidden,
                                        const Gpt2ForwardOptions& options, mx::StreamOrDevice stream) const {
  if (options.attention_dropout_probability != 0.0f) {
    throw std::invalid_argument("the log_linear_gated_delta mixer has no attention-weight matrix, so attention dropout must be 0");
  }
  require_head_layout(architecture);
  if (normalized_hidden.ndim() == 3 && normalized_hidden.shape(1) > settings_.max_sequence_length) {
    throw std::invalid_argument("log_linear_gated_delta was sized for " + std::to_string(settings_.max_sequence_length) +
                                " tokens, got " + std::to_string(normalized_hidden.shape(1)));
  }
  require_projections(parameters, layer_index, architecture.d_model);
  const std::string prefix = block_parameter_name(layer_index, "mixer.");
  const gated_deltanet::GatedDeltaParameters gate_parameters =
      gated_deltanet::read_gated_delta_parameters(parameters, prefix, architecture.d_model, architecture.head_count);
  const LevelMixParameters level_mix = read_level_mix_parameters(parameters, prefix, architecture.d_model,
                                                                 architecture.head_count, level_count(settings_));
  const softmax_attention::AttentionHeads attention_heads = softmax_attention::project_attention_heads(
      parameters.at(prefix + "qkv_weight"), parameters.at(prefix + "qkv_bias"), normalized_hidden,
      architecture.head_count, stream);
  const gated_deltanet::DeltaRuleSequence sequence = gated_deltanet::delta_rule_sequence(
      attention_heads, gated_deltanet::token_gates(gate_parameters, normalized_hidden, stream),
      gate_parameters.readout_scale, stream);
  const mx::array mixed_heads = chunkwise_log_linear_gated_delta_rule(
      sequence, level_weights(level_mix, normalized_hidden, architecture.head_count, level_count(settings_), stream),
      settings_.gated_delta.chunk_size, gated_deltanet::GateValueCheck::Unchecked, stream).outputs;
  const mx::array gated =
      mx::multiply(softmax_attention::merge_attention_heads(mixed_heads, stream),
                   gated_deltanet::output_gate_factors(gate_parameters.output_gate_weight, normalized_hidden, stream),
                   stream);
  const mx::array attended =
      affine(gated, parameters.at(prefix + "output_weight"), parameters.at(prefix + "output_bias"), stream);
  return apply_dropout(attended, options.residual_dropout_probability, options.is_training, stream);
}

bool LogLinearGatedDeltaMixer::supports_attention_dropout() const { return false; }

bool LogLinearGatedDeltaMixer::claims_causality() const { return true; }

const LogLinearGatedDeltaSettings& LogLinearGatedDeltaMixer::settings() const { return settings_; }

std::shared_ptr<const TokenMixer> make_log_linear_gated_delta_mixer(const MethodSections& method_sections) {
  const auto section = method_sections.find(kMixerName);
  if (section == method_sections.end()) {
    throw std::invalid_argument(
        "the log_linear_gated_delta mixer requires a methods.log_linear_gated_delta section ({} for the defaults)");
  }
  return std::make_shared<LogLinearGatedDeltaMixer>(parse_log_linear_gated_delta_method_section(section->second));
}

}  // namespace mixbench::log_linear_gated_deltanet
