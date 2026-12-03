#include "caracal_reference.hpp"

#include <cmath>
#include <cstddef>

namespace mixbench::caracal::oracle {

namespace {

constexpr int kTapCount = 3;
constexpr double kLayerNormEpsilon = 1e-5;

std::size_t flat_index(int batch_index, int position, int channel, int sequence_length, int channel_count) {
  return (static_cast<std::size_t>(batch_index) * sequence_length + position) * channel_count + channel;
}

// out[b][t][o] = sum_i in[b][t][i] * weight[i][o] + bias[o]
std::vector<double> dense(const std::vector<double>& inputs, const std::vector<double>& weight,
                          const std::vector<double>* bias, int token_count, int input_width, int output_width) {
  std::vector<double> outputs(static_cast<std::size_t>(token_count) * output_width, 0.0);
  for (int token = 0; token < token_count; ++token) {
    for (int output = 0; output < output_width; ++output) {
      double accumulated = bias != nullptr ? (*bias)[output] : 0.0;
      for (int input = 0; input < input_width; ++input) {
        accumulated += inputs[static_cast<std::size_t>(token) * input_width + input] *
                       weight[static_cast<std::size_t>(input) * output_width + output];
      }
      outputs[static_cast<std::size_t>(token) * output_width + output] = accumulated;
    }
  }
  return outputs;
}

std::vector<double> pre_convolution(const NaiveCaracalParameters& parameters, const std::vector<double>& hidden_states,
                                    int batch_size, int sequence_length, int channel_count) {
  std::vector<double> convolved(hidden_states.size(), 0.0);
  for (int batch_index = 0; batch_index < batch_size; ++batch_index) {
    for (int position = 0; position < sequence_length; ++position) {
      for (int channel = 0; channel < channel_count; ++channel) {
        double accumulated = 0.0;
        for (int tap = 0; tap < kTapCount; ++tap) {
          const int source_position = position - (kTapCount - 1) + tap;
          if (source_position >= 0) {
            accumulated += parameters.pre_convolution_weight[static_cast<std::size_t>(channel) * kTapCount + tap] *
                           hidden_states[flat_index(batch_index, source_position, channel, sequence_length, channel_count)];
          }
        }
        convolved[flat_index(batch_index, position, channel, sequence_length, channel_count)] = accumulated;
      }
    }
  }
  return convolved;
}

std::vector<double> layer_norm(const NaiveCaracalParameters& parameters, const std::vector<double>& inputs, int token_count,
                               int channel_count) {
  std::vector<double> normalized(inputs.size(), 0.0);
  for (int token = 0; token < token_count; ++token) {
    const std::size_t row_start = static_cast<std::size_t>(token) * channel_count;
    double mean = 0.0;
    for (int channel = 0; channel < channel_count; ++channel) {
      mean += inputs[row_start + channel];
    }
    mean /= channel_count;
    double variance = 0.0;
    for (int channel = 0; channel < channel_count; ++channel) {
      variance += (inputs[row_start + channel] - mean) * (inputs[row_start + channel] - mean);
    }
    variance /= channel_count;
    const double inverse_deviation = 1.0 / std::sqrt(variance + kLayerNormEpsilon);
    for (int channel = 0; channel < channel_count; ++channel) {
      normalized[row_start + channel] =
          (inputs[row_start + channel] - mean) * inverse_deviation * parameters.inner_norm_weight[channel] +
          parameters.inner_norm_bias[channel];
    }
  }
  return normalized;
}

std::vector<double> gate_stream(const NaiveCaracalParameters& parameters, const std::vector<double>& normalized,
                                int token_count, int channel_count, int head_count) {
  std::vector<double> silu_hidden =
      dense(normalized, parameters.gate_input_weight, nullptr, token_count, channel_count, channel_count);
  for (double& activation : silu_hidden) {
    activation = activation / (1.0 + std::exp(-activation));
  }
  const int head_width = channel_count / head_count;
  std::vector<double> gates(silu_hidden.size(), 0.0);
  for (int token = 0; token < token_count; ++token) {
    for (int head = 0; head < head_count; ++head) {
      for (int output = 0; output < head_width; ++output) {
        double accumulated = parameters.gate_output_bias[head * head_width + output];
        for (int input = 0; input < head_width; ++input) {
          accumulated += silu_hidden[static_cast<std::size_t>(token) * channel_count + head * head_width + input] *
                         parameters.gate_output_weight[(static_cast<std::size_t>(head) * head_width + input) * head_width + output];
        }
        gates[static_cast<std::size_t>(token) * channel_count + head * head_width + output] = accumulated;
      }
    }
  }
  return gates;
}

}  // namespace

std::vector<double> naive_full_causal_convolution(const std::vector<double>& values, const std::vector<double>& kernels,
                                                  int batch_size, int sequence_length, int channel_count) {
  std::vector<double> convolved(values.size(), 0.0);
  for (int batch_index = 0; batch_index < batch_size; ++batch_index) {
    for (int position = 0; position < sequence_length; ++position) {
      for (int channel = 0; channel < channel_count; ++channel) {
        double accumulated = 0.0;
        for (int source_position = 0; source_position <= position; ++source_position) {
          accumulated += values[flat_index(batch_index, source_position, channel, sequence_length, channel_count)] *
                         kernels[flat_index(batch_index, position - source_position, channel, sequence_length, channel_count)];
        }
        convolved[flat_index(batch_index, position, channel, sequence_length, channel_count)] = accumulated;
      }
    }
  }
  return convolved;
}

std::vector<double> naive_caracal_layer(const NaiveCaracalParameters& parameters, const std::vector<double>& hidden_states,
                                        int batch_size, int sequence_length, int channel_count, int head_count) {
  const int token_count = batch_size * sequence_length;
  const std::vector<double> convolved = pre_convolution(parameters, hidden_states, batch_size, sequence_length, channel_count);
  const std::vector<double> normalized = layer_norm(parameters, convolved, token_count, channel_count);
  const std::vector<double> values =
      dense(normalized, parameters.value_weight, &parameters.value_bias, token_count, channel_count, channel_count);
  const std::vector<double> gates = gate_stream(parameters, normalized, token_count, channel_count, head_count);
  const std::vector<double> mixed = naive_full_causal_convolution(values, gates, batch_size, sequence_length, channel_count);
  return dense(mixed, parameters.output_weight, &parameters.output_bias, token_count, channel_count, channel_count);
}

}  // namespace mixbench::caracal::oracle
