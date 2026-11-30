#include "naive_reference.hpp"

#include <cmath>
#include <cstddef>

namespace mixbench::spectre::oracle {

namespace {

std::size_t flat_index(int sequence_index, int position, int feature_index, int sequence_length,
                       int feature_width) {
  return (static_cast<std::size_t>(sequence_index) * sequence_length + position) * feature_width +
         feature_index;
}

}  // namespace

std::vector<double> naive_causal_query_pools(const std::vector<double>& queries, int sequence_count,
                                             int sequence_length, int feature_width,
                                             const std::vector<int>& chunk_start_positions) {
  const int chunk_count = static_cast<int>(chunk_start_positions.size());
  std::vector<double> pools(static_cast<std::size_t>(sequence_count) * chunk_count * feature_width,
                            0.0);
  for (int sequence_index = 0; sequence_index < sequence_count; ++sequence_index) {
    for (int chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
      const int prefix_length = chunk_start_positions[chunk_index];
      for (int feature_index = 0; feature_index < feature_width; ++feature_index) {
        double prefix_sum = 0.0;
        for (int position = 0; position < prefix_length; ++position) {
          prefix_sum +=
              queries[flat_index(sequence_index, position, feature_index, sequence_length, feature_width)];
        }
        const std::size_t pool_index =
            (static_cast<std::size_t>(sequence_index) * chunk_count + chunk_index) * feature_width +
            feature_index;
        pools[pool_index] = prefix_length == 0 ? 0.0 : prefix_sum / prefix_length;
      }
    }
  }
  return pools;
}

std::vector<double> naive_whole_window_query_pool(const std::vector<double>& queries,
                                                  int sequence_count, int sequence_length,
                                                  int feature_width) {
  std::vector<double> pools(static_cast<std::size_t>(sequence_count) * feature_width, 0.0);
  for (int sequence_index = 0; sequence_index < sequence_count; ++sequence_index) {
    for (int feature_index = 0; feature_index < feature_width; ++feature_index) {
      double window_sum = 0.0;
      for (int position = 0; position < sequence_length; ++position) {
        window_sum +=
            queries[flat_index(sequence_index, position, feature_index, sequence_length, feature_width)];
      }
      pools[static_cast<std::size_t>(sequence_index) * feature_width + feature_index] =
          window_sum / sequence_length;
    }
  }
  return pools;
}

std::vector<double> naive_chunked_causal_convolution(const std::vector<double>& values,
                                                     const std::vector<double>& kernels,
                                                     int sequence_count, int sequence_length,
                                                     int feature_width, int kernel_length,
                                                     const std::vector<int>& chunk_start_positions) {
  const int chunk_count = static_cast<int>(chunk_start_positions.size());
  std::vector<double> output(static_cast<std::size_t>(sequence_count) * sequence_length * feature_width,
                             0.0);
  int chunk_index = 0;
  for (int position = 0; position < sequence_length; ++position) {
    while (chunk_index + 1 < chunk_count && chunk_start_positions[chunk_index + 1] <= position) {
      ++chunk_index;
    }
    const int reachable_taps = position + 1 < kernel_length ? position + 1 : kernel_length;
    for (int sequence_index = 0; sequence_index < sequence_count; ++sequence_index) {
      for (int tap = 0; tap < reachable_taps; ++tap) {
        const double tap_weight =
            kernels[(static_cast<std::size_t>(sequence_index) * chunk_count + chunk_index) * kernel_length + tap];
        for (int feature_index = 0; feature_index < feature_width; ++feature_index) {
          output[flat_index(sequence_index, position, feature_index, sequence_length, feature_width)] +=
              tap_weight * values[flat_index(sequence_index, position - tap, feature_index, sequence_length,
                                             feature_width)];
        }
      }
    }
  }
  return output;
}

namespace {

double gelu_tanh_double(double activation) {
  const double sqrt_two_over_pi = std::sqrt(2.0 / M_PI);
  return 0.5 * activation *
         (1.0 + std::tanh(sqrt_two_over_pi * (activation + 0.044715 * activation * activation * activation)));
}

std::vector<double> layer_norm_row(const NaiveGateParameters& parameters, int head_index,
                                   const double* row) {
  const int d_head = parameters.d_head;
  double mean = 0.0;
  for (int feature_index = 0; feature_index < d_head; ++feature_index) mean += row[feature_index];
  mean /= d_head;
  double variance = 0.0;
  for (int feature_index = 0; feature_index < d_head; ++feature_index) {
    variance += (row[feature_index] - mean) * (row[feature_index] - mean);
  }
  variance /= d_head;
  std::vector<double> normalized(d_head);
  for (int feature_index = 0; feature_index < d_head; ++feature_index) {
    const std::size_t parameter_index = static_cast<std::size_t>(head_index) * d_head + feature_index;
    normalized[feature_index] = (row[feature_index] - mean) / std::sqrt(variance + 1e-5) *
                                    parameters.layer_norm_weight[parameter_index] +
                                parameters.layer_norm_bias[parameter_index];
  }
  return normalized;
}

std::vector<double> linear_row(const std::vector<double>& input_row, const std::vector<double>& weight,
                               const std::vector<double>& bias, int head_index, int input_width,
                               int output_width, bool apply_gelu) {
  std::vector<double> output_row(output_width);
  for (int output_index = 0; output_index < output_width; ++output_index) {
    double accumulated = bias[static_cast<std::size_t>(head_index) * output_width + output_index];
    for (int input_index = 0; input_index < input_width; ++input_index) {
      accumulated += input_row[input_index] *
                     weight[(static_cast<std::size_t>(head_index) * input_width + input_index) * output_width +
                            output_index];
    }
    output_row[output_index] = apply_gelu ? gelu_tanh_double(accumulated) : accumulated;
  }
  return output_row;
}

}  // namespace

NaiveComplexParts naive_spectral_gate(const NaiveGateParameters& parameters,
                                      const std::vector<double>& pooled_queries, int row_count) {
  const int bin_count = parameters.bin_count;
  NaiveComplexParts gate;
  gate.real.assign(static_cast<std::size_t>(parameters.head_count) * row_count * bin_count, 0.0);
  gate.imaginary = gate.real;
  for (int head_index = 0; head_index < parameters.head_count; ++head_index) {
    for (int row_index = 0; row_index < row_count; ++row_index) {
      const double* row = &pooled_queries[(static_cast<std::size_t>(head_index) * row_count + row_index) *
                                          parameters.d_head];
      const std::vector<double> normalized = layer_norm_row(parameters, head_index, row);
      const std::vector<double> hidden = linear_row(normalized, parameters.hidden_weight, parameters.hidden_bias,
                                                    head_index, parameters.d_head, parameters.hidden_width, true);
      const std::vector<double> logits = linear_row(hidden, parameters.output_weight, parameters.output_bias,
                                                    head_index, parameters.hidden_width, 2 * bin_count, false);
      for (int bin_index = 0; bin_index < bin_count; ++bin_index) {
        const double real_part = logits[2 * bin_index];
        const double imaginary_part = logits[2 * bin_index + 1];
        const double magnitude = std::sqrt(real_part * real_part + imaginary_part * imaginary_part);
        const double shifted = magnitude + parameters.modrelu_bias[static_cast<std::size_t>(head_index) * bin_count + bin_index];
        const double scale = (shifted > 0.0 && magnitude > 0.0) ? shifted / magnitude : 0.0;
        const std::size_t out_index = (static_cast<std::size_t>(head_index) * row_count + row_index) * bin_count + bin_index;
        gate.real[out_index] = real_part * scale;
        gate.imaginary[out_index] = imaginary_part * scale;
      }
    }
  }
  return gate;
}

}  // namespace mixbench::spectre::oracle
