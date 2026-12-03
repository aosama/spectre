#include "gated_delta_reference.hpp"

#include <cmath>
#include <cstddef>

namespace gated_delta_oracle {

namespace {

// Row-major (rows x columns) entry.
double& entry(std::vector<double>& matrix, int column_count, int row, int column) {
  return matrix[static_cast<std::size_t>(row) * column_count + column];
}

double entry(const std::vector<double>& matrix, int column_count, int row, int column) {
  return matrix[static_cast<std::size_t>(row) * column_count + column];
}

// One step on S (value_width x key_width), each part of the update on its own.
void advance_state(std::vector<double>& state, const HeadSequence& sequence, int token) {
  const int key_width = sequence.key_width;
  const int value_width = sequence.value_width;
  const double decay = std::exp(sequence.log_decays[token]);
  const double write_strength = sequence.write_strengths[token];
  for (double& state_entry : state) state_entry *= decay;
  for (int value_row = 0; value_row < value_width; ++value_row) {
    double recalled = 0.0;  // (S k)_row
    for (int key_column = 0; key_column < key_width; ++key_column) {
      recalled += entry(state, key_width, value_row, key_column) * entry(sequence.keys, key_width, token, key_column);
    }
    for (int key_column = 0; key_column < key_width; ++key_column) {
      entry(state, key_width, value_row, key_column) -=
          write_strength * recalled * entry(sequence.keys, key_width, token, key_column);
    }
  }
  for (int value_row = 0; value_row < value_width; ++value_row) {
    for (int key_column = 0; key_column < key_width; ++key_column) {
      entry(state, key_width, value_row, key_column) += write_strength *
                                                        entry(sequence.values, value_width, token, value_row) *
                                                        entry(sequence.keys, key_width, token, key_column);
    }
  }
}

double softplus(double drive) { return drive > 0.0 ? drive + std::log1p(std::exp(-drive)) : std::log1p(std::exp(drive)); }

double sigmoid(double drive) { return 1.0 / (1.0 + std::exp(-drive)); }

// sum_i hidden[t, i] weight[i, column] for an (in, out) weight with column_count outputs.
double projected(const std::vector<double>& hidden, const std::vector<double>& weight, int d_model, int column_count,
                 int token, int column) {
  double sum = 0.0;
  for (int input = 0; input < d_model; ++input) {
    sum += entry(hidden, d_model, token, input) * entry(weight, column_count, input, column);
  }
  return sum;
}

std::vector<double> unit_length(std::vector<double> head_vector) {
  double squared_length = 0.0;
  for (const double component : head_vector) squared_length += component * component;
  const double inverse_length = 1.0 / std::sqrt(squared_length + 1e-6);
  for (double& component : head_vector) component *= inverse_length;
  return head_vector;
}

// Head head_index of the q, k or v third (third 0, 1, 2) of c_attn at one token.
std::vector<double> head_slice(const MixerWeights& weights, const std::vector<double>& hidden, int token, int third,
                               int head_index) {
  const int head_width = weights.d_model / weights.head_count;
  std::vector<double> head_vector(static_cast<std::size_t>(head_width));
  for (int component = 0; component < head_width; ++component) {
    const int column = third * weights.d_model + head_index * head_width + component;
    head_vector[static_cast<std::size_t>(component)] =
        projected(hidden, weights.query_key_value_weight, weights.d_model, 3 * weights.d_model, token, column) +
        weights.query_key_value_bias[static_cast<std::size_t>(column)];
  }
  return head_vector;
}

HeadSequence head_sequence(const MixerWeights& weights, const std::vector<double>& hidden, int token_count,
                           int head_index) {
  const int head_width = weights.d_model / weights.head_count;
  HeadSequence sequence{token_count, head_width, head_width, {}, {}, {}, {}, {}};
  for (int token = 0; token < token_count; ++token) {
    std::vector<double> query = unit_length(head_slice(weights, hidden, token, 0, head_index));
    for (double& component : query) component *= weights.readout_scale[static_cast<std::size_t>(head_index)];
    const std::vector<double> key = unit_length(head_slice(weights, hidden, token, 1, head_index));
    const std::vector<double> value = head_slice(weights, hidden, token, 2, head_index);
    sequence.queries.insert(sequence.queries.end(), query.begin(), query.end());
    sequence.keys.insert(sequence.keys.end(), key.begin(), key.end());
    sequence.values.insert(sequence.values.end(), value.begin(), value.end());
    const double decay_drive =
        projected(hidden, weights.decay_gate_weight, weights.d_model, weights.head_count, token, head_index) +
        weights.decay_gate_bias[static_cast<std::size_t>(head_index)];
    sequence.log_decays.push_back(-std::exp(weights.decay_rate_log[static_cast<std::size_t>(head_index)]) *
                                  softplus(decay_drive));
    sequence.write_strengths.push_back(
        sigmoid(projected(hidden, weights.write_gate_weight, weights.d_model, weights.head_count, token, head_index) +
                weights.write_gate_bias[static_cast<std::size_t>(head_index)]));
  }
  return sequence;
}

}  // namespace

HeadRun sequential_delta_rule(const HeadSequence& sequence) {
  const int key_width = sequence.key_width;
  const int value_width = sequence.value_width;
  std::vector<double> state(static_cast<std::size_t>(value_width) * key_width, 0.0);
  std::vector<double> outputs;
  for (int token = 0; token < sequence.token_count; ++token) {
    advance_state(state, sequence, token);
    for (int value_row = 0; value_row < value_width; ++value_row) {
      double read = 0.0;
      for (int key_column = 0; key_column < key_width; ++key_column) {
        read += entry(state, key_width, value_row, key_column) * entry(sequence.queries, key_width, token, key_column);
      }
      outputs.push_back(read);
    }
  }
  return HeadRun{outputs, state};
}

std::vector<double> plain_outer_product_sum(const HeadSequence& sequence) {
  std::vector<double> state_sum(static_cast<std::size_t>(sequence.value_width) * sequence.key_width, 0.0);
  for (int token = 0; token < sequence.token_count; ++token) {
    for (int value_row = 0; value_row < sequence.value_width; ++value_row) {
      for (int key_column = 0; key_column < sequence.key_width; ++key_column) {
        entry(state_sum, sequence.key_width, value_row, key_column) +=
            entry(sequence.values, sequence.value_width, token, value_row) *
            entry(sequence.keys, sequence.key_width, token, key_column);
      }
    }
  }
  return state_sum;
}

std::vector<double> unit_lower_triangular_inverse(const std::vector<double>& unit_lower, int size) {
  std::vector<double> inverse(static_cast<std::size_t>(size) * size, 0.0);
  // Column by column: solve T x = e_column, x_row = e_row - sum_{m < row} T[row, m] x_m.
  for (int column = 0; column < size; ++column) {
    for (int row = 0; row < size; ++row) {
      double solved = row == column ? 1.0 : 0.0;
      for (int earlier = 0; earlier < row; ++earlier) {
        solved -= entry(unit_lower, size, row, earlier) * entry(inverse, size, earlier, column);
      }
      entry(inverse, size, row, column) = solved;
    }
  }
  return inverse;
}

std::vector<double> mixer_output(const MixerWeights& weights, const std::vector<double>& hidden, int token_count) {
  const int d_model = weights.d_model;
  const int head_width = d_model / weights.head_count;
  std::vector<double> merged(static_cast<std::size_t>(token_count) * d_model, 0.0);
  for (int head_index = 0; head_index < weights.head_count; ++head_index) {
    const HeadRun head_run = sequential_delta_rule(head_sequence(weights, hidden, token_count, head_index));
    for (int token = 0; token < token_count; ++token) {
      for (int component = 0; component < head_width; ++component) {
        entry(merged, d_model, token, head_index * head_width + component) =
            entry(head_run.outputs, head_width, token, component);
      }
    }
  }
  std::vector<double> mixed(static_cast<std::size_t>(token_count) * d_model, 0.0);
  for (int token = 0; token < token_count; ++token) {
    for (int channel = 0; channel < d_model; ++channel) {
      entry(merged, d_model, token, channel) *=
          2.0 * sigmoid(projected(hidden, weights.output_gate_weight, d_model, d_model, token, channel));
    }
    for (int channel = 0; channel < d_model; ++channel) {
      entry(mixed, d_model, token, channel) =
          projected(merged, weights.output_weight, d_model, d_model, token, channel) +
          weights.output_bias[static_cast<std::size_t>(channel)];
    }
  }
  return mixed;
}

}  // namespace gated_delta_oracle
