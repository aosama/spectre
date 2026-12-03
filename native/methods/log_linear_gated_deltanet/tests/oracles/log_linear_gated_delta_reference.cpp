#include "log_linear_gated_delta_reference.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace log_linear_gated_delta_oracle {

namespace {

using gated_delta_oracle::HeadSequence;

double dot(const std::vector<double>& rows, int row, const std::vector<double>& vector_of_width, int width) {
  double sum = 0.0;
  for (int component = 0; component < width; ++component) {
    sum += rows[static_cast<std::size_t>(row) * width + component] * vector_of_width[static_cast<std::size_t>(component)];
  }
  return sum;
}

std::vector<double> row_of(const std::vector<double>& rows, int row, int width) {
  return std::vector<double>(rows.begin() + static_cast<long>(row) * width, rows.begin() + static_cast<long>(row + 1) * width);
}

// carried <- alpha_r (I - beta_r k_r k_r^T) carried: one transition applied to a key-space vector.
void apply_transition(std::vector<double>& carried, const HeadSequence& sequence, int token) {
  const double key_overlap = dot(sequence.keys, token, carried, sequence.key_width);
  const double decay = std::exp(sequence.log_decays[static_cast<std::size_t>(token)]);
  for (int component = 0; component < sequence.key_width; ++component) {
    carried[static_cast<std::size_t>(component)] =
        decay * (carried[static_cast<std::size_t>(component)] -
                 sequence.write_strengths[static_cast<std::size_t>(token)] * key_overlap *
                     sequence.keys[static_cast<std::size_t>(token) * sequence.key_width + component]);
  }
}

// One level's S (value_width x key_width): S <- alpha S (I - beta k k^T).
void transition_state(std::vector<double>& state, const HeadSequence& sequence, int token) {
  const double decay = std::exp(sequence.log_decays[static_cast<std::size_t>(token)]);
  const double write_strength = sequence.write_strengths[static_cast<std::size_t>(token)];
  const std::vector<double> key = row_of(sequence.keys, token, sequence.key_width);
  for (int value_row = 0; value_row < sequence.value_width; ++value_row) {
    const double recalled = dot(state, value_row, key, sequence.key_width);
    for (int key_column = 0; key_column < sequence.key_width; ++key_column) {
      double& entry = state[static_cast<std::size_t>(value_row) * sequence.key_width + key_column];
      entry = decay * (entry - write_strength * recalled * key[static_cast<std::size_t>(key_column)]);
    }
  }
}

int lowest_set_bit_by_shifting(int position) {
  int bit = 0;
  while (((position >> bit) & 1) == 0) ++bit;
  return bit;
}

}  // namespace

std::vector<int> greedy_bucket_levels(int query_position) {
  if (query_position < 0) throw std::invalid_argument("query position must be >= 0");
  std::vector<int> levels(static_cast<std::size_t>(query_position) + 1, -1);
  levels[static_cast<std::size_t>(query_position)] = 0;
  int remaining = query_position;
  while (remaining > 0) {
    const int bucket_size = remaining & -remaining;
    int level = 1;
    while ((1 << (level - 1)) != bucket_size) ++level;
    for (int source = remaining - bucket_size; source < remaining; ++source) levels[static_cast<std::size_t>(source)] = level;
    remaining -= bucket_size;
  }
  return levels;
}

std::vector<double> per_token_outputs(const HeadSequence& sequence, const std::vector<double>& level_weights,
                                      int level_count) {
  std::vector<double> outputs(static_cast<std::size_t>(sequence.token_count) * sequence.value_width, 0.0);
  for (int query = 0; query < sequence.token_count; ++query) {
    const std::vector<int> levels = greedy_bucket_levels(query);
    // carried_query = A_{s+1} ... A_t q_t, built from the query backwards one source at a time.
    std::vector<double> carried_query = row_of(sequence.queries, query, sequence.key_width);
    for (int source = query; source >= 0; --source) {
      const double coefficient = sequence.write_strengths[static_cast<std::size_t>(source)] *
                                 dot(sequence.keys, source, carried_query, sequence.key_width);
      const int level = levels[static_cast<std::size_t>(source)];
      if (level >= level_count) throw std::invalid_argument("level weights have too few levels");
      const double weight = level_weights[static_cast<std::size_t>(query) * level_count + level];
      for (int component = 0; component < sequence.value_width; ++component) {
        outputs[static_cast<std::size_t>(query) * sequence.value_width + component] +=
            weight * coefficient * sequence.values[static_cast<std::size_t>(source) * sequence.value_width + component];
      }
      apply_transition(carried_query, sequence, source);
    }
  }
  return outputs;
}

std::vector<double> cascade_outputs(const HeadSequence& sequence, const std::vector<double>& level_weights,
                                    int level_count) {
  const std::size_t state_size = static_cast<std::size_t>(sequence.value_width) * sequence.key_width;
  std::vector<std::vector<double>> level_states(static_cast<std::size_t>(level_count), std::vector<double>(state_size, 0.0));
  std::vector<double> outputs;
  for (int token = 0; token < sequence.token_count; ++token) {
    if (token > 0) {
      const int receiving = lowest_set_bit_by_shifting(token) + 1;
      if (receiving >= level_count) throw std::invalid_argument("level weights have too few levels");
      for (int level = 0; level < receiving; ++level) {
        for (std::size_t entry = 0; entry < state_size; ++entry) level_states[static_cast<std::size_t>(receiving)][entry] += level_states[static_cast<std::size_t>(level)][entry];
        level_states[static_cast<std::size_t>(level)].assign(state_size, 0.0);
      }
    }
    for (std::vector<double>& state : level_states) transition_state(state, sequence, token);
    for (int value_row = 0; value_row < sequence.value_width; ++value_row) {
      for (int key_column = 0; key_column < sequence.key_width; ++key_column) {
        level_states[0][static_cast<std::size_t>(value_row) * sequence.key_width + key_column] +=
            sequence.write_strengths[static_cast<std::size_t>(token)] *
            sequence.values[static_cast<std::size_t>(token) * sequence.value_width + value_row] *
            sequence.keys[static_cast<std::size_t>(token) * sequence.key_width + key_column];
      }
    }
    const std::vector<double> query = row_of(sequence.queries, token, sequence.key_width);
    for (int value_row = 0; value_row < sequence.value_width; ++value_row) {
      double read = 0.0;
      for (int level = 0; level < level_count; ++level) {
        read += level_weights[static_cast<std::size_t>(token) * level_count + level] *
                dot(level_states[static_cast<std::size_t>(level)], value_row, query, sequence.key_width);
      }
      outputs.push_back(read);
    }
  }
  return outputs;
}

}  // namespace log_linear_gated_delta_oracle
