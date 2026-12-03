#include "hedgehog_reference.hpp"

#include <algorithm>
#include <cmath>

namespace hedgehog_oracle {

namespace {

constexpr double kFeatureFloor = 1e-12;

std::vector<double> row_of(const std::vector<double>& matrix, int row_index, int width) {
  return std::vector<double>(matrix.begin() + static_cast<long>(row_index) * width,
                             matrix.begin() + static_cast<long>(row_index + 1) * width);
}

double dot_product(const std::vector<double>& left, const std::vector<double>& right) {
  double total = 0.0;
  for (std::size_t position = 0; position < left.size(); ++position) {
    total += left[position] * right[position];
  }
  return total;
}

std::vector<double> softmax_of(const std::vector<double>& logits) {
  const double largest = *std::max_element(logits.begin(), logits.end());
  std::vector<double> probabilities(logits.size());
  double total = 0.0;
  for (std::size_t position = 0; position < logits.size(); ++position) {
    probabilities[position] = std::exp(logits[position] - largest);
    total += probabilities[position];
  }
  for (double& probability : probabilities) {
    probability /= total;
  }
  return probabilities;
}

double sigmoid_of(double logit) { return 1.0 / (1.0 + std::exp(-logit)); }

double window_logit(const HeadInputs& inputs, int query_position, int key_position) {
  const std::vector<double> query = row_of(inputs.queries, query_position, inputs.key_width);
  const std::vector<double> key = row_of(inputs.keys, key_position, inputs.key_width);
  return dot_product(query, key) / std::sqrt(static_cast<double>(inputs.key_width)) + inputs.window_logit_shift;
}

// The window {n-w+1..n} and the sinks {j < s, j <= n}, each key once, as an explicit list.
std::vector<int> softmax_key_positions(const HeadInputs& inputs, int query_position) {
  std::vector<int> softmax_set;
  for (int key_position = 0; key_position <= query_position; ++key_position) {
    if (key_position < inputs.sink_token_count || query_position - key_position < inputs.window_size) {
      softmax_set.push_back(key_position);
    }
  }
  return softmax_set;
}

}  // namespace

std::vector<double> feature_map_row(const std::vector<double>& row, const std::vector<double>& feature_map) {
  const int width = static_cast<int>(row.size());
  std::vector<double> projected(width, 0.0);
  for (int output_column = 0; output_column < width; ++output_column) {
    for (int input_column = 0; input_column < width; ++input_column) {
      projected[output_column] += row[input_column] * feature_map[static_cast<std::size_t>(input_column) * width + output_column];
    }
  }
  std::vector<double> negated(projected);
  for (double& entry : negated) {
    entry = -entry;
  }
  std::vector<double> features = softmax_of(projected);
  const std::vector<double> negative_half = softmax_of(negated);
  features.insert(features.end(), negative_half.begin(), negative_half.end());
  for (double& feature : features) {
    feature = std::max(feature, kFeatureFloor);
  }
  return features;
}

std::vector<double> hybrid_output_row(const HeadInputs& inputs, int query_position) {
  const std::vector<int> softmax_set = softmax_key_positions(inputs, query_position);
  double window_maximum = -INFINITY;
  for (const int key_position : softmax_set) {
    window_maximum = std::max(window_maximum, window_logit(inputs, query_position, key_position));
  }
  const double gamma = sigmoid_of(inputs.window_gate_logit);
  const std::vector<double> query_features =
      feature_map_row(row_of(inputs.queries, query_position, inputs.key_width), inputs.query_feature_map);
  std::vector<double> numerator(inputs.value_width, 0.0);
  double denominator = 0.0;
  for (const int key_position : softmax_set) {
    const double weight = gamma * std::exp(window_logit(inputs, query_position, key_position) - window_maximum);
    denominator += weight;
    for (int column = 0; column < inputs.value_width; ++column) {
      numerator[column] += weight * inputs.values[static_cast<std::size_t>(key_position) * inputs.value_width + column];
    }
  }
  for (int key_position = inputs.sink_token_count; key_position <= query_position - inputs.window_size;
       ++key_position) {
    const std::vector<double> key_features =
        feature_map_row(row_of(inputs.keys, key_position, inputs.key_width), inputs.key_feature_map);
    const double weight = dot_product(query_features, key_features);
    denominator += weight;
    for (int column = 0; column < inputs.value_width; ++column) {
      numerator[column] += weight * inputs.values[static_cast<std::size_t>(key_position) * inputs.value_width + column];
    }
  }
  for (double& entry : numerator) {
    entry /= denominator;
  }
  return numerator;
}

std::vector<double> hybrid_output(const HeadInputs& inputs) {
  std::vector<double> output;
  for (int query_position = 0; query_position < inputs.token_count; ++query_position) {
    const std::vector<double> row = hybrid_output_row(inputs, query_position);
    output.insert(output.end(), row.begin(), row.end());
  }
  return output;
}

std::vector<double> causal_softmax_output(const HeadInputs& inputs) {
  std::vector<double> output;
  for (int query_position = 0; query_position < inputs.token_count; ++query_position) {
    std::vector<double> logits;
    for (int key_position = 0; key_position <= query_position; ++key_position) {
      logits.push_back(window_logit(inputs, query_position, key_position));
    }
    const std::vector<double> weights = softmax_of(logits);
    for (int column = 0; column < inputs.value_width; ++column) {
      double total = 0.0;
      for (int key_position = 0; key_position <= query_position; ++key_position) {
        total += weights[key_position] * inputs.values[static_cast<std::size_t>(key_position) * inputs.value_width + column];
      }
      output.push_back(total);
    }
  }
  return output;
}

}  // namespace hedgehog_oracle
