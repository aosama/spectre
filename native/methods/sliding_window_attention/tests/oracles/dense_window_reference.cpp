#include "dense_window_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace sliding_window_oracle {

namespace {

std::size_t head_offset(const HeadShape& shape, int batch_index, int head_index, int token_index) {
  return ((static_cast<std::size_t>(batch_index) * shape.head_count + head_index) * shape.token_count + token_index) *
         shape.head_width;
}

double dot_product(const std::vector<double>& left, std::size_t left_offset, const std::vector<double>& right,
                   std::size_t right_offset, int width) {
  double sum_of_products = 0.0;
  for (int component = 0; component < width; ++component) {
    sum_of_products += left[left_offset + static_cast<std::size_t>(component)] *
                       right[right_offset + static_cast<std::size_t>(component)];
  }
  return sum_of_products;
}

// Attention weights of one query over the keys it may read, in the order of key_positions.
std::vector<double> window_weights(const HeadShape& shape, const std::vector<double>& queries,
                                   const std::vector<double>& keys, int batch_index, int head_index, int query_index,
                                   const std::vector<int>& key_positions) {
  const double scale = 1.0 / std::sqrt(static_cast<double>(shape.head_width));
  std::vector<double> scores;
  for (const int key_index : key_positions) {
    scores.push_back(scale * dot_product(queries, head_offset(shape, batch_index, head_index, query_index), keys,
                                         head_offset(shape, batch_index, head_index, key_index), shape.head_width));
  }
  const double highest_score = *std::max_element(scores.begin(), scores.end());
  double normalizer = 0.0;
  for (double& score : scores) {
    score = std::exp(score - highest_score);
    normalizer += score;
  }
  for (double& weight : scores) {
    weight /= normalizer;
  }
  return scores;
}

// Row-major (rows, columns) times (columns, output_width) plus a bias row.
std::vector<double> affine_rows(const std::vector<double>& rows, int row_count, int column_count,
                                const std::vector<double>& weight, int output_width, const std::vector<double>& bias) {
  std::vector<double> product(static_cast<std::size_t>(row_count) * output_width);
  for (int row_index = 0; row_index < row_count; ++row_index) {
    for (int output_index = 0; output_index < output_width; ++output_index) {
      double sum_of_products = bias[static_cast<std::size_t>(output_index)];
      for (int column_index = 0; column_index < column_count; ++column_index) {
        sum_of_products += rows[static_cast<std::size_t>(row_index) * column_count + column_index] *
                           weight[static_cast<std::size_t>(column_index) * output_width + output_index];
      }
      product[static_cast<std::size_t>(row_index) * output_width + output_index] = sum_of_products;
    }
  }
  return product;
}

// One third (0 queries, 1 keys, 2 values) of the fused projection, regrouped by head.
std::vector<double> heads_of_third(const MixerShape& shape, const std::vector<double>& projection, int third) {
  const int head_width = shape.d_model / shape.head_count;
  const HeadShape heads{shape.batch_size, shape.head_count, shape.token_count, head_width};
  std::vector<double> by_head(static_cast<std::size_t>(shape.batch_size) * shape.head_count * shape.token_count *
                              head_width);
  for (int batch_index = 0; batch_index < shape.batch_size; ++batch_index) {
    for (int token_index = 0; token_index < shape.token_count; ++token_index) {
      for (int head_index = 0; head_index < shape.head_count; ++head_index) {
        for (int component = 0; component < head_width; ++component) {
          const std::size_t source = (static_cast<std::size_t>(batch_index) * shape.token_count + token_index) *
                                         (3U * shape.d_model) +
                                     static_cast<std::size_t>(third * shape.d_model + head_index * head_width + component);
          by_head[head_offset(heads, batch_index, head_index, token_index) + static_cast<std::size_t>(component)] =
              projection[source];
        }
      }
    }
  }
  return by_head;
}

std::vector<double> merge_heads(const MixerShape& shape, const std::vector<double>& by_head) {
  const int head_width = shape.d_model / shape.head_count;
  const HeadShape heads{shape.batch_size, shape.head_count, shape.token_count, head_width};
  std::vector<double> token_major(static_cast<std::size_t>(shape.batch_size) * shape.token_count * shape.d_model);
  for (int batch_index = 0; batch_index < shape.batch_size; ++batch_index) {
    for (int token_index = 0; token_index < shape.token_count; ++token_index) {
      for (int head_index = 0; head_index < shape.head_count; ++head_index) {
        for (int component = 0; component < head_width; ++component) {
          token_major[(static_cast<std::size_t>(batch_index) * shape.token_count + token_index) * shape.d_model +
                      static_cast<std::size_t>(head_index * head_width + component)] =
              by_head[head_offset(heads, batch_index, head_index, token_index) + static_cast<std::size_t>(component)];
        }
      }
    }
  }
  return token_major;
}

}  // namespace

std::vector<int> visible_key_positions(int query_index, int window_size, int sink_token_count) {
  std::vector<int> key_positions;
  for (int key_index = 0; key_index <= query_index; ++key_index) {
    const bool is_sink = key_index < sink_token_count;
    const bool is_inside_band = query_index - key_index < window_size;
    if (is_sink || is_inside_band) {
      key_positions.push_back(key_index);
    }
  }
  return key_positions;
}

std::vector<double> windowed_attention(const HeadShape& shape, const std::vector<double>& queries,
                                       const std::vector<double>& keys, const std::vector<double>& values,
                                       int window_size, int sink_token_count) {
  std::vector<double> mixed(queries.size(), 0.0);
  for (int batch_index = 0; batch_index < shape.batch_size; ++batch_index) {
    for (int head_index = 0; head_index < shape.head_count; ++head_index) {
      for (int query_index = 0; query_index < shape.token_count; ++query_index) {
        const std::vector<int> key_positions = visible_key_positions(query_index, window_size, sink_token_count);
        const std::vector<double> weights =
            window_weights(shape, queries, keys, batch_index, head_index, query_index, key_positions);
        for (std::size_t weight_index = 0; weight_index < weights.size(); ++weight_index) {
          const std::size_t value_offset = head_offset(shape, batch_index, head_index, key_positions[weight_index]);
          const std::size_t mixed_offset = head_offset(shape, batch_index, head_index, query_index);
          for (int component = 0; component < shape.head_width; ++component) {
            mixed[mixed_offset + static_cast<std::size_t>(component)] +=
                weights[weight_index] * values[value_offset + static_cast<std::size_t>(component)];
          }
        }
      }
    }
  }
  return mixed;
}

std::vector<double> windowed_mixer(const MixerShape& shape, const MixerWeights& weights,
                                   const std::vector<double>& hidden, int window_size, int sink_token_count) {
  const int row_count = shape.batch_size * shape.token_count;
  const std::vector<double> projection = affine_rows(hidden, row_count, shape.d_model, weights.query_key_value_weight,
                                                     3 * shape.d_model, weights.query_key_value_bias);
  const HeadShape heads{shape.batch_size, shape.head_count, shape.token_count, shape.d_model / shape.head_count};
  const std::vector<double> mixed_heads =
      windowed_attention(heads, heads_of_third(shape, projection, 0), heads_of_third(shape, projection, 1),
                         heads_of_third(shape, projection, 2), window_size, sink_token_count);
  return affine_rows(merge_heads(shape, mixed_heads), row_count, shape.d_model, weights.output_weight, shape.d_model,
                     weights.output_bias);
}

}  // namespace sliding_window_oracle
