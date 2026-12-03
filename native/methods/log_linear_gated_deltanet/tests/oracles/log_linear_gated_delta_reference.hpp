#pragma once

// Plain-C++ double-precision references for log-linear Gated DeltaNet. NO MLX in here (Issue #5,
// trap 12). Two independent oracles that share nothing but the input struct:
//   per_token_outputs: buckets by the paper's greedy lowest-set-bit subtraction (not the XOR formula
//     the kernel uses), and every source token's contribution carried to the query through explicit
//     transition products, alpha_r (I - beta_r k_r k_r^T) for r = s+1..t;
//   cascade_outputs: the Fenwick recurrence, one d_v x d_k state per level in the paper's
//     orientation, with cascade, transition, write and read as separate steps.
#include <vector>

#include "gated_delta_reference.hpp"

namespace log_linear_gated_delta_oracle {

// The level of every source s = 0..query_position in the past of query_position, from the paper's
// construction: level 0 is {t}; then, with r = t, repeatedly take the lowest set bit b of r, put
// [r - b, r) at level log2(b) + 1, and set r -= b.
std::vector<int> greedy_bucket_levels(int query_position);

// level_weights is token_count x level_count, row-major: lambda_t^(l). Both return
// token_count x value_width outputs o_t = sum_l lambda_t^(l) S_t^(l) q_t.
std::vector<double> per_token_outputs(const gated_delta_oracle::HeadSequence& sequence,
                                      const std::vector<double>& level_weights, int level_count);
std::vector<double> cascade_outputs(const gated_delta_oracle::HeadSequence& sequence,
                                    const std::vector<double>& level_weights, int level_count);

}  // namespace log_linear_gated_delta_oracle
