#pragma once

// Plain-C++ double-precision references for the Gated DeltaNet mixer. NO MLX in here (Issue #5,
// trap 12): the oracle must not share a code path with what it checks. The rule is run token by
// token on the paper's own S (d_v x d_k), with decay, erase, write and read as separate steps; there
// are no chunks, no cumulative decays, no triangular solves and no transposed state.
#include <vector>

namespace gated_delta_oracle {

// One head. Row-major: queries and keys are token_count x key_width, values token_count x value_width.
struct HeadSequence {
  int token_count = 0;
  int key_width = 0;
  int value_width = 0;
  std::vector<double> queries;
  std::vector<double> keys;
  std::vector<double> values;
  std::vector<double> log_decays;       // token_count
  std::vector<double> write_strengths;  // token_count
};

struct HeadRun {
  std::vector<double> outputs;      // token_count x value_width: o_t = S_t q_t
  std::vector<double> final_state;  // value_width x key_width: S_N, the paper's orientation
};

// S <- alpha S; S <- S - beta (S k) k^T; S <- S + beta v k^T; o = S q, one token at a time.
HeadRun sequential_delta_rule(const HeadSequence& sequence);

// sum_t v_t k_t^T (value_width x key_width): what the state must equal when alpha = beta = 1 and the
// keys are orthonormal, computed with no erase step at all.
std::vector<double> plain_outer_product_sum(const HeadSequence& sequence);

// Inverse of a unit lower-triangular size x size matrix (row-major) by forward substitution,
// reading only the strictly lower part.
std::vector<double> unit_lower_triangular_inverse(const std::vector<double>& unit_lower, int size);

// Everything one gated_delta mixer layer holds, row-major with (in, out) weights like the bench.
struct MixerWeights {
  int d_model = 0;
  int head_count = 0;
  std::vector<double> query_key_value_weight;  // d_model x 3 d_model
  std::vector<double> query_key_value_bias;    // 3 d_model
  std::vector<double> output_weight;           // d_model x d_model
  std::vector<double> output_bias;             // d_model
  std::vector<double> decay_gate_weight;       // d_model x heads
  std::vector<double> decay_gate_bias;         // heads
  std::vector<double> decay_rate_log;          // heads
  std::vector<double> write_gate_weight;       // d_model x heads
  std::vector<double> write_gate_bias;         // heads
  std::vector<double> readout_scale;           // heads
  std::vector<double> output_gate_weight;      // d_model x d_model
};

// The whole mixer for one sequence: hidden is token_count x d_model, returns token_count x d_model.
// Gates, unit-length q/k and the output gate are written out per token and head from the paper's
// formulas; the rule itself is sequential_delta_rule.
std::vector<double> mixer_output(const MixerWeights& weights, const std::vector<double>& hidden, int token_count);

}  // namespace gated_delta_oracle
