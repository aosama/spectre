#pragma once

#include <vector>

// Plain C++ double-precision reference for the Caracal Multi-Head Fourier layer
// (Issue #5, trap 12). It includes no MLX and no FFT: the mixing step is the
// literal O(L^2) sum, so it cannot repeat a mistake in the FFT path it checks.
//
// Tensors are row-major flat vectors: hidden states are [batch][position][channel];
// weights are stored (in, out) as in the bench.
namespace mixbench::caracal::oracle {

// result[b][t][c] = sum_{j = 0..t} values[b][j][c] * kernels[b][t - j][c].
std::vector<double> naive_full_causal_convolution(const std::vector<double>& values, const std::vector<double>& kernels,
                                                  int batch_size, int sequence_length, int channel_count);

struct NaiveCaracalParameters {
  std::vector<double> pre_convolution_weight;  // [channel][3], oldest tap first
  std::vector<double> inner_norm_weight;       // [channel]
  std::vector<double> inner_norm_bias;         // [channel]
  std::vector<double> value_weight;            // [in][out]
  std::vector<double> value_bias;              // [channel]
  std::vector<double> gate_input_weight;       // [in][out]
  std::vector<double> gate_output_weight;      // [head][in][out]
  std::vector<double> gate_output_bias;        // [channel]
  std::vector<double> output_weight;           // [in][out]
  std::vector<double> output_bias;             // [channel]
};

// The whole layer: pre-convolution (zero left padding), LayerNorm (eps 1e-5,
// biased variance), value stream, SiLU gate stream with a block-diagonal second
// projection, the direct causal sum above, and the output projection.
std::vector<double> naive_caracal_layer(const NaiveCaracalParameters& parameters, const std::vector<double>& hidden_states,
                                        int batch_size, int sequence_length, int channel_count, int head_count);

}  // namespace mixbench::caracal::oracle
