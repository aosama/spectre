#include "mixbench/caracal/direct_causal_convolution.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "mixbench/caracal/convolution_operands.hpp"

namespace mx = mlx::core;

namespace mixbench::caracal {

namespace {

// A full Toeplitz tensor is B * D * L^2 floats: 3 GiB for one GPT-2 block at
// L = 1024. Building it a slab of channels at a time caps each slab near
// 256 MiB so a CPU probe run does not exhaust memory.
constexpr std::int64_t kMaxToeplitzElementsPerSlab = std::int64_t{1} << 26;

// lag_of_entry[t, j] = t - j on and below the diagonal. Above it the lag is
// clamped to 0 only so the gather stays in range; those entries are masked out.
mx::array toeplitz_lags(int sequence_length, mx::StreamOrDevice stream) {
  const mx::array positions = mx::arange(sequence_length, mx::int32, stream);
  const mx::array lags = mx::subtract(mx::expand_dims(positions, 1, stream), mx::expand_dims(positions, 0, stream), stream);
  return mx::maximum(lags, mx::array(0, mx::int32), stream);
}

// values_slab and kernels_slab are channels-first (B, C, L); returns (B, C, L).
mx::array convolve_channel_slab(const mx::array& values_slab, const mx::array& kernels_slab, const mx::array& lags,
                                const mx::array& lower_triangle, mx::StreamOrDevice stream) {
  const mx::array toeplitz = mx::take(kernels_slab, lags, 2, stream);  // (B, C, L, L)
  const mx::array causal_toeplitz = mx::where(lower_triangle, toeplitz, mx::array(0.0f), stream);
  const mx::array mixed = mx::matmul(causal_toeplitz, mx::expand_dims(values_slab, -1, stream), stream);
  return mx::squeeze(mixed, -1, stream);
}

int channels_per_slab(int batch_size, int sequence_length, int channel_count) {
  const std::int64_t elements_per_channel = std::int64_t{batch_size} * sequence_length * sequence_length;
  const std::int64_t fitting_channels = kMaxToeplitzElementsPerSlab / elements_per_channel;
  return static_cast<int>(std::clamp<std::int64_t>(fitting_channels, 1, channel_count));
}

}  // namespace

mx::array direct_causal_convolution(const mx::array& values, const mx::array& kernels, mx::StreamOrDevice stream) {
  validate_convolution_operands(values, kernels);
  const int batch_size = values.shape(0);
  const int sequence_length = values.shape(1);
  const int channel_count = values.shape(2);
  const mx::array values_by_channel = mx::transpose(values, {0, 2, 1}, stream);
  const mx::array kernels_by_channel = mx::transpose(kernels, {0, 2, 1}, stream);
  const mx::array lags = toeplitz_lags(sequence_length, stream);
  const mx::array lower_triangle = mx::tril(mx::ones({sequence_length, sequence_length}, mx::bool_, stream), 0, stream);
  const int slab_width = channels_per_slab(batch_size, sequence_length, channel_count);
  std::vector<mx::array> slab_results;
  for (int slab_start = 0; slab_start < channel_count; slab_start += slab_width) {
    const int slab_end = std::min(slab_start + slab_width, channel_count);
    const mx::Shape slab_begin{0, slab_start, 0};
    const mx::Shape slab_stop{batch_size, slab_end, sequence_length};
    slab_results.push_back(convolve_channel_slab(mx::slice(values_by_channel, slab_begin, slab_stop, stream),
                                                 mx::slice(kernels_by_channel, slab_begin, slab_stop, stream), lags,
                                                 lower_triangle, stream));
  }
  return mx::transpose(mx::concatenate(slab_results, 1, stream), {0, 2, 1}, stream);
}

}  // namespace mixbench::caracal
