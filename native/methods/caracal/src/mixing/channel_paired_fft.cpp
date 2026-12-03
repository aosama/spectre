#include "mixbench/caracal/channel_paired_fft.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mx = mlx::core;

namespace mixbench::caracal {

namespace {

void validate_channel_rows(const mx::array& channel_rows, mx::Dtype expected_dtype, const std::string& caller) {
  if (channel_rows.ndim() < 2) {
    throw std::invalid_argument(caller + " takes (..., C, N) rows");
  }
  if (channel_rows.dtype() != expected_dtype) {
    throw std::invalid_argument(caller + (expected_dtype == mx::float32 ? " takes float32 rows"
                                                                        : " takes complex64 spectra"));
  }
}

// Truncation is refused because MLX implements it as a slice, which the GPU
// kernel cannot read in place; the copy fft_op then makes puts axis 0 fastest
// and would pair rows of different leading indices again.
void validate_row_length(int row_length, int fft_length, const std::string& caller) {
  if (row_length > fft_length) {
    throw std::invalid_argument(caller + ": the FFT length must be at least the row length");
  }
}

// Row-contiguous with an even channel count, so the GPU kernel reads the rows in
// place and its packed pairs (rows 2m, 2m + 1) never span two leading indices.
mx::array with_pairable_channels(const mx::array& channel_rows, mx::StreamOrDevice stream) {
  const int channel_axis = channel_rows.ndim() - 2;
  if (channel_rows.shape(channel_axis) % 2 == 0) {
    return mx::contiguous(channel_rows, false, stream);
  }
  std::vector<std::pair<int, int>> one_zero_channel(channel_rows.ndim(), {0, 0});
  one_zero_channel[channel_axis] = {0, 1};
  const mx::array zero(0.0f, channel_rows.dtype());
  // pad allocates a fresh row-contiguous array, so no extra contiguous copy is needed.
  return mx::pad(channel_rows, one_zero_channel, zero, "constant", stream);
}

// Drops the zero channel with_pairable_channels may have added.
mx::array without_added_channel(const mx::array& transformed_rows, int channel_count, mx::StreamOrDevice stream) {
  if (transformed_rows.shape(-2) == channel_count) {
    return transformed_rows;
  }
  mx::Shape stop = transformed_rows.shape();
  stop[stop.size() - 2] = channel_count;
  return mx::slice(transformed_rows, mx::Shape(stop.size(), 0), stop, stream);
}

}  // namespace

mx::array channel_paired_rfft(const mx::array& channel_rows, int fft_length, mx::StreamOrDevice stream) {
  validate_channel_rows(channel_rows, mx::float32, "channel_paired_rfft");
  validate_row_length(channel_rows.shape(-1), fft_length, "channel_paired_rfft");
  const mx::array spectra = mx::fft::rfft(with_pairable_channels(channel_rows, stream), fft_length, -1,
                                          mx::fft::FFTNorm::Backward, stream);
  return without_added_channel(spectra, channel_rows.shape(-2), stream);
}

mx::array channel_paired_irfft(const mx::array& channel_spectra, int fft_length, mx::StreamOrDevice stream) {
  validate_channel_rows(channel_spectra, mx::complex64, "channel_paired_irfft");
  if (fft_length < 1 || channel_spectra.shape(-1) != fft_length / 2 + 1) {
    throw std::invalid_argument("channel_paired_irfft: the spectra must hold exactly fft_length / 2 + 1 bins");
  }
  const mx::array rows = mx::fft::irfft(with_pairable_channels(channel_spectra, stream), fft_length, -1,
                                        mx::fft::FFTNorm::Backward, stream);
  return without_added_channel(rows, channel_spectra.shape(-2), stream);
}

}  // namespace mixbench::caracal
