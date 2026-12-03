#include "mixbench/caracal/channel_paired_fft.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace caracal = mixbench::caracal;
namespace support = mixbench::testing;

namespace {

class ChannelPairedFft : public support::DeviceTest {};

// (block_count, channel_count, block_width) rows, the channel-last layout the
// blocked convolution hands over. A block is one leading index: rows of
// different blocks must never share rounding.
struct BlockRows {
  int block_count;
  int channel_count;
  int block_width;

  mx::Shape shape() const { return {block_count, channel_count, block_width}; }
  std::size_t block_size() const { return static_cast<std::size_t>(channel_count) * block_width; }
  std::string label() const {
    return "blocks " + std::to_string(block_count) + ", channels " + std::to_string(channel_count) + ", width " +
           std::to_string(block_width);
  }
};

std::vector<float> with_one_large_block(std::vector<float> block_values, const BlockRows& rows, int large_block) {
  for (std::size_t entry = large_block * rows.block_size(); entry < (large_block + 1) * rows.block_size(); ++entry) {
    block_values[entry] = block_values[entry] * 1000.0f + 1000.0f;
  }
  return block_values;
}

// Largest |left - right| outside block `skipped_block` of two host tensors laid out (block_count, ...).
double worst_difference_outside_block(const std::vector<float>& left, const std::vector<float>& right,
                                      int block_count, int skipped_block) {
  const std::size_t block_size = left.size() / block_count;
  double worst = 0.0;
  for (std::size_t entry = 0; entry < left.size(); ++entry) {
    if (static_cast<int>(entry / block_size) != skipped_block) {
      worst = std::max(worst, static_cast<double>(std::abs(left[entry] - right[entry])));
    }
  }
  return worst;
}

// Half spectra (as interleaved real and imaginary floats) and their inverse.
struct TransformedRows {
  std::vector<float> spectrum_floats;
  std::vector<float> round_trip;
};

TransformedRows transformed(const std::vector<float>& block_values, const BlockRows& rows, int fft_length,
                            const mx::Device& device) {
  const mx::array spectra =
      caracal::channel_paired_rfft(support::to_device_array(block_values, rows.shape(), device), fft_length, device);
  const mx::array interleaved = mx::stack({mx::real(spectra, device), mx::imag(spectra, device)}, -1, device);
  return {support::to_host_floats(interleaved),
          support::to_host_floats(caracal::channel_paired_irfft(spectra, fft_length, device))};
}

void expect_other_blocks_untouched(const BlockRows& rows, int fft_length, int large_block, const mx::Device& device) {
  SCOPED_TRACE(rows.label() + ", large block " + std::to_string(large_block));
  const std::vector<float> block_values =
      support::random_float_values(rows.block_count * rows.block_size(), 17);
  const TransformedRows baseline = transformed(block_values, rows, fft_length, device);
  const TransformedRows changed =
      transformed(with_one_large_block(block_values, rows, large_block), rows, fft_length, device);
  EXPECT_EQ(worst_difference_outside_block(baseline.spectrum_floats, changed.spectrum_floats, rows.block_count,
                                           large_block),
            0.0);
  EXPECT_EQ(worst_difference_outside_block(baseline.round_trip, changed.round_trip, rows.block_count, large_block),
            0.0);
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(ChannelPairedFft);

TEST_P(ChannelPairedFft, should_leave_every_other_block_bit_identical_when_one_block_grows_large) {
  // Odd channel counts are where a packed pair would otherwise straddle two blocks.
  for (const BlockRows rows : {BlockRows{4, 1, 16}, BlockRows{5, 3, 16}, BlockRows{4, 4, 256}}) {
    for (const int large_block : {1, rows.block_count - 1}) {
      expect_other_blocks_untouched(rows, 2 * rows.block_width, large_block, GetParam());
    }
  }
}

TEST_P(ChannelPairedFft, should_keep_blocks_independent_at_the_smallest_and_four_step_fft_lengths) {
  // Length 2 is the smallest padded transform; 8192 is past MLX's 4096-point
  // single-threadgroup limit, where the GPU switches to its four-step algorithm.
  expect_other_blocks_untouched(BlockRows{3, 1, 1}, 2, 1, GetParam());
  expect_other_blocks_untouched(BlockRows{3, 1, 4096}, 8192, 0, GetParam());
}

TEST_P(ChannelPairedFft, should_match_the_mlx_real_fft_and_return_the_zero_padded_rows) {
  const BlockRows rows{3, 3, 24};
  const mx::array signal = support::to_device_array(
      support::random_float_values(rows.block_count * rows.block_size(), 23), rows.shape(), GetParam());
  const mx::array spectra = caracal::channel_paired_rfft(signal, 64, GetParam());
  const mx::array expected_spectra = mx::fft::rfft(signal, 64, -1, mx::fft::FFTNorm::Backward, GetParam());
  EXPECT_EQ(spectra.shape(), expected_spectra.shape());
  EXPECT_TRUE(mx::allclose(spectra, expected_spectra, 1e-5, 1e-4, false, GetParam()).item<bool>());
  const mx::array padded_signal = mx::pad(signal, {{0, 0}, {0, 0}, {0, 40}}, mx::array(0.0f), "constant", GetParam());
  EXPECT_TRUE(
      mx::allclose(caracal::channel_paired_irfft(spectra, 64, GetParam()), padded_signal, 1e-5, 1e-5, false,
                   GetParam())
          .item<bool>());
}

TEST_P(ChannelPairedFft, should_reject_wrong_dtypes_ranks_a_truncating_length_and_a_mismatched_bin_count) {
  const mx::array rows = mx::ones({2, 8}, mx::float32, GetParam());
  const mx::array spectra = caracal::channel_paired_rfft(rows, 16, GetParam());
  EXPECT_THROW(caracal::channel_paired_rfft(mx::astype(rows, mx::float16), 16, GetParam()), std::invalid_argument);
  EXPECT_THROW(caracal::channel_paired_rfft(mx::ones({8}, mx::float32, GetParam()), 16, GetParam()),
               std::invalid_argument);
  EXPECT_THROW(caracal::channel_paired_rfft(rows, 4, GetParam()), std::invalid_argument);
  EXPECT_THROW(caracal::channel_paired_irfft(rows, 16, GetParam()), std::invalid_argument);
  EXPECT_THROW(caracal::channel_paired_irfft(spectra, 32, GetParam()), std::invalid_argument);
  EXPECT_THROW(caracal::channel_paired_irfft(spectra, 0, GetParam()), std::invalid_argument);
}
