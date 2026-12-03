#include "mixbench/caracal/full_causal_convolution.hpp"

#include <stdexcept>
#include <string>

#include "mixbench/caracal/convolution_operands.hpp"
#include "mixbench/fft_length.hpp"

namespace mx = mlx::core;

namespace mixbench::caracal {

int exact_fft_length(int sequence_length) {
  if (sequence_length < 1) {
    throw std::invalid_argument("the sequence length must be >= 1");
  }
  return next_power_of_two(2 * sequence_length - 1);
}

mx::array full_causal_convolution(const mx::array& values, const mx::array& kernels, int fft_length,
                                  mx::StreamOrDevice stream) {
  validate_convolution_operands(values, kernels);
  const int sequence_length = values.shape(1);
  if (fft_length < sequence_length) {
    throw std::invalid_argument("fft_length " + std::to_string(fft_length) + " is shorter than the sequence length " +
                                std::to_string(sequence_length));
  }
  // Explicit n zero-pads the time axis (axis 1) up to fft_length; the length of
  // the inverse cannot be inferred from the bin count, so it is passed too.
  const mx::array value_spectra = mx::fft::rfft(values, fft_length, 1, mx::fft::FFTNorm::Backward, stream);
  const mx::array kernel_spectra = mx::fft::rfft(kernels, fft_length, 1, mx::fft::FFTNorm::Backward, stream);
  const mx::array circular_product = mx::fft::irfft(mx::multiply(value_spectra, kernel_spectra, stream), fft_length,
                                                    1, mx::fft::FFTNorm::Backward, stream);
  return mx::slice(circular_product, {0, 0, 0}, {values.shape(0), sequence_length, values.shape(2)}, stream);
}

mx::array full_causal_convolution(const mx::array& values, const mx::array& kernels, mx::StreamOrDevice stream) {
  validate_convolution_operands(values, kernels);
  return full_causal_convolution(values, kernels, exact_fft_length(values.shape(1)), stream);
}

}  // namespace mixbench::caracal
