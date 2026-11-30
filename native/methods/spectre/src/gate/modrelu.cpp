#include "mixbench/spectre/modrelu.hpp"

#include <complex>
#include <stdexcept>

namespace mx = mlx::core;

namespace mixbench::spectre {

namespace {

// |z| computed so that its gradient is finite at z = 0. sqrt has an infinite
// slope at 0 and the NaN it produces survives a later `where` (trap 5), so the
// square root only ever sees a safe positive operand and the zero case is
// selected afterwards.
mx::array safe_magnitude(const mx::array& real_part, const mx::array& imaginary_part,
                         mx::StreamOrDevice stream) {
  const mx::array squared_magnitude =
      mx::add(mx::square(real_part, stream), mx::square(imaginary_part, stream), stream);
  const mx::array is_nonzero = mx::greater(squared_magnitude, mx::array(0.0f), stream);
  const mx::array safe_squared = mx::where(is_nonzero, squared_magnitude, mx::array(1.0f), stream);
  return mx::where(is_nonzero, mx::sqrt(safe_squared, stream), mx::array(0.0f), stream);
}

}  // namespace

ComplexParts modrelu_parts(const mx::array& real_part, const mx::array& imaginary_part,
                           const mx::array& magnitude_bias, mx::StreamOrDevice stream) {
  if (real_part.shape() != imaginary_part.shape()) {
    throw std::invalid_argument("real and imaginary parts must have the same shape");
  }
  const mx::array magnitude = safe_magnitude(real_part, imaginary_part, stream);
  const mx::array shifted_magnitude = mx::add(magnitude, magnitude_bias, stream);
  const mx::array is_nonzero = mx::greater(magnitude, mx::array(0.0f), stream);
  // Dividing by a safe magnitude BEFORE selecting: s / |z| is NaN at z = 0 and
  // that NaN would still flow into the gradient through an unselected branch.
  const mx::array safe_divisor = mx::where(is_nonzero, magnitude, mx::array(1.0f), stream);
  const mx::array keeps_entry =
      mx::logical_and(mx::greater(shifted_magnitude, mx::array(0.0f), stream), is_nonzero, stream);
  const mx::array scale = mx::where(
      keeps_entry, mx::divide(shifted_magnitude, safe_divisor, stream), mx::array(0.0f), stream);
  return ComplexParts{mx::multiply(real_part, scale, stream), mx::multiply(imaginary_part, scale, stream)};
}

mx::array make_complex(const mx::array& real_part, const mx::array& imaginary_part,
                       mx::StreamOrDevice stream) {
  const mx::array imaginary_unit(std::complex<float>(0.0f, 1.0f));
  return mx::add(mx::astype(real_part, mx::complex64, stream),
                 mx::multiply(mx::astype(imaginary_part, mx::complex64, stream), imaginary_unit, stream),
                 stream);
}

mx::array modrelu(const mx::array& complex_values, const mx::array& magnitude_bias,
                  mx::StreamOrDevice stream) {
  if (complex_values.dtype() != mx::complex64) {
    throw std::invalid_argument("modrelu expects a complex64 array");
  }
  const ComplexParts activated = modrelu_parts(mx::real(complex_values, stream),
                                               mx::imag(complex_values, stream), magnitude_bias, stream);
  return make_complex(activated.real, activated.imaginary, stream);
}

}  // namespace mixbench::spectre
