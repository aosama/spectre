#pragma once

// Shared plumbing for tests that touch MLX: run each test on both devices and
// move data between plain C++ vectors and MLX arrays.
#include <gtest/gtest.h>
#include <mlx/mlx.h>

#include "mixbench/matmul_precision.hpp"

#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace mixbench::testing {

namespace mx = mlx::core;

// Parameterized-test base: GetParam() is the device the test must run on.
// The default device is switched too, so code that takes no explicit stream (for
// example functions handed to value_and_grad) runs on the device under test.
// Matmul precision is pinned to full float32: the tolerances are float32
// tolerances, and MLX's TF32 default on M5-class GPUs alone exceeds them.
class DeviceTest : public ::testing::TestWithParam<mx::Device> {
 protected:
  void SetUp() override {
    previous_default_device_ = mx::default_device();
    previous_matmul_precision_ = mixbench::current_matmul_precision();
    mx::set_default_device(GetParam());
    mixbench::apply_matmul_precision(mixbench::MatmulPrecision::Float32);
  }
  void TearDown() override {
    mx::set_default_device(previous_default_device_);
    mixbench::apply_matmul_precision(previous_matmul_precision_);
  }

 private:
  mx::Device previous_default_device_ = mx::default_device();
  mixbench::MatmulPrecision previous_matmul_precision_ = mixbench::MatmulPrecision::Float32;
};

inline std::string device_test_suffix(const ::testing::TestParamInfo<mx::Device>& device_info) {
  return device_info.param.type == mx::Device::cpu ? "cpu" : "gpu";
}

// Test names end in /cpu or /gpu so CI can drop the GPU variants with one filter.
#define MIXBENCH_INSTANTIATE_DEVICE_TESTS(suite_name)                                           \
  INSTANTIATE_TEST_SUITE_P(Devices, suite_name,                                                \
                           ::testing::Values(mlx::core::Device(mlx::core::Device::cpu),        \
                                             mlx::core::Device(mlx::core::Device::gpu)),       \
                           ::mixbench::testing::device_test_suffix)

// Deterministic standard-normal values; float so MLX and the double oracle see identical inputs.
inline std::vector<float> random_float_values(std::size_t value_count, unsigned seed) {
  std::mt19937 random_engine(seed);
  std::normal_distribution<float> standard_normal(0.0f, 1.0f);
  std::vector<float> values(value_count);
  for (float& value : values) {
    value = standard_normal(random_engine);
  }
  return values;
}

inline mx::array to_device_array(const std::vector<float>& values, const mx::Shape& shape,
                                 const mx::Device& device) {
  return mx::copy(mx::array(values.begin(), shape, mx::float32), device);
}

// Evaluates (MLX is lazy) and copies the array back as float32 host values in
// row-major order. data<T>() ignores strides, and ops such as take return
// transposed views, so the array must be made contiguous first; skipping that
// silently scrambles batched results.
inline std::vector<float> to_host_floats(const mx::array& device_array) {
  mx::array float_array = mx::contiguous(mx::astype(device_array, mx::float32));
  mx::eval(float_array);
  return std::vector<float>(float_array.data<float>(), float_array.data<float>() + float_array.size());
}

inline std::vector<double> widen_to_double(const std::vector<float>& values) {
  return std::vector<double>(values.begin(), values.end());
}

// True when every |actual - expected| <= atol + rtol * |expected|; otherwise the
// failure message names the worst entry so a tolerance miss is easy to diagnose.
inline ::testing::AssertionResult is_close(const std::vector<float>& actual,
                                           const std::vector<double>& expected, double atol,
                                           double rtol) {
  if (actual.size() != expected.size()) {
    return ::testing::AssertionFailure()
           << "size mismatch: " << actual.size() << " vs " << expected.size();
  }
  std::size_t worst_index = 0;
  double worst_excess = -1.0;
  for (std::size_t index = 0; index < actual.size(); ++index) {
    const double excess = std::abs(actual[index] - expected[index]) - atol - rtol * std::abs(expected[index]);
    if (excess > worst_excess) {
      worst_excess = excess;
      worst_index = index;
    }
  }
  if (worst_excess <= 0.0) {
    return ::testing::AssertionSuccess();
  }
  return ::testing::AssertionFailure()
         << "entry " << worst_index << ": actual " << actual[worst_index] << " vs expected "
         << expected[worst_index] << " (atol " << atol << ", rtol " << rtol << ")";
}

}  // namespace mixbench::testing
