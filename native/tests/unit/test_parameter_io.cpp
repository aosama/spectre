#include "mixbench/parameter_io.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"
#include "scoped_temp_path.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class ParameterIo : public support::DeviceTest {};

mixbench::NamedParameters sample_parameters(const mx::Device& device) {
  return {{"layers.0.mixer.query_weight",
           support::to_device_array(support::random_float_values(6, 1), {2, 3}, device)},
          {"layers.0.mixer.gate.modrelu_bias", support::to_device_array(support::random_float_values(4, 2), {1, 4}, device)},
          {"scalar_like", support::to_device_array({0.5f}, {1}, device)}};
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(ParameterIo);

TEST_P(ParameterIo, should_round_trip_every_tensor_bit_exactly) {
  const support::ScopedTempPath file("mixbench_parameter_io_round_trip.safetensors");
  const mixbench::NamedParameters original = sample_parameters(GetParam());
  mixbench::save_named_parameters(file.path(), original);
  const mixbench::NamedParameters loaded = mixbench::load_named_parameters(file.path());

  ASSERT_EQ(loaded.size(), original.size());
  for (const auto& [name, tensor] : original) {
    ASSERT_EQ(loaded.count(name), 1u) << name;
    EXPECT_EQ(loaded.at(name).shape(), tensor.shape()) << name;
    EXPECT_EQ(support::to_host_floats(loaded.at(name)), support::to_host_floats(tensor)) << name;  // exact, not close
  }
}

TEST_P(ParameterIo, should_round_trip_an_empty_parameter_set) {
  const support::ScopedTempPath file("mixbench_parameter_io_empty.safetensors");
  mixbench::save_named_parameters(file.path(), {});
  EXPECT_TRUE(mixbench::load_named_parameters(file.path()).empty());
}

TEST_P(ParameterIo, should_preserve_special_float_values_exactly) {
  const support::ScopedTempPath file("mixbench_parameter_io_special.safetensors");
  const mixbench::NamedParameters original = {
      {"special", support::to_device_array({0.0f, -0.0f, 1e-38f, 3.4e38f, -1.17549435e-38f}, {5}, GetParam())}};
  mixbench::save_named_parameters(file.path(), original);
  const std::vector<float> loaded = support::to_host_floats(mixbench::load_named_parameters(file.path()).at("special"));
  const std::vector<float> expected = support::to_host_floats(original.at("special"));
  for (std::size_t index = 0; index < expected.size(); ++index) {
    EXPECT_EQ(std::memcmp(&loaded[index], &expected[index], sizeof(float)), 0) << "entry " << index;
  }
}

TEST_P(ParameterIo, should_throw_a_runtime_error_for_a_missing_file) {
  const support::ScopedTempPath file("mixbench_parameter_io_absent.safetensors");
  EXPECT_THROW(mixbench::load_named_parameters(file.path()), std::runtime_error);
}

TEST_P(ParameterIo, should_throw_a_runtime_error_when_the_target_directory_does_not_exist) {
  const std::filesystem::path unwritable = std::filesystem::temp_directory_path() / "mixbench_no_such_dir" / "p.safetensors";
  EXPECT_THROW(mixbench::save_named_parameters(unwritable, sample_parameters(GetParam())), std::runtime_error);
}
