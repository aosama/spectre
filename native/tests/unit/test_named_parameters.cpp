#include "spectre/named_parameters.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = spectre::testing;

namespace {

class NamedParametersTest : public support::DeviceTest {};

}  // namespace

SPECTRE_INSTANTIATE_DEVICE_TESTS(NamedParametersTest);

TEST_P(NamedParametersTest, should_prepend_the_prefix_to_a_name) {
  EXPECT_EQ(spectre::prefixed_name("layers.3.mixer.", "query_weight"), "layers.3.mixer.query_weight");
  EXPECT_EQ(spectre::prefixed_name("", "query_weight"), "query_weight");
}

TEST_P(NamedParametersTest, should_return_a_parameter_with_the_expected_shape) {
  const spectre::NamedParameters parameters = {{"a.weight", mx::zeros({2, 3}, mx::float32, GetParam())}};
  EXPECT_EQ(spectre::require_parameter(parameters, "a.weight", {2, 3}).shape(), (mx::Shape{2, 3}));
}

TEST_P(NamedParametersTest, should_name_the_missing_parameter_in_the_error) {
  const spectre::NamedParameters parameters;
  try {
    spectre::require_parameter(parameters, "layers.0.mixer.query_weight", {1});
    FAIL() << "expected std::invalid_argument";
  } catch (const std::invalid_argument& rejection) {
    EXPECT_NE(std::string(rejection.what()).find("layers.0.mixer.query_weight"), std::string::npos);
  }
}

TEST_P(NamedParametersTest, should_reject_a_parameter_with_the_wrong_shape) {
  const spectre::NamedParameters parameters = {{"a.weight", mx::zeros({2, 3}, mx::float32, GetParam())}};
  try {
    spectre::require_parameter(parameters, "a.weight", {3, 2});
    FAIL() << "expected std::invalid_argument";
  } catch (const std::invalid_argument& rejection) {
    const std::string message = rejection.what();
    EXPECT_NE(message.find("(2, 3)"), std::string::npos);
    EXPECT_NE(message.find("(3, 2)"), std::string::npos);
  }
}

TEST_P(NamedParametersTest, should_add_parameters_under_a_prefix) {
  spectre::NamedParameters destination;
  const spectre::NamedParameters source = {{"w", mx::zeros({1}, mx::float32, GetParam())},
                                           {"gate.b", mx::zeros({2}, mx::float32, GetParam())}};
  spectre::add_with_prefix(destination, "layers.1.", source);
  EXPECT_EQ(destination.size(), 2u);
  EXPECT_EQ(destination.count("layers.1.w"), 1u);
  EXPECT_EQ(destination.count("layers.1.gate.b"), 1u);
}

TEST_P(NamedParametersTest, should_reject_a_duplicate_name_when_adding) {
  spectre::NamedParameters destination = {{"layers.1.w", mx::zeros({1}, mx::float32, GetParam())}};
  const spectre::NamedParameters source = {{"w", mx::zeros({1}, mx::float32, GetParam())}};
  EXPECT_THROW(spectre::add_with_prefix(destination, "layers.1.", source), std::invalid_argument);
}

TEST_P(NamedParametersTest, should_keep_names_in_sorted_order_for_deterministic_iteration) {
  const spectre::NamedParameters parameters = {{"b", mx::zeros({1}, mx::float32, GetParam())},
                                               {"a", mx::zeros({1}, mx::float32, GetParam())},
                                               {"c", mx::zeros({1}, mx::float32, GetParam())}};
  std::string joined_names;
  for (const auto& entry : parameters) joined_names += entry.first;
  EXPECT_EQ(joined_names, "abc");
}
