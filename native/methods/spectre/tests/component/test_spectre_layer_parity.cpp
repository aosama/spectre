// Parity of the C++ SPECTRE layer with the Python reference (Issue #5, T1.6).
//
// Fixtures were written by the Python reference's tools/parity_fixtures/export_parity_fixtures.py,
// which T6.1 removed; the committed files are now the permanent record of what Python computed.
// They hold parameters already in the C++ names and layouts, the input, a fixed cotangent, the
// Python output and the Python gradients of sum(output * cotangent). No Python is needed to run this.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include "mlx_test_support.hpp"
#include "mixbench/spectre/chunk0_initialization.hpp"
#include "mixbench/parameter_io.hpp"
#include "mixbench/spectre/spectre_layer.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

constexpr int kDModel = 32;
constexpr int kHeadCount = 4;
constexpr int kNFft = 64;
constexpr int kGateHiddenWidth = 16;
constexpr int kCausalChunkCount = 4;
constexpr double kForwardAtol = 1e-4;
constexpr double kForwardRtol = 1e-4;
constexpr double kGradientAtol = 1e-4;  // plus kGradientRtol * |expected|
constexpr double kGradientRtol = 1e-3;
constexpr char kFixtureProvenanceHint[] =
    "fixtures are the committed record of the Python reference removed in Issue #5 T6.1; "
    "restore them from git instead of regenerating them";

class SpectreLayerParity : public support::DeviceTest {};

struct FixtureCase {
  std::string layout;  // legacy, r10 or r11
  std::string gate;    // allpass or random
};

const std::vector<FixtureCase>& all_fixture_cases() {
  static const std::vector<FixtureCase> cases = {{"legacy", "allpass"}, {"legacy", "random"}, {"r10", "allpass"},
                                                 {"r10", "random"},     {"r11", "allpass"},    {"r11", "random"}};
  return cases;
}

mixbench::spectre::SpectreLayerConfig config_for(const FixtureCase& fixture_case) {
  if (fixture_case.layout == "legacy") {
    return {kDModel, kHeadCount, kNFft, kGateHiddenWidth, 0, mixbench::spectre::GatePooling::WholeWindowLegacy};
  }
  return {kDModel, kHeadCount, kNFft, kGateHiddenWidth, kCausalChunkCount, mixbench::spectre::GatePooling::CausalPrefixMean};
}

mixbench::NamedParameters load_fixture(const FixtureCase& fixture_case) {
  const std::filesystem::path file_path = std::filesystem::path(SPECTRE_FIXTURE_DIR) /
                                          ("spectre_layer_" + fixture_case.layout + "_" + fixture_case.gate + ".safetensors");
  try {
    return mixbench::load_named_parameters(file_path);
  } catch (const std::exception& load_error) {
    ADD_FAILURE() << load_error.what() << "; " << kFixtureProvenanceHint;
    throw;
  }
}

// The parameter names in the deterministic (sorted) order the gradient closure uses.
std::vector<std::string> parameter_names() {
  std::vector<std::string> names;
  for (const auto& entry : mixbench::spectre::to_named_parameters(mixbench::spectre::make_spectre_layer_parameters(
           {kDModel, kHeadCount, kNFft, kGateHiddenWidth, kCausalChunkCount, mixbench::spectre::GatePooling::CausalPrefixMean}, 1))) {
    names.push_back(entry.first);
  }
  return names;
}

// Fixture tensors do not carry a device; move them to the one under test.
mx::array on_device(const mx::array& tensor, const mx::Device& device) { return mx::copy(tensor, device); }

mixbench::NamedParameters parameters_on_device(const mixbench::NamedParameters& fixture, const std::string& prefix,
                                              const mx::Device& device) {
  mixbench::NamedParameters selected;
  for (const std::string& name : parameter_names()) {
    selected.emplace(name, on_device(fixture.at(prefix + name), device));
  }
  return selected;
}

std::vector<double> widen_host(const mx::array& tensor) { return support::widen_to_double(support::to_host_floats(tensor)); }

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(SpectreLayerParity);

TEST_P(SpectreLayerParity, should_match_the_python_forward_for_every_fixture) {
  for (const FixtureCase& fixture_case : all_fixture_cases()) {
    const mixbench::NamedParameters fixture = load_fixture(fixture_case);
    const mixbench::spectre::SpectreLayerConfig config = config_for(fixture_case);
    const mixbench::spectre::SpectreLayerParameters parameters =
        mixbench::spectre::spectre_layer_parameters_from_named(parameters_on_device(fixture, "params.", GetParam()), "", config);
    for (const std::string sequence : {"n64", "n48"}) {
      SCOPED_TRACE(fixture_case.layout + "/" + fixture_case.gate + "/" + sequence);
      const mx::array output = mixbench::spectre::spectre_layer_forward(
          config, parameters, on_device(fixture.at(sequence + ".input"), GetParam()), GetParam());
      EXPECT_TRUE(support::is_close(support::to_host_floats(output), widen_host(fixture.at(sequence + ".output")),
                                    kForwardAtol, kForwardRtol));
    }
  }
}

TEST_P(SpectreLayerParity, should_match_the_python_gradients_for_every_fixture) {
  const std::vector<std::string> names = parameter_names();
  for (const FixtureCase& fixture_case : all_fixture_cases()) {
    const mixbench::NamedParameters fixture = load_fixture(fixture_case);
    const mixbench::spectre::SpectreLayerConfig config = config_for(fixture_case);
    for (const std::string sequence : {"n64", "n48"}) {
      SCOPED_TRACE(fixture_case.layout + "/" + fixture_case.gate + "/" + sequence);
      const mx::array cotangent = on_device(fixture.at(sequence + ".cotangent"), GetParam());

      // Inputs of the differentiated function: every parameter in sorted-name order, then the layer input.
      std::vector<mx::array> inputs;
      for (const std::string& name : names) inputs.push_back(on_device(fixture.at("params." + name), GetParam()));
      inputs.push_back(on_device(fixture.at(sequence + ".input"), GetParam()));
      std::vector<int> argument_numbers(inputs.size());
      for (std::size_t index = 0; index < argument_numbers.size(); ++index) argument_numbers[index] = static_cast<int>(index);

      const auto scalar_loss = [&](const std::vector<mx::array>& arguments) -> std::vector<mx::array> {
        mixbench::NamedParameters named;
        for (std::size_t index = 0; index < names.size(); ++index) named.emplace(names[index], arguments[index]);
        const mixbench::spectre::SpectreLayerParameters parameters = mixbench::spectre::spectre_layer_parameters_from_named(named, "", config);
        const mx::array output = mixbench::spectre::spectre_layer_forward(config, parameters, arguments.back());
        return {mx::sum(mx::multiply(output, cotangent))};
      };
      const std::vector<mx::array> gradients = mx::value_and_grad(scalar_loss, argument_numbers)(inputs).second;

      for (std::size_t index = 0; index < names.size(); ++index) {
        EXPECT_TRUE(support::is_close(support::to_host_floats(gradients[index]), widen_host(fixture.at(sequence + ".grad." + names[index])),
                                      kGradientAtol, kGradientRtol))
            << "gradient of " << names[index];
      }
      EXPECT_TRUE(support::is_close(support::to_host_floats(gradients.back()), widen_host(fixture.at(sequence + ".grad.input")),
                                    kGradientAtol, kGradientRtol))
          << "gradient of the layer input";
    }
  }
}

TEST_P(SpectreLayerParity, should_reproduce_the_python_r11_initialization_from_the_random_gate) {
  const FixtureCase fixture_case{"r11", "random"};
  const mixbench::NamedParameters fixture = load_fixture(fixture_case);
  const mixbench::spectre::SpectreLayerConfig config = config_for(fixture_case);
  mixbench::NamedParameters before_init = parameters_on_device(fixture, "params.", GetParam());
  before_init.at("gate.output_weight") = on_device(fixture.at("params_before_r11_init.gate.output_weight"), GetParam());
  before_init.at("gate.output_bias") = on_device(fixture.at("params_before_r11_init.gate.output_bias"), GetParam());

  const mixbench::spectre::SpectreLayerParameters initialized = [&] {
    mixbench::spectre::SpectreLayerParameters parameters = mixbench::spectre::spectre_layer_parameters_from_named(before_init, "", config);
    parameters.gate = mixbench::spectre::initialize_gate_from_empty_prefix(parameters.gate, config.causal_chunk_count, GetParam());
    return parameters;
  }();

  for (const float weight : support::to_host_floats(initialized.gate.output_weight)) EXPECT_EQ(weight, 0.0f);
  EXPECT_TRUE(support::is_close(support::to_host_floats(initialized.gate.output_bias),
                                widen_host(fixture.at("params.gate.output_bias")), kForwardAtol, kForwardRtol));
}

TEST_P(SpectreLayerParity, should_give_every_chunk_the_same_gate_after_r11_in_the_python_reference) {
  // Sanity on the fixture itself: after chunk-0 init the Python output weight is exactly zero.
  const mixbench::NamedParameters fixture = load_fixture({"r11", "random"});
  for (const float weight : support::to_host_floats(fixture.at("params.gate.output_weight"))) EXPECT_EQ(weight, 0.0f);
}

TEST_P(SpectreLayerParity, should_carry_a_non_constant_gate_in_the_random_fixtures) {
  // The all-pass gate is constant, so only the random fixtures can catch a gate reading the wrong tokens.
  for (const std::string layout : {"legacy", "r10"}) {
    const mixbench::NamedParameters fixture = load_fixture({layout, "random"});
    const std::vector<float> output_weight = support::to_host_floats(fixture.at("params.gate.output_weight"));
    const float largest = *std::max_element(output_weight.begin(), output_weight.end());
    EXPECT_GT(largest, 0.1f) << layout;
  }
}
