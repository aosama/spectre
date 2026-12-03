#include "mixbench/caracal/caracal_config.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

namespace caracal = mixbench::caracal;

namespace {

std::string error_text_of(const std::string& section_yaml) {
  try {
    caracal::parse_caracal_method_section(section_yaml);
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  return "";
}

}  // namespace

TEST(CaracalConfig, should_parse_the_required_keys_and_default_the_gate_init_stddev) {
  const caracal::CaracalLayerConfig layer_config = caracal::parse_caracal_method_section("d_model: 768\nhead_count: 12\n");
  EXPECT_EQ(layer_config.d_model, 768);
  EXPECT_EQ(layer_config.head_count, 12);
  EXPECT_EQ(layer_config.head_width(), 64);
  EXPECT_FLOAT_EQ(layer_config.gate_init_stddev, 0.02f);
}

TEST(CaracalConfig, should_read_an_explicit_gate_init_stddev) {
  const caracal::CaracalLayerConfig layer_config =
      caracal::parse_caracal_method_section("d_model: 8\nhead_count: 2\ngate_init_stddev: 0.1\n");
  EXPECT_FLOAT_EQ(layer_config.gate_init_stddev, 0.1f);
}

TEST(CaracalConfig, should_default_to_the_blocked_convolution_and_read_each_named_algorithm) {
  EXPECT_EQ(caracal::parse_caracal_method_section("d_model: 8\nhead_count: 2\n").convolution,
            caracal::CaracalConvolution::blocked);
  EXPECT_EQ(caracal::parse_caracal_method_section("d_model: 8\nhead_count: 2\nconvolution: blocked\n").convolution,
            caracal::CaracalConvolution::blocked);
  EXPECT_EQ(caracal::parse_caracal_method_section("d_model: 8\nhead_count: 2\nconvolution: fft\n").convolution,
            caracal::CaracalConvolution::fft);
  EXPECT_EQ(caracal::parse_caracal_method_section("d_model: 8\nhead_count: 2\nconvolution: direct\n").convolution,
            caracal::CaracalConvolution::direct);
}

TEST(CaracalConfig, should_default_to_no_output_calibration_and_read_each_named_one) {
  EXPECT_EQ(caracal::parse_caracal_method_section("{}").output_calibration, caracal::CaracalOutputCalibration::none);
  EXPECT_EQ(caracal::parse_caracal_method_section("output_calibration: none\n").output_calibration,
            caracal::CaracalOutputCalibration::none);
  EXPECT_EQ(caracal::parse_caracal_method_section("output_calibration: least_squares\n").output_calibration,
            caracal::CaracalOutputCalibration::least_squares);
}

TEST(CaracalConfig, should_reject_an_unknown_or_non_scalar_output_calibration_by_name) {
  EXPECT_NE(error_text_of("output_calibration: rms\n").find("output_calibration"), std::string::npos);
  EXPECT_NE(error_text_of("output_calibration: [least_squares]\n").find("output_calibration"), std::string::npos);
  EXPECT_NE(error_text_of("output_calibration: \"\"\n").find("output_calibration"), std::string::npos);
}

TEST(CaracalConfig, should_reject_an_unknown_or_non_scalar_convolution_by_name) {
  EXPECT_NE(error_text_of("d_model: 8\nhead_count: 2\nconvolution: FFT\n").find("convolution"), std::string::npos);
  EXPECT_NE(error_text_of("d_model: 8\nhead_count: 2\nconvolution: [fft]\n").find("convolution"), std::string::npos);
  EXPECT_NE(error_text_of("d_model: 8\nhead_count: 2\nconvolution: \"\"\n").find("convolution"), std::string::npos);
}

TEST(CaracalConfig, should_accept_a_single_head_as_the_boundary_case) {
  EXPECT_EQ(caracal::parse_caracal_method_section("d_model: 4\nhead_count: 1\n").head_width(), 4);
}

TEST(CaracalConfig, should_leave_absent_sizes_at_zero_for_the_weights_to_fill) {
  const caracal::CaracalLayerConfig empty_section = caracal::parse_caracal_method_section("{}");
  EXPECT_EQ(empty_section.d_model, 0);
  EXPECT_EQ(empty_section.head_count, 0);
  EXPECT_EQ(caracal::parse_caracal_method_section("").d_model, 0);  // a bare `caracal:` key
  EXPECT_EQ(caracal::parse_caracal_method_section("head_count: 2\n").head_count, 2);
}

TEST(CaracalConfig, should_resolve_absent_sizes_from_the_model_and_refuse_a_stated_mismatch) {
  const caracal::CaracalLayerConfig derived =
      caracal::resolve_caracal_layer_config(caracal::parse_caracal_method_section("{}"), 768, 12);
  EXPECT_EQ(derived.d_model, 768);
  EXPECT_EQ(derived.head_count, 12);
  const caracal::CaracalLayerConfig stated = caracal::parse_caracal_method_section("d_model: 768\nhead_count: 12\n");
  EXPECT_EQ(caracal::resolve_caracal_layer_config(stated, 768, 12).head_width(), 64);
  EXPECT_THROW(caracal::resolve_caracal_layer_config(stated, 768, 6), std::invalid_argument);
  EXPECT_THROW(caracal::resolve_caracal_layer_config(stated, 512, 12), std::invalid_argument);
  EXPECT_THROW(caracal::resolve_caracal_layer_config(caracal::parse_caracal_method_section("{}"), 10, 4),
               std::invalid_argument);
}

TEST(CaracalConfig, should_name_the_key_when_one_is_unknown_or_mistyped) {
  EXPECT_NE(error_text_of("d_model: 8\nhead_count: 2\nn_fft: 16\n").find("n_fft"), std::string::npos);
  EXPECT_NE(error_text_of("d_model: eight\nhead_count: 2\n").find("d_model"), std::string::npos);
  EXPECT_NE(error_text_of("d_model: 8\nhead_count: 2\ngate_init_stddev: small\n").find("gate_init_stddev"),
            std::string::npos);
}

TEST(CaracalConfig, should_reject_a_head_count_that_does_not_divide_d_model) {
  EXPECT_NE(error_text_of("d_model: 10\nhead_count: 4\n").find("divide"), std::string::npos);
}

TEST(CaracalConfig, should_reject_non_positive_sizes_and_stddev) {
  EXPECT_THROW(caracal::parse_caracal_method_section("d_model: 0\nhead_count: 1\n"), std::invalid_argument);
  EXPECT_THROW(caracal::parse_caracal_method_section("d_model: 8\nhead_count: -2\n"), std::invalid_argument);
  EXPECT_THROW(caracal::parse_caracal_method_section("d_model: 8\nhead_count: 2\ngate_init_stddev: 0\n"),
               std::invalid_argument);
  EXPECT_THROW(caracal::parse_caracal_method_section("d_model: 8\nhead_count: 2\ngate_init_stddev: -0.1\n"),
               std::invalid_argument);
}

TEST(CaracalConfig, should_reject_a_section_that_is_not_a_mapping_or_not_yaml) {
  EXPECT_THROW(caracal::parse_caracal_method_section("[1, 2]"), std::invalid_argument);
  EXPECT_THROW(caracal::parse_caracal_method_section("just text"), std::invalid_argument);
  EXPECT_THROW(caracal::parse_caracal_method_section("d_model: [8\n"), std::invalid_argument);
}
