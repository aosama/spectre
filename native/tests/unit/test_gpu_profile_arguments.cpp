#include "mixbench/gpu_profile_arguments.hpp"

#include <gtest/gtest.h>

#include <sstream>
#include <string>
#include <vector>

namespace {

// Build an argv vector whose [0] is a fixed program name, so the parser has a
// name to print in its error message.
std::vector<char*> make_argv(const std::vector<std::string>& tokens) {
  std::vector<char*> raw;
  raw.reserve(tokens.size());
  for (const std::string& token : tokens) raw.push_back(const_cast<char*>(token.data()));
  return raw;
}

// Parse a command line given as strings. A stream collects the usage error so
// the test can see why parsing failed when it expects failure.
std::optional<mixbench::GpuProfileArguments> parse(const std::vector<std::string>& tokens) {
  std::vector<char*> raw = make_argv(tokens);
  std::ostringstream usage_error;
  return mixbench::parse_gpu_profile_arguments(static_cast<int>(raw.size()), raw.data(), usage_error);
}

}  // namespace

TEST(GpuProfileArguments, should_default_to_one_sequence_block_and_the_runs_directory) {
  const std::optional<mixbench::GpuProfileArguments> args = parse({"spectre_gpu_profile"});
  ASSERT_TRUE(args);
  EXPECT_EQ(args->output_directory, "runs/gpu_profile");
  EXPECT_EQ(args->variant_name, "spectre");
  EXPECT_EQ(args->sequence_length, 2048);
  EXPECT_EQ(args->n_fft, 1024);
  EXPECT_EQ(args->head_count, 12);
  EXPECT_EQ(args->d_model, 768);
  // The tool measures one mixer layer, and no option changes that.
  EXPECT_EQ(args->report_title, "SPECTRE forward — GPU kernel profile");
}

TEST(GpuProfileArguments, should_accept_sequence_length_n_fft_heads_width_and_output_dir) {
  const std::optional<mixbench::GpuProfileArguments> args = parse({"spectre_gpu_profile",
                                                                   "--sequence-length", "1024",
                                                                   "--n-fft", "512",
                                                                   "--head-count", "6",
                                                                   "--d-model", "384",
                                                                   "--output-dir", "runs/profile"});
  ASSERT_TRUE(args);
  EXPECT_EQ(args->sequence_length, 1024);
  EXPECT_EQ(args->n_fft, 512);
  EXPECT_EQ(args->head_count, 6);
  EXPECT_EQ(args->d_model, 384);
  EXPECT_EQ(args->output_directory, "runs/profile");
}

TEST(GpuProfileArguments, should_reject_the_layers_flag) {
  // --layers is not a real option anymore; the tool measures one layer and must
  // not silently accept a flag that would imply more.
  const std::optional<mixbench::GpuProfileArguments> args = parse({"spectre_gpu_profile", "--layers", "2"});
  EXPECT_FALSE(args);
}

TEST(GpuProfileArguments, should_reject_a_flag_with_no_value) {
  const std::optional<mixbench::GpuProfileArguments> args = parse({"spectre_gpu_profile", "--sequence-length"});
  EXPECT_FALSE(args);
}

TEST(GpuProfileArguments, should_reject_a_non_numeric_sequence_length) {
  const std::optional<mixbench::GpuProfileArguments> args = parse({"spectre_gpu_profile", "--sequence-length", "abc"});
  EXPECT_FALSE(args);
}

TEST(GpuProfileArguments, should_reject_a_sequence_length_outside_int_range) {
  const std::optional<mixbench::GpuProfileArguments> args =
      parse({"spectre_gpu_profile", "--sequence-length", "3000000000"});
  EXPECT_FALSE(args);
}

TEST(GpuProfileArguments, should_reject_an_unknown_flag) {
  const std::optional<mixbench::GpuProfileArguments> args = parse({"spectre_gpu_profile", "--nope"});
  EXPECT_FALSE(args);
}

TEST(GpuProfileArguments, should_print_one_layer_usage_for_help) {
  const std::vector<std::string> tokens = {"spectre_gpu_profile", "--help"};
  std::vector<char*> raw;
  raw.reserve(tokens.size());
  for (const std::string& token : tokens) {
    raw.push_back(const_cast<char*>(token.data()));
  }
  std::ostringstream usage;
  bool requested_help = false;
  const std::optional<mixbench::GpuProfileArguments> args =
      mixbench::parse_gpu_profile_arguments(static_cast<int>(raw.size()), raw.data(), usage, &requested_help);
  EXPECT_FALSE(args);
  EXPECT_TRUE(requested_help);
  EXPECT_EQ(usage.str().find("--layers"), std::string::npos);
  EXPECT_NE(usage.str().find("--sequence-length"), std::string::npos);
}
