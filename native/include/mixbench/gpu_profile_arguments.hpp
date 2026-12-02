#pragma once

#include <optional>
#include <ostream>
#include <string>

namespace mixbench {

// Parsed options for the standalone GPU kernel profiler. Every field has a
// sensible default, so the tool runs with no arguments against a modest SPECTRE
// block. The tool measures exactly one mixer layer, so no option changes how
// many layers the graph contains.
struct GpuProfileArguments {
  std::string output_directory = "runs/gpu_profile";
  std::string variant_name = "spectre";
  std::string report_title = "SPECTRE forward — GPU kernel profile";
  int sequence_length = 2048;
  int n_fft = 1024;
  int head_count = 12;
  int d_model = 768;
};

// Parse the command line. Returns the parsed options, or std::nullopt on an
// unknown flag, a flag with no value, a non-integer integer flag, or a help
// request. When `requested_help` is non-null, a `--help` or `-h` request sets
// it so the caller can exit 0 after the usage text; every other nullopt is a
// usage mistake.
std::optional<GpuProfileArguments> parse_gpu_profile_arguments(int argument_count, char** arguments,
                                                             std::ostream& usage_error,
                                                             bool* requested_help = nullptr);

}  // namespace mixbench
