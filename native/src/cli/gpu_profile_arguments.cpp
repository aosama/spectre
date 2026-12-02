#include "mixbench/gpu_profile_arguments.hpp"

#include <cerrno>
#include <climits>
#include <cstdlib>
#include <string>

namespace mixbench {

namespace {

// Print the usage banner for this tool. The tool measures one mixer layer, so
// the list never advertises an option that would change the layer count.
void print_usage(std::ostream& stream, const std::string& program) {
  stream << "Usage: " << program << " [options]\n"
         << "  --output-dir DIR        where the report is written (default runs/gpu_profile)\n"
         << "  --variant-name NAME      label in the report (default spectre)\n"
         << "  --sequence-length N      tokens in the block (default 2048)\n"
         << "  --n-fft F                spectral window, a power of two (default 1024)\n"
         << "  --head-count H           attention heads (default 12)\n"
         << "  --d-model D              hidden width (default 768)\n";
}

// Parse one integer flag, leaving an error message on `usage_error` and
// returning false on a value that is not a number. The whole-string parse
// rejects trailing text like "abc" and "2048x", which a bare std::stoi would
// otherwise accept silently.
bool parse_int(const std::string& flag, const std::string& text, int& out, std::ostream& usage_error) {
  errno = 0;
  char* end = nullptr;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != '\0' || errno != 0 || value < INT_MIN || value > INT_MAX) {
    usage_error << "expected a number for " << flag << ", got \"" << text << "\"\n";
    return false;
  }
  out = static_cast<int>(value);
  return true;
}

}  // namespace

std::optional<GpuProfileArguments> parse_gpu_profile_arguments(int argument_count, char** arguments,
                                                               std::ostream& usage_error, bool* requested_help) {
  const std::string program_name = argument_count > 0 && arguments[0] != nullptr ? arguments[0] : "spectre";
  GpuProfileArguments args;
  for (int index = 1; index < argument_count; ++index) {
    const std::string flag = arguments[index];
    const bool has_value = index + 1 < argument_count;
    const std::string value = has_value ? arguments[index + 1] : "";
    if (flag == "--output-dir") {
      if (!has_value) {
        usage_error << "missing value for " << flag << '\n';
        return std::nullopt;
      }
      args.output_directory = value;
      ++index;  // value consumed
    } else if (flag == "--variant-name") {
      if (!has_value) {
        usage_error << "missing value for " << flag << '\n';
        return std::nullopt;
      }
      args.variant_name = value;
      ++index;  // value consumed
    } else if (flag == "--sequence-length") {
      if (!has_value) {
        usage_error << "missing value for " << flag << '\n';
        return std::nullopt;
      }
      if (!parse_int(flag, value, args.sequence_length, usage_error)) {
        return std::nullopt;
      }
      ++index;  // value consumed
    } else if (flag == "--n-fft") {
      if (!has_value) {
        usage_error << "missing value for " << flag << '\n';
        return std::nullopt;
      }
      if (!parse_int(flag, value, args.n_fft, usage_error)) {
        return std::nullopt;
      }
      ++index;  // value consumed
    } else if (flag == "--head-count") {
      if (!has_value) {
        usage_error << "missing value for " << flag << '\n';
        return std::nullopt;
      }
      if (!parse_int(flag, value, args.head_count, usage_error)) {
        return std::nullopt;
      }
      ++index;  // value consumed
    } else if (flag == "--d-model") {
      if (!has_value) {
        usage_error << "missing value for " << flag << '\n';
        return std::nullopt;
      }
      if (!parse_int(flag, value, args.d_model, usage_error)) {
        return std::nullopt;
      }
      ++index;  // value consumed
    } else if (flag == "--help" || flag == "-h") {
      if (requested_help != nullptr) {
        *requested_help = true;
      }
      print_usage(usage_error, program_name);
      return std::nullopt;
    } else {
      usage_error << "unknown option " << flag << '\n';
      return std::nullopt;
    }
  }
  return args;
}

}  // namespace mixbench
