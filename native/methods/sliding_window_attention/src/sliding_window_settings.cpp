#include "mixbench/sliding_window_attention/sliding_window_settings.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

#include <yaml-cpp/yaml.h>

#include "mixbench/method_section_yaml.hpp"

namespace mixbench::sliding_window_attention {

namespace {

constexpr const char* kSectionName = "sliding_window";
constexpr const char* kWindowSizeKey = "window_size";
constexpr const char* kSinkTokensKey = "sink_tokens";
constexpr std::array<std::string_view, 2> kKnownKeys = {kWindowSizeKey, kSinkTokensKey};

int read_integer(const YAML::Node& section, const char* key_name) {
  const YAML::Node key_node = section[key_name];
  try {
    return key_node.as<int>();
  } catch (const YAML::Exception&) {
    const std::string offending_text = key_node.IsScalar() ? key_node.Scalar() : "a list or map";
    throw std::invalid_argument(std::string("methods.sliding_window ") + key_name + " must be an integer, got '" +
                                offending_text + "'");
  }
}

int read_window_size(const YAML::Node& section) {
  if (!section[kWindowSizeKey]) {
    throw std::invalid_argument("methods.sliding_window needs window_size");
  }
  const int window_size = read_integer(section, kWindowSizeKey);
  if (window_size < 1) {
    throw std::invalid_argument("methods.sliding_window window_size must be positive, got " +
                                std::to_string(window_size));
  }
  return window_size;
}

// Optional, unlike the window: 0 sinks is the plain window that every earlier recipe measured, so
// leaving the key out cannot make a run measure something other than what its config says.
int read_sink_token_count(const YAML::Node& section) {
  if (!section[kSinkTokensKey]) {
    return 0;
  }
  const int sink_token_count = read_integer(section, kSinkTokensKey);
  if (sink_token_count < 0) {
    throw std::invalid_argument("methods.sliding_window sink_tokens must be >= 0, got " +
                                std::to_string(sink_token_count));
  }
  return sink_token_count;
}

}  // namespace

SlidingWindowSettings parse_sliding_window_section(const std::string& section_yaml) {
  const YAML::Node section = parse_method_section_mapping(kSectionName, section_yaml);
  reject_unknown_method_keys(section, kSectionName, kKnownKeys);
  SlidingWindowSettings settings;
  settings.window_size = read_window_size(section);
  settings.sink_token_count = read_sink_token_count(section);
  return settings;
}

}  // namespace mixbench::sliding_window_attention
