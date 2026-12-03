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
constexpr std::array<std::string_view, 1> kKnownKeys = {kWindowSizeKey};

int read_window_size(const YAML::Node& section) {
  const YAML::Node window_size_node = section[kWindowSizeKey];
  if (!window_size_node) {
    throw std::invalid_argument("methods.sliding_window needs window_size");
  }
  int window_size = 0;
  try {
    window_size = window_size_node.as<int>();
  } catch (const YAML::Exception&) {
    const std::string offending_text = window_size_node.IsScalar() ? window_size_node.Scalar() : "a list or map";
    throw std::invalid_argument("methods.sliding_window window_size must be an integer, got '" + offending_text + "'");
  }
  if (window_size < 1) {
    throw std::invalid_argument("methods.sliding_window window_size must be positive, got " +
                                std::to_string(window_size));
  }
  return window_size;
}

}  // namespace

SlidingWindowSettings parse_sliding_window_section(const std::string& section_yaml) {
  const YAML::Node section = parse_method_section_mapping(kSectionName, section_yaml);
  reject_unknown_method_keys(section, kSectionName, kKnownKeys);
  SlidingWindowSettings settings;
  settings.window_size = read_window_size(section);
  return settings;
}

}  // namespace mixbench::sliding_window_attention
