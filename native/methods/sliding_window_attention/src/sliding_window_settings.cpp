#include <stdexcept>
#include <string>

#include <yaml-cpp/yaml.h>

#include "mixbench/sliding_window_attention/sliding_window_attention.hpp"

namespace mixbench::sliding_window_attention {

namespace {

constexpr const char* kWindowSizeKey = "window_size";

YAML::Node parse_mapping(const std::string& section_yaml) {
  YAML::Node section;
  try {
    section = YAML::Load(section_yaml);
  } catch (const YAML::Exception& parse_error) {
    throw std::invalid_argument(std::string("methods.sliding_window is not valid YAML: ") + parse_error.what());
  }
  if (!section.IsMap()) {
    throw std::invalid_argument("methods.sliding_window must be a mapping with window_size");
  }
  return section;
}

void reject_unknown_keys(const YAML::Node& section) {
  for (const auto& key_and_node : section) {
    const std::string key_name = key_and_node.first.IsScalar() ? key_and_node.first.Scalar() : "";
    if (key_name != kWindowSizeKey) {
      throw std::invalid_argument("unknown key '" + key_name + "' in methods.sliding_window");
    }
  }
}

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
  const YAML::Node section = parse_mapping(section_yaml);
  reject_unknown_keys(section);
  SlidingWindowSettings settings;
  settings.window_size = read_window_size(section);
  return settings;
}

}  // namespace mixbench::sliding_window_attention
