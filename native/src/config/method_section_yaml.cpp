#include "mixbench/method_section_yaml.hpp"

#include <algorithm>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace mixbench {

YAML::Node parse_method_section_mapping(const std::string& method_name, const std::string& section_yaml) {
  YAML::Node section;
  try {
    section = YAML::Load(section_yaml);
  } catch (const YAML::Exception& parse_error) {
    throw std::invalid_argument("invalid YAML in methods." + method_name + ": " + parse_error.what());
  }
  if (!section.IsMap()) {
    throw std::invalid_argument("methods." + method_name + " must be a mapping of settings");
  }
  return section;
}

// A misspelled key that silently kept its default would train or measure the wrong model for
// hours, so every method refuses unknown keys rather than ignoring them.
void reject_unknown_method_keys(const YAML::Node& section, const std::string& method_name,
                                std::span<const std::string_view> known_keys) {
  for (const auto& key_and_node : section) {
    const std::string key_name = key_and_node.first.IsScalar() ? key_and_node.first.Scalar() : "(not a name)";
    if (std::find(known_keys.begin(), known_keys.end(), key_name) == known_keys.end()) {
      throw std::invalid_argument("unknown key '" + key_name + "' in methods." + method_name);
    }
  }
}

}  // namespace mixbench
