#include "mixbench/hedgehog_linear_attention/hedgehog_settings.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

#include <yaml-cpp/yaml.h>

namespace mixbench::hedgehog_linear_attention {

namespace {

constexpr std::array<std::string_view, 3> kKnownKeys = {"window_size", "feature_map_init",
                                                        "window_gate_initial_value"};

YAML::Node parse_section(const std::string& section_yaml) {
  YAML::Node section;
  try {
    section = YAML::Load(section_yaml);
  } catch (const YAML::Exception& parse_error) {
    throw std::invalid_argument(std::string("invalid YAML in methods.hedgehog: ") + parse_error.what());
  }
  if (!section.IsMap()) {
    throw std::invalid_argument("methods.hedgehog must be a mapping of settings");
  }
  return section;
}

// A misspelled key that silently kept its default would train the wrong model
// for hours, so unknown keys are refused.
void reject_unknown_keys(const YAML::Node& section) {
  for (const auto& key_and_node : section) {
    const std::string key_name = key_and_node.first.IsScalar() ? key_and_node.first.Scalar() : "";
    bool is_known = false;
    for (const std::string_view known_key : kKnownKeys) {
      is_known = is_known || key_name == known_key;
    }
    if (!is_known) {
      throw std::invalid_argument("unknown key '" + key_name + "' in methods.hedgehog");
    }
  }
}

template <typename ValueType>
ValueType read_typed_key(const YAML::Node& section, const char* key_name, const char* type_description) {
  try {
    return section[key_name].as<ValueType>();
  } catch (const YAML::Exception&) {
    throw std::invalid_argument(std::string("methods.hedgehog key '") + key_name + "' must be " + type_description);
  }
}

}  // namespace

void validate_hedgehog_settings(const HedgehogSettings& settings) {
  if (settings.window_size < 1) {
    throw std::invalid_argument("hedgehog window_size must be >= 1, got " + std::to_string(settings.window_size));
  }
  if (!(settings.window_gate_initial_value > 0.0 && settings.window_gate_initial_value < 1.0)) {
    throw std::invalid_argument("hedgehog window_gate_initial_value must lie strictly between 0 and 1");
  }
}

FeatureMapInitialization parse_feature_map_initialization(const std::string& initialization_name) {
  if (initialization_name == "kaiming") {
    return FeatureMapInitialization::Kaiming;
  }
  if (initialization_name == "identity") {
    return FeatureMapInitialization::Identity;
  }
  throw std::invalid_argument("unknown feature_map_init '" + initialization_name + "'; expected kaiming or identity");
}

HedgehogSettings parse_hedgehog_method_section(const std::string& section_yaml) {
  const YAML::Node section = parse_section(section_yaml);
  reject_unknown_keys(section);
  if (!section["window_size"]) {
    throw std::invalid_argument("methods.hedgehog requires window_size");
  }
  HedgehogSettings settings;
  settings.window_size = read_typed_key<int>(section, "window_size", "an integer");
  if (section["feature_map_init"]) {
    settings.feature_map_initialization =
        parse_feature_map_initialization(read_typed_key<std::string>(section, "feature_map_init", "a name"));
  }
  if (section["window_gate_initial_value"]) {
    settings.window_gate_initial_value = read_typed_key<double>(section, "window_gate_initial_value", "a number");
  }
  validate_hedgehog_settings(settings);
  return settings;
}

}  // namespace mixbench::hedgehog_linear_attention
