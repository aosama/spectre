#include "mixbench/caracal/caracal_config.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

#include <yaml-cpp/yaml.h>

namespace mixbench::caracal {

namespace {

constexpr std::array<std::string_view, 3> kKnownKeys = {"d_model", "head_count", "gate_init_stddev"};

YAML::Node parse_section_mapping(const std::string& section_yaml) {
  YAML::Node section;
  try {
    section = YAML::Load(section_yaml);
  } catch (const YAML::Exception& parse_error) {
    throw std::invalid_argument(std::string("invalid YAML in methods.caracal: ") + parse_error.what());
  }
  if (!section.IsMap()) {
    throw std::invalid_argument("methods.caracal must be a mapping of layer settings");
  }
  return section;
}

// A typo silently falling back to a default would be a worse failure than a refused run.
void reject_unknown_keys(const YAML::Node& section) {
  for (const auto& key_and_node : section) {
    const std::string key_name = key_and_node.first.IsScalar() ? key_and_node.first.Scalar() : "(not a name)";
    bool is_known = false;
    for (const std::string_view known_key : kKnownKeys) {
      is_known = is_known || key_name == known_key;
    }
    if (!is_known) {
      throw std::invalid_argument("unknown key '" + key_name + "' in methods.caracal");
    }
  }
}

int read_required_integer(const YAML::Node& section, const char* key_name) {
  const YAML::Node key_node = section[key_name];
  if (!key_node) {
    throw std::invalid_argument(std::string("missing required key '") + key_name + "' in methods.caracal");
  }
  try {
    return key_node.as<int>();
  } catch (const YAML::Exception&) {
    throw std::invalid_argument(std::string("key '") + key_name + "' must be an integer");
  }
}

float read_optional_float(const YAML::Node& section, const char* key_name, float default_value) {
  const YAML::Node key_node = section[key_name];
  if (!key_node) {
    return default_value;
  }
  try {
    return key_node.as<float>();
  } catch (const YAML::Exception&) {
    throw std::invalid_argument(std::string("key '") + key_name + "' must be a number");
  }
}

}  // namespace

void validate_caracal_layer_config(const CaracalLayerConfig& layer_config) {
  if (layer_config.d_model < 1 || layer_config.head_count < 1) {
    throw std::invalid_argument("caracal d_model and head_count must be positive");
  }
  if (layer_config.d_model % layer_config.head_count != 0) {
    throw std::invalid_argument("caracal head_count " + std::to_string(layer_config.head_count) +
                                " must divide d_model " + std::to_string(layer_config.d_model));
  }
  if (!std::isfinite(layer_config.gate_init_stddev) || layer_config.gate_init_stddev <= 0.0f) {
    throw std::invalid_argument("caracal gate_init_stddev must be a positive number");
  }
}

CaracalLayerConfig parse_caracal_method_section(const std::string& section_yaml) {
  const YAML::Node section = parse_section_mapping(section_yaml);
  reject_unknown_keys(section);
  CaracalLayerConfig layer_config;
  layer_config.d_model = read_required_integer(section, "d_model");
  layer_config.head_count = read_required_integer(section, "head_count");
  layer_config.gate_init_stddev = read_optional_float(section, "gate_init_stddev", layer_config.gate_init_stddev);
  validate_caracal_layer_config(layer_config);
  return layer_config;
}

}  // namespace mixbench::caracal
