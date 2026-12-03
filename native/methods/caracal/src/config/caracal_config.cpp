#include "mixbench/caracal/caracal_config.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

#include <yaml-cpp/yaml.h>

namespace mixbench::caracal {

namespace {

constexpr std::array<std::string_view, 5> kKnownKeys = {"d_model", "head_count", "gate_init_stddev", "convolution",
                                                       "output_calibration"};

YAML::Node parse_section_mapping(const std::string& section_yaml) {
  YAML::Node section;
  try {
    section = YAML::Load(section_yaml);
  } catch (const YAML::Exception& parse_error) {
    throw std::invalid_argument(std::string("invalid YAML in methods.caracal: ") + parse_error.what());
  }
  // Every key is optional, so a bare `caracal:` (null) is the same as `caracal: {}`.
  if (section.IsNull()) {
    return YAML::Node(YAML::NodeType::Map);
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

// An absent size reads as 0 ("take it from the weights"); a written one must be positive,
// so an explicit 0 cannot be mistaken for that request.
int read_optional_size(const YAML::Node& section, const char* key_name) {
  const YAML::Node key_node = section[key_name];
  if (!key_node) {
    return 0;
  }
  int size = 0;
  try {
    size = key_node.as<int>();
  } catch (const YAML::Exception&) {
    throw std::invalid_argument(std::string("key '") + key_name + "' must be an integer");
  }
  if (size < 1) {
    throw std::invalid_argument(std::string("key '") + key_name + "' in methods.caracal must be positive");
  }
  return size;
}

int resolved_size(int section_size, int model_size, const char* key_name) {
  if (section_size != 0 && section_size != model_size) {
    throw std::invalid_argument(std::string("methods.caracal ") + key_name + " " + std::to_string(section_size) +
                                " does not match the GPT-2 weights (" + std::to_string(model_size) + ")");
  }
  return model_size;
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

CaracalConvolution read_convolution(const YAML::Node& section, CaracalConvolution default_convolution) {
  const YAML::Node key_node = section["convolution"];
  if (!key_node) {
    return default_convolution;
  }
  const std::string algorithm_name = key_node.IsScalar() ? key_node.Scalar() : "";
  if (algorithm_name == "blocked") {
    return CaracalConvolution::blocked;
  }
  if (algorithm_name == "fft") {
    return CaracalConvolution::fft;
  }
  if (algorithm_name == "direct") {
    return CaracalConvolution::direct;
  }
  throw std::invalid_argument("key 'convolution' in methods.caracal must be blocked, fft or direct, got '" + algorithm_name +
                              "'");
}

CaracalOutputCalibration read_output_calibration(const YAML::Node& section,
                                                 CaracalOutputCalibration default_calibration) {
  const YAML::Node key_node = section["output_calibration"];
  if (!key_node) {
    return default_calibration;
  }
  const std::string calibration_name = key_node.IsScalar() ? key_node.Scalar() : "";
  if (calibration_name == "none") {
    return CaracalOutputCalibration::none;
  }
  if (calibration_name == "least_squares") {
    return CaracalOutputCalibration::least_squares;
  }
  throw std::invalid_argument("key 'output_calibration' in methods.caracal must be none or least_squares, got '" +
                              calibration_name + "'");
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

// Only the sizes the section gave are checked here; the rest wait for the weights.
void validate_caracal_section_settings(const CaracalLayerConfig& section_settings) {
  if (section_settings.d_model < 0 || section_settings.head_count < 0) {
    throw std::invalid_argument("caracal d_model and head_count must be positive, or 0 to take them from the weights");
  }
  if (section_settings.d_model > 0 && section_settings.head_count > 0 &&
      section_settings.d_model % section_settings.head_count != 0) {
    throw std::invalid_argument("caracal head_count " + std::to_string(section_settings.head_count) +
                                " must divide d_model " + std::to_string(section_settings.d_model));
  }
  if (!std::isfinite(section_settings.gate_init_stddev) || section_settings.gate_init_stddev <= 0.0f) {
    throw std::invalid_argument("caracal gate_init_stddev must be a positive number");
  }
}

CaracalLayerConfig parse_caracal_method_section(const std::string& section_yaml) {
  const YAML::Node section = parse_section_mapping(section_yaml);
  reject_unknown_keys(section);
  CaracalLayerConfig layer_config;
  layer_config.d_model = read_optional_size(section, "d_model");
  layer_config.head_count = read_optional_size(section, "head_count");
  layer_config.gate_init_stddev = read_optional_float(section, "gate_init_stddev", layer_config.gate_init_stddev);
  layer_config.convolution = read_convolution(section, layer_config.convolution);
  layer_config.output_calibration = read_output_calibration(section, layer_config.output_calibration);
  validate_caracal_section_settings(layer_config);
  return layer_config;
}

CaracalLayerConfig resolve_caracal_layer_config(const CaracalLayerConfig& section_settings, int model_d_model,
                                                int model_head_count) {
  CaracalLayerConfig layer_config = section_settings;
  layer_config.d_model = resolved_size(section_settings.d_model, model_d_model, "d_model");
  layer_config.head_count = resolved_size(section_settings.head_count, model_head_count, "head_count");
  validate_caracal_layer_config(layer_config);
  return layer_config;
}

}  // namespace mixbench::caracal
