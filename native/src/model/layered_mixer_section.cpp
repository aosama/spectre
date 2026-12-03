#include "mixbench/layered_mixer_section.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "mixbench/layered_mixer.hpp"
#include "mixbench/method_section_yaml.hpp"

namespace mixbench {

namespace {

constexpr const char* kLayerMixersKey = "layer_mixers";
constexpr std::array<std::string_view, 1> kKnownKeys = {kLayerMixersKey};

std::string layer_mixer_entry_label(std::size_t layer_index) {
  return "methods.layered.layer_mixers entry " + std::to_string(layer_index);
}

std::string read_layer_mixer_name(const YAML::Node& names_node, std::size_t layer_index) {
  const YAML::Node name_node = names_node[layer_index];
  if (!name_node.IsScalar()) {
    throw std::invalid_argument(layer_mixer_entry_label(layer_index) + " must be a mixer name");
  }
  if (name_node.Scalar() == kLayeredMixerName) {
    throw std::invalid_argument(layer_mixer_entry_label(layer_index) +
                                " names 'layered' itself; list a concrete mixer");
  }
  return name_node.Scalar();
}

}  // namespace

std::vector<std::string> parse_layered_mixer_section(const std::string& section_yaml) {
  const YAML::Node section = parse_method_section_mapping(kLayeredMixerName, section_yaml);
  reject_unknown_method_keys(section, kLayeredMixerName, kKnownKeys);
  const YAML::Node names_node = section[kLayerMixersKey];
  if (!names_node || !names_node.IsSequence()) {
    throw std::invalid_argument("methods.layered needs 'layer_mixers', a list of mixer names, one per layer");
  }
  if (names_node.size() == 0) {
    throw std::invalid_argument("methods.layered.layer_mixers must list at least one mixer, got 0");
  }
  std::vector<std::string> mixer_names;
  for (std::size_t layer_index = 0; layer_index < names_node.size(); ++layer_index) {
    mixer_names.push_back(read_layer_mixer_name(names_node, layer_index));
  }
  return mixer_names;
}

}  // namespace mixbench
