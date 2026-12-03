#include "mixbench/layered_mixer.hpp"

#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include <yaml-cpp/yaml.h>

#include "mixbench/mixer_registry.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

constexpr const char* kMixerName = "layered";
constexpr const char* kLayerMixersKey = "layer_mixers";

void require_layer_in_range(const std::vector<std::shared_ptr<const TokenMixer>>& mixers, int layer_index,
                            const Gpt2Architecture& architecture) {
  if (architecture.layer_count != static_cast<int>(mixers.size())) {
    throw std::invalid_argument("the layered mixer lists " + std::to_string(mixers.size()) +
                                " layers but the GPT-2 model has " + std::to_string(architecture.layer_count));
  }
  if (layer_index < 0 || layer_index >= static_cast<int>(mixers.size())) {
    throw std::invalid_argument("layer_index " + std::to_string(layer_index) + " is outside the layered mixer");
  }
}

YAML::Node parse_layered_section(const std::string& section_yaml) {
  YAML::Node section;
  try {
    section = YAML::Load(section_yaml);
  } catch (const YAML::Exception& parse_error) {
    throw std::invalid_argument(std::string("invalid YAML in methods.layered: ") + parse_error.what());
  }
  if (!section.IsMap()) {
    throw std::invalid_argument("methods.layered must be a mapping with a 'layer_mixers' list");
  }
  for (const auto& key_and_node : section) {
    const std::string key_name = key_and_node.first.IsScalar() ? key_and_node.first.Scalar() : "(not a name)";
    if (key_name != kLayerMixersKey) {
      throw std::invalid_argument("unknown key '" + key_name + "' in methods.layered");
    }
  }
  return section;
}

std::vector<std::string> read_layer_mixer_names(const YAML::Node& section) {
  const YAML::Node names_node = section[kLayerMixersKey];
  if (!names_node || !names_node.IsSequence()) {
    throw std::invalid_argument("methods.layered needs 'layer_mixers', a list of mixer names, one per layer");
  }
  if (static_cast<int>(names_node.size()) != kLayeredMixerLayerCount) {
    throw std::invalid_argument("methods.layered.layer_mixers must list exactly " + std::to_string(kLayeredMixerLayerCount) +
                                " mixers (one per GPT-2 block), got " + std::to_string(names_node.size()));
  }
  std::vector<std::string> mixer_names;
  for (std::size_t layer_index = 0; layer_index < names_node.size(); ++layer_index) {
    const YAML::Node name_node = names_node[layer_index];
    if (!name_node.IsScalar()) {
      throw std::invalid_argument("methods.layered.layer_mixers entry " + std::to_string(layer_index) +
                                  " must be a mixer name");
    }
    if (name_node.Scalar() == kMixerName) {
      throw std::invalid_argument("methods.layered.layer_mixers entry " + std::to_string(layer_index) +
                                  " names 'layered' itself; list a concrete mixer");
    }
    mixer_names.push_back(name_node.Scalar());
  }
  return mixer_names;
}

}  // namespace

LayeredMixer::LayeredMixer(std::vector<std::shared_ptr<const TokenMixer>> mixer_for_each_layer)
    : mixer_for_each_layer_(std::move(mixer_for_each_layer)) {
  if (mixer_for_each_layer_.empty()) {
    throw std::invalid_argument("the layered mixer needs at least one layer");
  }
  for (const std::shared_ptr<const TokenMixer>& mixer : mixer_for_each_layer_) {
    if (!mixer) {
      throw std::invalid_argument("the layered mixer was given a null mixer");
    }
  }
}

std::string LayeredMixer::name() const { return kMixerName; }

void LayeredMixer::transplant_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                                    mx::StreamOrDevice stream) const {
  require_layer_in_range(mixer_for_each_layer_, layer_index, architecture);
  mixer_for_each_layer_[layer_index]->transplant_block(parameters, layer_index, architecture, stream);
}

mx::array LayeredMixer::mix(const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                            const mx::array& normalized_hidden, const Gpt2ForwardOptions& options,
                            mx::StreamOrDevice stream) const {
  require_layer_in_range(mixer_for_each_layer_, layer_index, architecture);
  return mixer_for_each_layer_[layer_index]->mix(parameters, layer_index, architecture, normalized_hidden, options, stream);
}

bool LayeredMixer::supports_attention_dropout() const {
  for (const std::shared_ptr<const TokenMixer>& mixer : mixer_for_each_layer_) {
    if (!mixer->supports_attention_dropout()) {
      return false;
    }
  }
  return true;
}

bool LayeredMixer::claims_causality() const {
  for (const std::shared_ptr<const TokenMixer>& mixer : mixer_for_each_layer_) {
    if (!mixer->claims_causality()) {
      return false;
    }
  }
  return true;
}

int LayeredMixer::layer_count() const { return static_cast<int>(mixer_for_each_layer_.size()); }

const TokenMixer& LayeredMixer::mixer_for_layer(int layer_index) const {
  if (layer_index < 0 || layer_index >= layer_count()) {
    throw std::invalid_argument("layer_index " + std::to_string(layer_index) + " is outside the layered mixer");
  }
  return *mixer_for_each_layer_[layer_index];
}

std::shared_ptr<const TokenMixer> make_layered_mixer(const MethodSections& method_sections) {
  const auto section = method_sections.find(kMixerName);
  if (section == method_sections.end()) {
    throw std::invalid_argument("the layered mixer requires a methods.layered section");
  }
  const std::vector<std::string> mixer_names = read_layer_mixer_names(parse_layered_section(section->second));
  // One instance per distinct name: mixers are stateless, and sharing keeps
  // eight caracal layers from parsing the same section eight times.
  std::map<std::string, std::shared_ptr<const TokenMixer>> mixer_by_name;
  std::vector<std::shared_ptr<const TokenMixer>> mixer_for_each_layer;
  for (const std::string& mixer_name : mixer_names) {
    if (mixer_by_name.find(mixer_name) == mixer_by_name.end()) {
      mixer_by_name.emplace(mixer_name, make_token_mixer(mixer_name, method_sections));
    }
    mixer_for_each_layer.push_back(mixer_by_name.at(mixer_name));
  }
  return std::make_shared<LayeredMixer>(std::move(mixer_for_each_layer));
}

}  // namespace mixbench
