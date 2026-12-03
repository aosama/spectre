#include "mixbench/softmax_attention/softmax_settings.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string_view>

#include <yaml-cpp/yaml.h>

namespace mx = mlx::core;

namespace mixbench::softmax_attention {

namespace {

constexpr std::array<std::string_view, 2> kSoftmaxKeys = {"attention_initialization", "seed"};

YAML::Node parse_mapping(const std::string& section_yaml) {
  YAML::Node section;
  try {
    section = YAML::Load(section_yaml);
  } catch (const YAML::Exception& parse_error) {
    throw std::invalid_argument(std::string("methods.softmax is not valid YAML: ") + parse_error.what());
  }
  if (!section.IsMap()) {
    throw std::invalid_argument("methods.softmax must be a mapping with attention_initialization");
  }
  return section;
}

// A typo such as `atention_initialization` must fail loudly: silently keeping the pretrained
// attention would make a re-learned control quietly measure the wrong thing.
void reject_unknown_keys(const YAML::Node& section) {
  for (const auto& key_and_node : section) {
    const std::string key_name = key_and_node.first.IsScalar() ? key_and_node.first.Scalar() : "";
    bool is_known = false;
    for (const std::string_view known_key : kSoftmaxKeys) {
      is_known = is_known || key_name == known_key;
    }
    if (!is_known) {
      throw std::invalid_argument("unknown key '" + key_name + "' in methods.softmax");
    }
  }
}

AttentionInitialization read_initialization(const YAML::Node& section) {
  const YAML::Node initialization_node = section["attention_initialization"];
  if (!initialization_node || !initialization_node.IsScalar()) {
    throw std::invalid_argument(
        "methods.softmax needs attention_initialization: pretrained or random_normal");
  }
  const std::string& initialization_name = initialization_node.Scalar();
  if (initialization_name == "pretrained") {
    return AttentionInitialization::Pretrained;
  }
  if (initialization_name == "random_normal") {
    return AttentionInitialization::RandomNormal;
  }
  throw std::invalid_argument("methods.softmax attention_initialization must be pretrained or random_normal, got '" +
                              initialization_name + "'");
}

unsigned read_seed(const YAML::Node& section) {
  const YAML::Node seed_node = section["seed"];
  if (!seed_node) {
    return 0;
  }
  try {
    const int seed = seed_node.as<int>();
    if (seed < 0) {
      throw std::invalid_argument("methods.softmax seed must be >= 0");
    }
    return static_cast<unsigned>(seed);
  } catch (const YAML::Exception&) {
    throw std::invalid_argument("methods.softmax seed must be an integer");
  }
}

// One distinct 64-bit key per (seed, layer, tensor): seed in the high half so changing the
// seed never collides with a neighbouring layer's tensor.
mx::array tensor_key(unsigned seed, int layer_index, int tensor_slot) {
  const std::uint64_t layer_and_tensor = static_cast<std::uint64_t>(layer_index) * 4U + static_cast<unsigned>(tensor_slot);
  return mx::random::key((static_cast<std::uint64_t>(seed) << 32U) | layer_and_tensor);
}

mx::array random_projection(const mx::Shape& shape, unsigned seed, int layer_index, int tensor_slot,
                            mx::StreamOrDevice stream) {
  return mx::random::normal(shape, mx::float32, 0.0f, kReinitializedProjectionStandardDeviation,
                            tensor_key(seed, layer_index, tensor_slot), stream);
}

// insert_or_assign: array has no default constructor and std::map::operator[] would need one.
void replace_block_tensor(NamedParameters& parameters, int layer_index, const char* leaf_name,
                          const mx::array& replacement) {
  parameters.insert_or_assign(block_parameter_name(layer_index, leaf_name), replacement);
}

}  // namespace

SoftmaxMethodSettings parse_softmax_method_section(const std::string& section_yaml) {
  const YAML::Node section = parse_mapping(section_yaml);
  reject_unknown_keys(section);
  SoftmaxMethodSettings settings;
  settings.initialization = read_initialization(section);
  settings.seed = read_seed(section);
  return settings;
}

void reinitialize_attention_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                                  unsigned seed, mx::StreamOrDevice stream) {
  const int d_model = architecture.d_model;
  replace_block_tensor(parameters, layer_index, "mixer.qkv_weight",
                       random_projection({d_model, 3 * d_model}, seed, layer_index, 0, stream));
  replace_block_tensor(parameters, layer_index, "mixer.qkv_bias", mx::zeros({3 * d_model}, mx::float32, stream));
  replace_block_tensor(parameters, layer_index, "mixer.output_weight",
                       random_projection({d_model, d_model}, seed, layer_index, 1, stream));
  replace_block_tensor(parameters, layer_index, "mixer.output_bias", mx::zeros({d_model}, mx::float32, stream));
}

}  // namespace mixbench::softmax_attention
