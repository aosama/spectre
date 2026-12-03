#include "mixbench/softmax_attention/softmax_settings.hpp"

#include <array>
#include <stdexcept>
#include <string_view>

#include <yaml-cpp/yaml.h>

#include "mixbench/method_section_yaml.hpp"

namespace mixbench::softmax_attention {

namespace {

constexpr const char* kSectionName = "softmax";
constexpr std::array<std::string_view, 2> kSoftmaxKeys = {"attention_initialization", "seed"};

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

}  // namespace

SoftmaxMethodSettings parse_softmax_method_section(const std::string& section_yaml) {
  const YAML::Node section = parse_method_section_mapping(kSectionName, section_yaml);
  reject_unknown_method_keys(section, kSectionName, kSoftmaxKeys);
  SoftmaxMethodSettings settings;
  settings.initialization = read_initialization(section);
  settings.seed = read_seed(section);
  return settings;
}

}  // namespace mixbench::softmax_attention
