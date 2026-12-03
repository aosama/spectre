#include "generation_section.hpp"

#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "yaml_fields.hpp"

namespace mixbench {

namespace {

using namespace yaml_fields;

constexpr int kDefaultMaxNewTokens = 60;
constexpr int kDefaultSamplingSeed = 1;

const std::vector<std::string_view> kGenerationKeys = {"vocabulary_path", "merges_path", "prompts",
                                                       "max_new_tokens",  "sampling",    "seed",
                                                       "output_path",     "models"};
const std::vector<std::string_view> kSamplingKeys = {"strategy", "temperature", "top_k"};
const std::vector<std::string_view> kModelKeys = {"name", "mixer", "checkpoint_path", "methods"};

std::string read_required_text(const YAML::Node& section, const std::string& section_name, const char* key_name) {
  std::string configured_text = read_text(section, section_name, key_name);
  if (configured_text.empty()) {
    throw std::invalid_argument(section_name + " key '" + key_name + "' must be non-empty");
  }
  return configured_text;
}

// Greedy has no knobs, so a temperature or k next to it would be silently ignored; it is refused instead,
// as the other loaders refuse a setting that cannot take effect.
SamplingConfig read_sampling(const YAML::Node& sampling_node) {
  const std::string section_name = "generation.sampling";
  reject_unknown_keys(sampling_node, section_name, kSamplingKeys);
  const std::string strategy_name = read_text(sampling_node, section_name, "strategy");
  SamplingConfig sampling;
  if (strategy_name == "greedy") {
    if (sampling_node["temperature"] || sampling_node["top_k"]) {
      throw std::invalid_argument(section_name + " strategy greedy takes no temperature or top_k");
    }
    return sampling;
  }
  if (strategy_name != "top_k") {
    throw std::invalid_argument(section_name + " strategy must be greedy or top_k, got '" + strategy_name + "'");
  }
  sampling.strategy = SamplingStrategy::TopK;
  sampling.temperature = read_double(sampling_node, section_name, "temperature");
  sampling.top_k = read_positive_int(sampling_node, section_name, "top_k");
  if (!(sampling.temperature > 0.0)) {
    throw std::invalid_argument(section_name + " temperature must be positive");
  }
  return sampling;
}

GenerationModelConfig read_model(const YAML::Node& model_node) {
  const std::string section_name = "generation.models entry";
  reject_unknown_keys(model_node, section_name, kModelKeys);
  GenerationModelConfig model;
  model.display_name = read_required_text(model_node, section_name, "name");
  model.mixer_name = read_required_text(model_node, section_name, "mixer");
  model.checkpoint_path = read_text(model_node, section_name, "checkpoint_path");
  if (model_node["methods"]) {
    model.method_sections = read_method_sections(model_node["methods"], "generation.models '" + model.display_name +
                                                                            "' methods");
  }
  return model;
}

// Names become the report's headings, so two models with one name could not be told apart.
std::vector<GenerationModelConfig> read_models(const YAML::Node& section) {
  const YAML::Node models_node = require_key(section, "generation", "models");
  if (!models_node.IsSequence() || models_node.size() == 0) {
    throw std::invalid_argument("generation models must be a non-empty list");
  }
  std::vector<GenerationModelConfig> models;
  std::set<std::string> display_names;
  for (const YAML::Node& model_node : models_node) {
    models.push_back(read_model(model_node));
    if (!display_names.insert(models.back().display_name).second) {
      throw std::invalid_argument("generation models repeat the name '" + models.back().display_name + "'");
    }
  }
  return models;
}

}  // namespace

GenerationConfig read_generation_section(const YAML::Node& section) {
  reject_unknown_keys(section, "generation", kGenerationKeys);
  GenerationConfig generation;
  generation.vocabulary_path = read_required_text(section, "generation", "vocabulary_path");
  generation.merges_path = read_required_text(section, "generation", "merges_path");
  generation.prompts = read_text_list(section, "generation", "prompts");
  generation.max_new_tokens = read_optional_positive_int(section, "generation", "max_new_tokens", kDefaultMaxNewTokens);
  generation.sampling = read_sampling(require_key(section, "generation", "sampling"));
  generation.seed = read_optional_int(section, "generation", "seed", kDefaultSamplingSeed);
  if (generation.seed < 0) {
    throw std::invalid_argument("generation seed must be >= 0");
  }
  generation.output_path = read_required_text(section, "generation", "output_path");
  generation.models = read_models(section);
  return generation;
}

}  // namespace mixbench
