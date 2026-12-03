#include "mixbench/probe_config.hpp"

#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <string>

#include <yaml-cpp/yaml.h>

namespace mixbench {

namespace {

// The same strictness as every other section: a typo falling back to a default would be a
// worse failure than a refused run.
void reject_unknown_keys(const YAML::Node& section, const std::string& section_name,
                         std::initializer_list<const char*> known_keys) {
  for (const auto& key_and_node : section) {
    const std::string key_name = key_and_node.first.IsScalar() ? key_and_node.first.Scalar() : "";
    const bool is_known = std::any_of(known_keys.begin(), known_keys.end(),
                                      [&key_name](const char* known_key) { return key_name == known_key; });
    if (!is_known) {
      throw std::invalid_argument("unknown key '" + key_name + "' in " + section_name);
    }
  }
}

YAML::Node require_key(const YAML::Node& section, const std::string& section_name, const char* key_name) {
  const YAML::Node key_node = section[key_name];
  if (!key_node) {
    throw std::invalid_argument(std::string("missing required key '") + key_name + "' in " + section_name);
  }
  return key_node;
}

YAML::Node require_mapping_node(const YAML::Node& node, const std::string& section_name) {
  if (!node.IsMap()) {
    throw std::invalid_argument(section_name + " must be a mapping");
  }
  return node;
}

std::string offending_text(const YAML::Node& key_node) { return key_node.IsScalar() ? key_node.Scalar() : "a list or map"; }

int read_positive_int(const YAML::Node& section, const std::string& section_name, const char* key_name) {
  const YAML::Node key_node = require_key(section, section_name, key_name);
  int number = 0;
  try {
    number = key_node.as<int>();
  } catch (const YAML::Exception&) {
    throw std::invalid_argument(section_name + " key '" + key_name + "' must be an integer, got '" +
                                offending_text(key_node) + "'");
  }
  if (number < 1) {
    throw std::invalid_argument(section_name + " key '" + key_name + "' must be positive, got " + std::to_string(number));
  }
  return number;
}

int read_int_or(const YAML::Node& section, const std::string& section_name, const char* key_name, int default_number) {
  return section[key_name] ? read_positive_int(section, section_name, key_name) : default_number;
}

double read_fraction(const YAML::Node& section, const std::string& section_name, const char* key_name) {
  const YAML::Node key_node = require_key(section, section_name, key_name);
  double fraction = 0.0;
  try {
    fraction = key_node.as<double>();
  } catch (const YAML::Exception&) {
    throw std::invalid_argument(section_name + " key '" + key_name + "' must be a number, got '" +
                                offending_text(key_node) + "'");
  }
  if (!(fraction > 0.0) || fraction > 1.0) {
    throw std::invalid_argument(section_name + " key '" + key_name + "' must be in (0, 1]");
  }
  return fraction;
}

std::string read_text(const YAML::Node& section, const std::string& section_name, const char* key_name) {
  const YAML::Node key_node = require_key(section, section_name, key_name);
  if (!key_node.IsScalar()) {
    throw std::invalid_argument(section_name + " key '" + key_name + "' must be text");
  }
  return key_node.Scalar();
}

std::vector<int> read_positive_int_list(const YAML::Node& section, const std::string& section_name,
                                        const char* key_name) {
  const YAML::Node list_node = require_key(section, section_name, key_name);
  if (!list_node.IsSequence() || list_node.size() == 0) {
    throw std::invalid_argument(section_name + " key '" + key_name + "' must be a non-empty list");
  }
  std::vector<int> numbers;
  for (const YAML::Node& entry : list_node) {
    try {
      numbers.push_back(entry.as<int>());
    } catch (const YAML::Exception&) {
      throw std::invalid_argument(section_name + " key '" + key_name + "' must list integers");
    }
    if (numbers.back() < 1) {
      throw std::invalid_argument(section_name + " key '" + key_name + "' must list positive integers");
    }
  }
  return numbers;
}

bool contains_length(const std::vector<int>& lengths, int length) {
  return std::find(lengths.begin(), lengths.end(), length) != lengths.end();
}

InductionControlConfig read_induction_control(const YAML::Node& control_node, const std::vector<int>& repeat_lengths) {
  const std::string name = "probes.induction.negative_control";
  require_mapping_node(control_node, name);
  reject_unknown_keys(control_node, name, {"passing_repeat_length", "failing_repeat_length", "top1_threshold"});
  InductionControlConfig control;
  control.passing_repeat_length = read_positive_int(control_node, name, "passing_repeat_length");
  control.failing_repeat_length = read_positive_int(control_node, name, "failing_repeat_length");
  control.top1_threshold = read_fraction(control_node, name, "top1_threshold");
  if (!contains_length(repeat_lengths, control.passing_repeat_length) ||
      !contains_length(repeat_lengths, control.failing_repeat_length)) {
    throw std::invalid_argument(name + " lengths must both appear in probes.induction.repeat_lengths");
  }
  return control;
}

InductionProbeConfig read_induction(const YAML::Node& section) {
  const std::string name = "probes.induction";
  require_mapping_node(section, name);
  reject_unknown_keys(section, name,
                      {"sequence_count", "repeat_lengths", "micro_batch", "bos_token_id", "negative_control"});
  InductionProbeConfig induction;
  induction.sequence_count = read_positive_int(section, name, "sequence_count");
  induction.repeat_lengths = read_positive_int_list(section, name, "repeat_lengths");
  induction.micro_batch = read_positive_int(section, name, "micro_batch");
  induction.bos_token_id = read_int_or(section, name, "bos_token_id", 50256);
  // Two copies of a one-token string have no second-copy token left once the first is excluded.
  if (std::any_of(induction.repeat_lengths.begin(), induction.repeat_lengths.end(),
                  [](int repeat_length) { return repeat_length < 2; })) {
    throw std::invalid_argument(name + " repeat_lengths must all be at least 2");
  }
  if (section["negative_control"]) {
    induction.control = read_induction_control(section["negative_control"], induction.repeat_lengths);
  }
  return induction;
}

MqarProbeConfig read_mqar(const YAML::Node& section) {
  const std::string name = "probes.mqar";
  require_mapping_node(section, name);
  reject_unknown_keys(section, name,
                      {"pair_counts", "max_queries", "sequence_count", "micro_batch", "bos_token_id",
                       "informative_pair_count", "informative_accuracy_floor"});
  MqarProbeConfig mqar;
  mqar.pair_counts = read_positive_int_list(section, name, "pair_counts");
  mqar.max_queries = read_positive_int(section, name, "max_queries");
  mqar.sequence_count = read_positive_int(section, name, "sequence_count");
  mqar.micro_batch = read_positive_int(section, name, "micro_batch");
  mqar.bos_token_id = read_int_or(section, name, "bos_token_id", 50256);
  mqar.informative_pair_count = read_positive_int(section, name, "informative_pair_count");
  mqar.informative_accuracy_floor = read_fraction(section, name, "informative_accuracy_floor");
  if (!contains_length(mqar.pair_counts, mqar.informative_pair_count)) {
    throw std::invalid_argument(name + " informative_pair_count must appear in pair_counts");
  }
  return mqar;
}

std::vector<ReferenceModelConfig> read_references(const YAML::Node& section, const std::string& name) {
  std::vector<ReferenceModelConfig> references;
  if (!section["references"]) {
    return references;
  }
  if (!section["references"].IsSequence()) {
    throw std::invalid_argument(name + " references must be a list");
  }
  for (const YAML::Node& reference_node : section["references"]) {
    const std::string reference_name = name + ".references entry";
    require_mapping_node(reference_node, reference_name);
    reject_unknown_keys(reference_node, reference_name, {"label", "checkpoint_path"});
    ReferenceModelConfig reference;
    reference.label = read_text(reference_node, reference_name, "label");
    reference.checkpoint_path = read_text(reference_node, reference_name, "checkpoint_path");
    if (reference.label.empty()) {
      throw std::invalid_argument(reference_name + " needs a non-empty label");
    }
    references.push_back(reference);
  }
  return references;
}

PositionLossProbeConfig read_position_loss(const YAML::Node& section) {
  const std::string name = "probes.position_loss";
  require_mapping_node(section, name);
  reject_unknown_keys(section, name, {"split", "block_count", "micro_batch", "bucket_edges", "references"});
  PositionLossProbeConfig position_loss;
  position_loss.split = read_text(section, name, "split");
  if (position_loss.split != "train" && position_loss.split != "validation" && position_loss.split != "test") {
    throw std::invalid_argument(name + " split must be train, validation, or test, got '" + position_loss.split + "'");
  }
  position_loss.block_count = read_positive_int(section, name, "block_count");
  position_loss.micro_batch = read_positive_int(section, name, "micro_batch");
  position_loss.bucket_edges = read_positive_int_list(section, name, "bucket_edges");
  if (!std::is_sorted(position_loss.bucket_edges.begin(), position_loss.bucket_edges.end()) ||
      std::adjacent_find(position_loss.bucket_edges.begin(), position_loss.bucket_edges.end()) !=
          position_loss.bucket_edges.end()) {
    throw std::invalid_argument(name + " bucket_edges must be strictly increasing");
  }
  position_loss.references = read_references(section, name);
  return position_loss;
}

}  // namespace

ProbeSuiteConfig parse_probe_suite_section(const std::string& section_yaml) {
  YAML::Node section;
  try {
    section = YAML::Load(section_yaml);
  } catch (const YAML::Exception& parse_error) {
    throw std::invalid_argument(std::string("probes is not valid YAML: ") + parse_error.what());
  }
  require_mapping_node(section, "probes");
  reject_unknown_keys(section, "probes",
                      {"mixer", "checkpoint_path", "seed", "output_directory", "induction", "mqar", "position_loss"});
  ProbeSuiteConfig suite;
  suite.mixer_name = read_text(section, "probes", "mixer");
  suite.checkpoint_path = read_text(section, "probes", "checkpoint_path");
  suite.output_directory = read_text(section, "probes", "output_directory");
  suite.seed = read_int_or(section, "probes", "seed", 1);
  if (suite.mixer_name.empty() || suite.output_directory.empty()) {
    throw std::invalid_argument("probes mixer and output_directory must be non-empty");
  }
  if (section["induction"]) {
    suite.induction = read_induction(section["induction"]);
  }
  if (section["mqar"]) {
    suite.mqar = read_mqar(section["mqar"]);
  }
  if (section["position_loss"]) {
    suite.position_loss = read_position_loss(section["position_loss"]);
  }
  if (!suite.induction && !suite.mqar && !suite.position_loss) {
    throw std::invalid_argument("probes needs at least one of induction, mqar or position_loss");
  }
  return suite;
}

}  // namespace mixbench
