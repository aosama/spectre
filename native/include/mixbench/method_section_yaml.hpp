#pragma once

#include <span>
#include <string>
#include <string_view>

// The yaml-cpp node type is only forward declared: yaml-cpp is a private dependency of mixbench_core
// (see src/config/yaml_fields.hpp), so a caller must include <yaml-cpp/yaml.h> itself to use a node.
// Every method that parses its own `methods.<name>` text lives inside mixbench_core and does.
namespace YAML {
class Node;
}

namespace mixbench {

// The two steps every method's section parser starts with, kept in one place so a fix to either
// (an error wording, a rule for unusual key types) reaches hedgehog, sliding_window, softmax and
// layered alike.

// Parses the text of `methods.<method_name>` and requires a mapping. Throws std::invalid_argument
// naming the section for malformed YAML or for text that is a scalar or a list.
YAML::Node parse_method_section_mapping(const std::string& method_name, const std::string& section_yaml);

// Throws std::invalid_argument naming the key and the section for any key outside known_keys,
// including a key that is not a plain name (a list or a map used as a key).
void reject_unknown_method_keys(const YAML::Node& section, const std::string& method_name,
                                std::span<const std::string_view> known_keys);

}  // namespace mixbench
