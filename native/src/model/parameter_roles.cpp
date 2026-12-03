#include "mixbench/parameter_roles.hpp"

#include <optional>
#include <stdexcept>

namespace mixbench {

namespace {

bool ends_with(const std::string& parameter_name, const std::string& suffix) {
  return parameter_name.size() >= suffix.size() &&
         parameter_name.compare(parameter_name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// Iterative wildcard match with one backtrack point: on a mismatch, the most
// recent * absorbs one more character. Linear in practice for parameter names,
// and no recursion depth to worry about.
bool glob_matches(const std::string& parameter_name, const std::string& pattern) {
  std::size_t name_position = 0;
  std::size_t pattern_position = 0;
  std::optional<std::size_t> last_star_position;
  std::size_t name_position_at_star = 0;
  while (name_position < parameter_name.size()) {
    if (pattern_position < pattern.size() && pattern[pattern_position] == '*') {
      last_star_position = pattern_position++;
      name_position_at_star = name_position;
    } else if (pattern_position < pattern.size() && pattern[pattern_position] == parameter_name[name_position]) {
      ++pattern_position;
      ++name_position;
    } else if (last_star_position) {
      pattern_position = *last_star_position + 1;
      name_position = ++name_position_at_star;
    } else {
      return false;
    }
  }
  while (pattern_position < pattern.size() && pattern[pattern_position] == '*') {
    ++pattern_position;
  }
  return pattern_position == pattern.size();
}

bool group_selects(const ParameterGroupSelection& group, const std::string& parameter_name) {
  for (const std::string& selector : group.selectors) {
    if (parameter_matches_selector(parameter_name, selector)) {
      return true;
    }
  }
  return false;
}

void require_every_selector_matches(const NamedParameters& parameters,
                                    const std::vector<ParameterGroupSelection>& groups) {
  for (const ParameterGroupSelection& group : groups) {
    for (const std::string& selector : group.selectors) {
      bool selector_matched = false;
      for (const auto& [parameter_name, parameter] : parameters) {
        selector_matched = selector_matched || parameter_matches_selector(parameter_name, selector);
      }
      if (!selector_matched) {
        throw std::invalid_argument("learning-rate group '" + group.group_name + "' selector '" + selector +
                                    "' matches no parameter of this model");
      }
    }
  }
}

}  // namespace

bool is_mixer_parameter(const std::string& parameter_name) {
  return parameter_name.find(".mixer.") != std::string::npos;
}

bool parameter_uses_weight_decay(const std::string& parameter_name, const mlx::core::array& parameter) {
  if (parameter.ndim() < 2 || ends_with(parameter_name, "_bias")) {
    return false;
  }
  if (parameter_name.find("layer_norm") != std::string::npos || parameter_name.find("ln_") != std::string::npos) {
    return false;
  }
  return true;
}

bool parameter_matches_selector(const std::string& parameter_name, const std::string& selector) {
  if (selector == "all") {
    return true;
  }
  if (selector == "mixer") {
    return is_mixer_parameter(parameter_name);
  }
  if (selector == "backbone") {
    return !is_mixer_parameter(parameter_name);
  }
  return glob_matches(parameter_name, selector);
}

std::vector<GroupedParameterName> assign_parameter_groups(const NamedParameters& parameters,
                                                          const std::vector<ParameterGroupSelection>& groups) {
  require_every_selector_matches(parameters, groups);
  std::vector<GroupedParameterName> grouped_names;
  std::vector<bool> group_has_parameter(groups.size(), false);
  for (const auto& [parameter_name, parameter] : parameters) {
    for (std::size_t group_index = 0; group_index < groups.size(); ++group_index) {
      if (group_selects(groups[group_index], parameter_name)) {
        grouped_names.push_back(GroupedParameterName{parameter_name, group_index});
        group_has_parameter[group_index] = true;
        break;
      }
    }
  }
  for (std::size_t group_index = 0; group_index < groups.size(); ++group_index) {
    if (!group_has_parameter[group_index]) {
      throw std::invalid_argument("learning-rate group '" + groups[group_index].group_name +
                                  "' owns no parameter: earlier groups already own everything it selects");
    }
  }
  if (grouped_names.empty()) {
    throw std::invalid_argument("the model has no trainable parameters");
  }
  return grouped_names;
}

}  // namespace mixbench
