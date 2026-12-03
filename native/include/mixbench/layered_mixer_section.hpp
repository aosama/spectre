#pragma once

#include <string>
#include <vector>

namespace mixbench {

// Reads the text of `methods.layered`:
//
//   layer_mixers: [caracal, caracal, softmax, ...]   # one registered name per block, in block order
//
// and returns the names. The list length is not checked against a model here: the section does not
// know how many blocks the model has, and LayeredMixer compares the two at transplant and mix time.
// Throws std::invalid_argument for malformed YAML, an unknown key, a missing or non-list
// `layer_mixers`, an empty list, a non-name entry, or the name `layered` itself (nesting has no meaning).
std::vector<std::string> parse_layered_mixer_section(const std::string& section_yaml);

}  // namespace mixbench
