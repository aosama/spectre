#pragma once

#include <memory>
#include <string>
#include <vector>

#include "mixbench/method_sections.hpp"
#include "mixbench/token_mixer.hpp"

namespace mixbench {

// Builds the named mixer from its section. Throws std::invalid_argument for an
// unknown name (listing the registered ones) or for settings the method rejects.
std::shared_ptr<const TokenMixer> make_token_mixer(const std::string& mixer_name, const MethodSections& method_sections);

// Registered names in a stable order, for messages and for benchmarks that sweep every mixer.
std::vector<std::string> registered_mixer_names();

}  // namespace mixbench
