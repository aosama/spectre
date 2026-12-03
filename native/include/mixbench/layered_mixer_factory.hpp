#pragma once

#include <memory>

#include "mixbench/method_sections.hpp"
#include "mixbench/token_mixer.hpp"

namespace mixbench {

// Registry factory for `layered`: parses `methods.layered` and builds each named mixer from the same
// MethodSections, so every named method reads its own `methods.<name>` section. Throws
// std::invalid_argument for a missing section, any error parse_layered_mixer_section reports, or any
// error the named mixers raise.
std::shared_ptr<const TokenMixer> make_layered_mixer(const MethodSections& method_sections);

}  // namespace mixbench
