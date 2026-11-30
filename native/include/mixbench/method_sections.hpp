#pragma once

#include <map>
#include <string>

namespace mixbench {

// Each method's own YAML settings, keyed by mixer name: the text of
// `methods.<name>` in the experiment file. The experiment loader stores the text
// without reading it; only the method parses its own section, so adding a method
// never touches the shared loader.
using MethodSections = std::map<std::string, std::string>;

}  // namespace mixbench
