#include "mixbench/layered_mixer_factory.hpp"

#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/layered_mixer.hpp"
#include "mixbench/layered_mixer_section.hpp"
#include "mixbench/mixer_registry.hpp"

namespace mixbench {

std::shared_ptr<const TokenMixer> make_layered_mixer(const MethodSections& method_sections) {
  const auto section = method_sections.find(kLayeredMixerName);
  if (section == method_sections.end()) {
    throw std::invalid_argument("the layered mixer requires a methods.layered section");
  }
  const std::vector<std::string> mixer_names = parse_layered_mixer_section(section->second);
  // One instance per distinct name: mixers are stateless, and sharing keeps
  // eight caracal layers from parsing the same section eight times.
  std::map<std::string, std::shared_ptr<const TokenMixer>> mixer_by_name;
  std::vector<std::shared_ptr<const TokenMixer>> mixer_for_each_layer;
  for (const std::string& mixer_name : mixer_names) {
    if (mixer_by_name.find(mixer_name) == mixer_by_name.end()) {
      mixer_by_name.emplace(mixer_name, make_token_mixer(mixer_name, method_sections));
    }
    mixer_for_each_layer.push_back(mixer_by_name.at(mixer_name));
  }
  return std::make_shared<LayeredMixer>(std::move(mixer_for_each_layer));
}

}  // namespace mixbench
