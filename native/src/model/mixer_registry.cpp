#include "mixbench/mixer_registry.hpp"

#include <stdexcept>

#include "mixbench/caracal/caracal_mixer.hpp"
#include "mixbench/gated_deltanet/gated_delta_mixer.hpp"
#include "mixbench/layered_mixer_factory.hpp"
#include "mixbench/log_linear_gated_deltanet/log_linear_gated_delta_mixer.hpp"
#include "mixbench/hedgehog_linear_attention/hedgehog_mixer.hpp"
#include "mixbench/sliding_window_attention/sliding_window_attention.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/spectre/spectre_mixer.hpp"

namespace mixbench {

namespace {

using MixerFactory = std::shared_ptr<const TokenMixer> (*)(const MethodSections&);

struct RegisteredMixer {
  const char* mixer_name;
  MixerFactory factory;
};

// The one place that lists the methods. A new paper's mixer adds its folder
// under native/methods/ and one row here; nothing else in the bench changes.
constexpr RegisteredMixer kRegisteredMixers[] = {
    {"softmax", &softmax_attention::make_softmax_attention_mixer},
    {"spectre", &spectre::make_spectre_mixer},
    {"caracal", &caracal::make_caracal_mixer},
    {"layered", &make_layered_mixer},
    {"hedgehog", &hedgehog_linear_attention::make_hedgehog_mixer},
    {"sliding_window", &sliding_window_attention::make_sliding_window_mixer},
    {"gated_delta", &gated_deltanet::make_gated_delta_mixer},
    {"log_linear_gated_delta", &log_linear_gated_deltanet::make_log_linear_gated_delta_mixer},
};

std::string registered_names_text() {
  std::string names_text;
  for (const RegisteredMixer& registered : kRegisteredMixers) {
    names_text += (names_text.empty() ? "" : ", ") + std::string(registered.mixer_name);
  }
  return names_text;
}

}  // namespace

std::shared_ptr<const TokenMixer> make_token_mixer(const std::string& mixer_name, const MethodSections& method_sections) {
  for (const RegisteredMixer& registered : kRegisteredMixers) {
    if (mixer_name == registered.mixer_name) {
      return registered.factory(method_sections);
    }
  }
  throw std::invalid_argument("unknown mixer '" + mixer_name + "'; registered mixers: " + registered_names_text());
}

std::vector<std::string> registered_mixer_names() {
  std::vector<std::string> mixer_names;
  for (const RegisteredMixer& registered : kRegisteredMixers) {
    mixer_names.emplace_back(registered.mixer_name);
  }
  return mixer_names;
}

}  // namespace mixbench
