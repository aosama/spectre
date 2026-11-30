#include "mixbench/parameter_io.hpp"

#include <stdexcept>
#include <unordered_map>

namespace mx = mlx::core;

namespace mixbench {

void save_named_parameters(const std::filesystem::path& file_path, const NamedParameters& parameters) {
  std::unordered_map<std::string, mx::array> tensors_by_name;
  for (const auto& [name, tensor] : parameters) {
    tensors_by_name.emplace(name, tensor);
  }
  try {
    mx::save_safetensors(file_path.string(), tensors_by_name);
  } catch (const std::exception& write_error) {
    throw std::runtime_error("cannot write parameters to " + file_path.string() + ": " + write_error.what());
  }
}

NamedParameters load_named_parameters(const std::filesystem::path& file_path) {
  try {
    auto [tensors_by_name, metadata] = mx::load_safetensors(file_path.string());
    NamedParameters parameters;
    for (auto& [name, tensor] : tensors_by_name) {
      parameters.emplace(name, tensor);
    }
    return parameters;
  } catch (const std::exception& read_error) {
    throw std::runtime_error("cannot read parameters from " + file_path.string() + ": " + read_error.what());
  }
}

}  // namespace mixbench
