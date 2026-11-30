#pragma once

#include <filesystem>

#include "mixbench/named_parameters.hpp"

namespace mixbench {

// Writes every parameter to one safetensors file (evaluating them first).
// Throws std::runtime_error when the file cannot be written.
void save_named_parameters(const std::filesystem::path& file_path, const NamedParameters& parameters);

// Reads a safetensors file back, bit-exactly. The same format holds the test
// fixtures exported from Python and, later, Hugging Face GPT-2 weights.
// Throws std::runtime_error when the file cannot be read.
NamedParameters load_named_parameters(const std::filesystem::path& file_path);

}  // namespace mixbench
