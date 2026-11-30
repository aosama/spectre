#include "mixbench/transplant.hpp"

#include <vector>

namespace mx = mlx::core;

namespace mixbench {

ImportedGpt2 transplant_mixers(const NamedParameters& hugging_face_weights, int head_count, const TokenMixer& mixer,
                               mx::StreamOrDevice stream) {
  ImportedGpt2 transplanted = import_hugging_face_gpt2(hugging_face_weights, head_count, stream);
  for (int layer_index = 0; layer_index < transplanted.architecture.layer_count; ++layer_index) {
    mixer.transplant_block(transplanted.parameters, layer_index, transplanted.architecture, stream);
  }
  // Evaluate once here: MLX is lazy, and a transplant left pending would be
  // recomputed from the source weights inside every training step.
  std::vector<mx::array> placed_parameters;
  placed_parameters.reserve(transplanted.parameters.size());
  for (const auto& [parameter_name, parameter] : transplanted.parameters) {
    placed_parameters.push_back(parameter);
  }
  mx::eval(placed_parameters);
  return transplanted;
}

}  // namespace mixbench
