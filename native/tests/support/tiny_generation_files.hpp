#pragma once

// Files a generation run reads, made from a tiny GPT-2: Hugging Face-named weights for the transplant
// path, and a training checkpoint of the same weights already transplanted to softmax attention for the
// checkpoint path. Both paths must then build the same model.
#include <filesystem>

#include "mixbench/checkpoint.hpp"
#include "mixbench/parameter_io.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/transplant.hpp"
#include "tiny_gpt2.hpp"

namespace mixbench::testing {

inline void write_tiny_generation_files(const TinyGpt2Shape& shape, unsigned weight_seed, const mx::Device& device,
                                        const std::filesystem::path& hugging_face_weights_path,
                                        const std::filesystem::path& softmax_checkpoint_path) {
  const NamedParameters hugging_face_weights = make_tiny_hugging_face_weights(shape, weight_seed, device);
  save_named_parameters(hugging_face_weights_path, hugging_face_weights);
  softmax_attention::SoftmaxAttentionMixer softmax_mixer;
  TrainingCheckpoint checkpoint;
  checkpoint.parameters = transplant_mixers(hugging_face_weights, shape.head_count, softmax_mixer, device).parameters;
  checkpoint.run_name = "tiny-generation";
  save_training_checkpoint(softmax_checkpoint_path, checkpoint);
}

}  // namespace mixbench::testing
