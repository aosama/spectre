#pragma once

// A tiny softmax GPT-2 (vocabulary 16, context 8) for probe tests: small enough that a whole probe
// runs in milliseconds, real enough that logits come from gpt2_logits.
#include <memory>

#include "mixbench/gpt2_model.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/transplant.hpp"
#include "tiny_gpt2.hpp"

namespace mixbench::testing {

struct TinyProbeModel {
  Gpt2ModelSpec spec;
  NamedParameters parameters;
};

inline TinyProbeModel make_tiny_probe_model(unsigned weight_seed, const mx::Device& device) {
  const TinyGpt2Shape shape;
  auto mixer = std::make_shared<softmax_attention::SoftmaxAttentionMixer>();
  ImportedGpt2 imported = transplant_mixers(make_tiny_hugging_face_weights(shape, weight_seed, device),
                                            shape.head_count, *mixer, device);
  return {{imported.architecture, mixer}, std::move(imported.parameters)};
}

// The tiny vocabulary's last id plays <|endoftext|> in these tests.
inline constexpr int kTinyBosTokenId = 15;

}  // namespace mixbench::testing
