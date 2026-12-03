#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "mixbench/gpt2_detokenizer.hpp"
#include "mixbench/gpt2_tokenizer.hpp"
#include "mixbench/matmul_precision.hpp"
#include "mixbench/mixer_registry.hpp"
#include "mixbench/parameter_io.hpp"
#include "mixbench/text_generation.hpp"
#include "mixbench/transplant.hpp"

namespace {

namespace mx = mlx::core;

constexpr int kGpt2SmallHeadCount = 12;
constexpr int kGoldenNewTokenCount = 20;
const std::string kGoldenPrompt = "I enjoy walking with my cute dog";

// Recorded once from this code on the CPU in float32 (2026-12-03) and committed: the record that later
// changes to the forward, the transplant, the tokenizer or the decoding loop leave pretrained GPT-2's
// greedy text alone. The text also agrees with the greedy GPT-2 output for this prompt in Hugging Face's
// "How to generate text" guide, an outside check that the forward and the BPE round trip are right.
const std::vector<std::int32_t> kGoldenContinuationTokenIds = {11,   475, 314, 1101, 407, 1654, 611, 314,  1183, 1683,
                                                               307,  1498, 284, 2513, 351, 616,  3290, 13, 314,  1101};
const std::string kGoldenContinuationText = ", but I'm not sure if I'll ever be able to walk with my dog. I'm";

std::filesystem::path repository_path(const std::string& relative_path) {
  return std::filesystem::path(MIXBENCH_REPOSITORY_ROOT) / relative_path;
}

// The golden ids are float32 CPU argmaxes, so the test pins the device and the matmul precision itself
// and restores both: on an M5 GPU the TF32 default alone could flip a near tie.
class CpuFloat32Scope {
 public:
  CpuFloat32Scope() : previous_device_(mx::default_device()), previous_precision_(mixbench::current_matmul_precision()) {
    mx::set_default_device(mx::Device::cpu);
    mixbench::apply_matmul_precision(mixbench::MatmulPrecision::Float32);
  }
  ~CpuFloat32Scope() {
    mx::set_default_device(previous_device_);
    mixbench::apply_matmul_precision(previous_precision_);
  }
  CpuFloat32Scope(const CpuFloat32Scope&) = delete;
  CpuFloat32Scope& operator=(const CpuFloat32Scope&) = delete;

 private:
  mx::Device previous_device_;
  mixbench::MatmulPrecision previous_precision_;
};

}  // namespace

// The real weights and vocabulary are not committed, so a clone without the weights/ links skips this
// test instead of failing; native/README.md shows how to create them.
TEST(Gpt2GreedyGolden, should_write_the_recorded_greedy_continuation_with_zero_shot_softmax_on_the_cpu) {
  const std::filesystem::path weights_path = repository_path("weights/gpt2-small.safetensors");
  const std::filesystem::path vocabulary_path = repository_path("weights/gpt2-tokenizer/vocab.json");
  const std::filesystem::path merges_path = repository_path("weights/gpt2-tokenizer/merges.txt");
  for (const std::filesystem::path& required_path : {weights_path, vocabulary_path, merges_path}) {
    if (!std::filesystem::exists(required_path)) {
      GTEST_SKIP() << required_path << " not found; see native/README.md, WikiText-2 tokenization";
    }
  }
  const CpuFloat32Scope cpu_float32;
  const mixbench::Gpt2TokenIdBySymbol token_id_by_symbol = mixbench::load_gpt2_vocabulary(vocabulary_path);
  mixbench::Gpt2Tokenizer tokenizer(token_id_by_symbol, mixbench::load_gpt2_merges(merges_path));
  const std::shared_ptr<const mixbench::TokenMixer> softmax_mixer = mixbench::make_token_mixer("softmax", {});
  mixbench::ImportedGpt2 imported = mixbench::transplant_mixers(mixbench::load_named_parameters(weights_path),
                                                                kGpt2SmallHeadCount, *softmax_mixer, mx::Device::cpu);
  const mixbench::Gpt2ModelSpec spec{imported.architecture, softmax_mixer};
  mixbench::NextTokenSampler greedy_sampler(mixbench::SamplingConfig{}, 1);
  const mixbench::GeneratedContinuation continuation =
      mixbench::generate_continuation(spec, imported.parameters, tokenizer.encode(kGoldenPrompt), kGoldenNewTokenCount,
                                      greedy_sampler, nullptr, mx::Device::cpu);
  const std::string continuation_text =
      mixbench::replace_invalid_utf8(mixbench::Gpt2Detokenizer(token_id_by_symbol).decode_bytes(continuation.token_ids));
  EXPECT_EQ(continuation.token_ids, kGoldenContinuationTokenIds) << "text: [" << continuation_text << "]";
  EXPECT_EQ(continuation_text, kGoldenContinuationText);
}
