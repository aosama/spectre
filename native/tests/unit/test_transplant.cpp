#include "mixbench/transplant.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class TransplantTest : public support::DeviceTest {};

// A test double: records which blocks it was asked to transplant and marks each one.
class RecordingMixer : public mixbench::TokenMixer {
 public:
  mutable std::vector<int> transplanted_layers;

  std::string name() const override { return "recording"; }
  void transplant_block(mixbench::NamedParameters& parameters, int layer_index, const mixbench::Gpt2Architecture&,
                        mx::StreamOrDevice stream) const override {
    transplanted_layers.push_back(layer_index);
    parameters.insert_or_assign(mixbench::block_parameter_name(layer_index, "mixer.marker"),
                                mx::full({1}, static_cast<float>(layer_index), mx::float32, stream));
  }
  mx::array mix(const mixbench::NamedParameters&, int, const mixbench::Gpt2Architecture&,
                const mx::array& normalized_hidden, const mixbench::Gpt2ForwardOptions&,
                mx::StreamOrDevice) const override {
    return normalized_hidden;
  }
  bool supports_attention_dropout() const override { return false; }
  bool claims_causality() const override { return true; }
};

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(TransplantTest);

TEST_P(TransplantTest, should_hand_every_block_to_the_mixer_once_in_order) {
  support::TinyGpt2Shape shape;
  shape.layer_count = 3;
  const RecordingMixer mixer;
  const mixbench::ImportedGpt2 transplanted = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 2, GetParam()), shape.head_count, mixer, GetParam());
  EXPECT_EQ(mixer.transplanted_layers, (std::vector<int>{0, 1, 2}));
  EXPECT_EQ(support::to_host_floats(transplanted.parameters.at("blocks.2.mixer.marker"))[0], 2.0f);
  EXPECT_EQ(transplanted.architecture.layer_count, 3);
}

TEST_P(TransplantTest, should_keep_the_pretrained_attention_for_the_softmax_mixer) {
  const support::TinyGpt2Shape shape;
  const mixbench::NamedParameters hugging_face = support::make_tiny_hugging_face_weights(shape, 3, GetParam());
  const mixbench::softmax_attention::SoftmaxAttentionMixer mixer;
  const mixbench::ImportedGpt2 transplanted = mixbench::transplant_mixers(hugging_face, shape.head_count, mixer, GetParam());
  EXPECT_EQ(support::to_host_floats(transplanted.parameters.at("blocks.0.mixer.qkv_weight")),
            support::to_host_floats(hugging_face.at("h.0.attn.c_attn.weight")));
}

TEST_P(TransplantTest, should_reject_weights_whose_head_count_does_not_divide_d_model) {
  const support::TinyGpt2Shape shape;
  const RecordingMixer mixer;
  EXPECT_THROW(mixbench::transplant_mixers(support::make_tiny_hugging_face_weights(shape, 4, GetParam()), 3, mixer,
                                           GetParam()),
               std::invalid_argument);
  EXPECT_TRUE(mixer.transplanted_layers.empty());
}
