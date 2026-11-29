#include <gtest/gtest.h>

#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>

#include "spectre/command_line.hpp"
#include "spectre/experiment_config.hpp"

namespace {

const char* const kTrainYaml = R"(
compute:
  device: cpu
gpt2:
  head_count: 4
  weights_path: weights/tiny.safetensors
data:
  tokens_path: data/tokens.safetensors
spectre_layer:
  d_model: 32
  head_count: 4
  n_fft: 16
  gate_hidden_width: 8
  causal_chunk_count: 2
training:
  mixer: spectre
  chunk0_initialization: false
  cotraining: false
  resume: false
  micro_batch: 2
  accumulation_steps: 2
  max_epochs: 1
  warmup_steps: 0
  learning_rate_peak: 0.0003
  learning_rate_floor: 0.00002
  weight_decay: 0.05
  gradient_clip_norm: 1.0
  early_stop_patience: 2
  wall_clock_budget_seconds: 30
  save_every_steps: 1
  log_every_steps: 1
  seed: 0
  checkpoint_directory: checkpoints
  run_name: tiny
  embedding_dropout: 0.0
  residual_dropout: 0.0
  attention_dropout: 0.0
)";

std::string with_line_replaced(const std::string& original_line, const std::string& replacement_line) {
  std::string yaml_text = kTrainYaml;
  const std::size_t line_start = yaml_text.find(original_line);
  EXPECT_NE(line_start, std::string::npos);
  yaml_text.replace(line_start, original_line.size(), replacement_line);
  return yaml_text;
}

}  // namespace

TEST(ExperimentConfig, should_parse_a_spectre_training_document_and_default_the_device_to_cpu) {
  const spectre::ExperimentConfig experiment = spectre::parse_experiment_config(kTrainYaml);
  EXPECT_EQ(experiment.compute.device, spectre::ComputeDeviceKind::Cpu);
  EXPECT_EQ(spectre::device_of(experiment).type, mlx::core::Device::cpu);
  EXPECT_EQ(experiment.training->mixer, spectre::MixerChoice::Spectre);
  EXPECT_EQ(experiment.spectre_layer->causal_chunk_count, 2);
  EXPECT_EQ(experiment.spectre_layer->gate_pooling, spectre::GatePooling::CausalPrefixMean);
  EXPECT_DOUBLE_EQ(experiment.training->learning_rate_peak, 0.0003);
}

TEST(ExperimentConfig, should_default_the_matmul_precision_to_float32) {
  const spectre::ExperimentConfig experiment = spectre::parse_experiment_config(kTrainYaml);
  EXPECT_EQ(experiment.compute.matmul_precision, spectre::MatmulPrecision::Float32);
}

TEST(ExperimentConfig, should_parse_an_explicit_tf32_and_float32_matmul_precision) {
  const spectre::ExperimentConfig tf32_experiment = spectre::parse_experiment_config(
      with_line_replaced("device: cpu", "device: cpu\n  matmul_precision: tf32"));
  EXPECT_EQ(tf32_experiment.compute.matmul_precision, spectre::MatmulPrecision::TensorFloat32);
  const spectre::ExperimentConfig float32_experiment = spectre::parse_experiment_config(
      with_line_replaced("device: cpu", "device: cpu\n  matmul_precision: float32"));
  EXPECT_EQ(float32_experiment.compute.matmul_precision, spectre::MatmulPrecision::Float32);
}

TEST(ExperimentConfig, should_reject_an_unknown_matmul_precision) {
  EXPECT_THROW(spectre::parse_experiment_config(with_line_replaced("device: cpu", "device: cpu\n  matmul_precision: float16")),
               std::invalid_argument);
  EXPECT_THROW(spectre::parse_experiment_config(with_line_replaced("device: cpu", "device: cpu\n  matmul_precision: \"\"")),
               std::invalid_argument);
}

TEST(ExperimentConfig, should_reject_an_unknown_key_and_a_dropout_of_one) {
  try {
    spectre::parse_experiment_config(with_line_replaced("run_name: tiny", "run_name: tiny\n  extra: 1"));
    FAIL() << "unknown training keys must fail";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("extra"), std::string::npos);
  }
  EXPECT_THROW(spectre::parse_experiment_config(with_line_replaced("embedding_dropout: 0.0", "embedding_dropout: 1.0")),
               std::invalid_argument);
}

TEST(ExperimentConfig, should_reject_chunk0_initialization_without_two_chunks) {
  const std::string legacy = with_line_replaced("causal_chunk_count: 2",
                                                "causal_chunk_count: 0\n  gate_pooling: whole_window_legacy");
  const std::string chunk0 = [&] {
    std::string yaml_text = legacy;
    const std::string original = "chunk0_initialization: false";
    yaml_text.replace(yaml_text.find(original), original.size(), "chunk0_initialization: true");
    return yaml_text;
  }();
  EXPECT_THROW(spectre::parse_experiment_config(chunk0), std::invalid_argument);
}

TEST(ExperimentConfig, should_load_the_shipped_recipes) {
  const std::filesystem::path config_directory(SPECTRE_CONFIG_DIR);
  const spectre::ExperimentConfig baseline =
      spectre::load_experiment_config(config_directory / "eval-gpt2-baseline.yaml");
  EXPECT_EQ(baseline.evaluation->mixer, spectre::MixerChoice::SoftmaxAttention);
  EXPECT_FALSE(baseline.training.has_value());
  EXPECT_THROW(spectre::require_training_run(baseline), std::invalid_argument);

  const spectre::ExperimentConfig legacy = spectre::load_experiment_config(config_directory / "train-r5-legacy.yaml");
  EXPECT_EQ(legacy.spectre_layer->gate_pooling, spectre::GatePooling::WholeWindowLegacy);
  EXPECT_FALSE(legacy.training->cotraining);

  const spectre::ExperimentConfig r11 = spectre::load_experiment_config(config_directory / "train-r11.yaml");
  EXPECT_TRUE(r11.training->chunk0_initialization);
  EXPECT_EQ(r11.training->early_stop_patience, 2);

  const spectre::ExperimentConfig cotraining =
      spectre::load_experiment_config(config_directory / "train-r10-cotraining.yaml");
  EXPECT_TRUE(cotraining.training->cotraining);
  EXPECT_EQ(cotraining.training->early_stop_patience, 3);
}

TEST(CommandLine, should_require_exactly_one_config_path) {
  std::ostringstream usage;
  char program[] = "spectre_train";
  char* missing[] = {program};
  EXPECT_FALSE(spectre::load_experiment_from_command(1, missing, usage).has_value());
  EXPECT_NE(usage.str().find("usage"), std::string::npos);

  char flag[] = "--config";
  char path[] = "does-not-exist-spectre.yaml";
  char* arguments[] = {program, flag, path};
  EXPECT_THROW(spectre::load_experiment_from_command(3, arguments, usage), std::runtime_error);
}
