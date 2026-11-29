#pragma once

#include <filesystem>
#include <optional>
#include <string>

#include <mlx/mlx.h>

#include "spectre/config_types.hpp"
#include "spectre/matmul_precision.hpp"

namespace spectre {

// One YAML document, one section per loader (Issue #5, D4). Absent sections are
// left empty so an eval config does not have to carry a trainer, and the
// training app checks the sections it needs.
enum class MixerChoice { SoftmaxAttention, Spectre };
enum class ComputeDeviceKind { Cpu, Gpu };

struct ComputeConfig {
  // CPU unless the file names the GPU. The machine has one GPU and it stays
  // free until a config asks for it.
  ComputeDeviceKind device = ComputeDeviceKind::Cpu;
  // Optional key `matmul_precision: float32 | tf32`. Full float32 unless the
  // file opts in, because TF32 breaks parity with the Python reference.
  MatmulPrecision matmul_precision = MatmulPrecision::Float32;
};

struct Gpt2SourceConfig {
  int head_count = 0;
  std::string weights_path;
};

struct TokenDataConfig {
  std::string tokens_path;
};

struct TrainingRunConfig {
  MixerChoice mixer = MixerChoice::Spectre;
  bool chunk0_initialization = false;
  bool cotraining = false;
  bool resume = false;
  int micro_batch = 0;
  int accumulation_steps = 0;
  int max_epochs = 0;
  int warmup_steps = 0;
  double learning_rate_peak = 0;
  double learning_rate_floor = 0;
  double weight_decay = 0;
  double gradient_clip_norm = 0;
  int early_stop_patience = 0;
  double wall_clock_budget_seconds = 0;
  int save_every_steps = 0;
  int log_every_steps = 0;
  int seed = 0;
  std::string checkpoint_directory;
  std::string run_name;
  float embedding_dropout = 0;
  float residual_dropout = 0;
  float attention_dropout = 0;
};

struct EvaluationConfig {
  MixerChoice mixer = MixerChoice::SoftmaxAttention;
  std::string split;
  int micro_batch = 0;
  // Empty means: load Hugging Face weights (and transplant, when the mixer is SPECTRE).
  std::string checkpoint_path;
};

struct ExperimentConfig {
  std::optional<SpectreLayerConfig> spectre_layer;
  ComputeConfig compute;
  std::optional<Gpt2SourceConfig> gpt2;
  std::optional<TokenDataConfig> token_data;
  std::optional<TrainingRunConfig> training;
  std::optional<EvaluationConfig> evaluation;
};

// Throws std::invalid_argument for an unknown key, a missing required key, or a
// value outside the recipe (dropout outside [0, 1), a non-positive clip, ...).
ExperimentConfig parse_experiment_config(const std::string& yaml_text);
ExperimentConfig load_experiment_config(const std::filesystem::path& config_path);

mlx::core::Device device_of(const ExperimentConfig& experiment);

// Makes the compute section take effect for the whole process: the default
// device and the matmul precision. Apps call it once, before building a model.
void apply_compute_config(const ExperimentConfig& experiment);

const Gpt2SourceConfig& require_gpt2_source(const ExperimentConfig& experiment);
const TokenDataConfig& require_token_data(const ExperimentConfig& experiment);
const TrainingRunConfig& require_training_run(const ExperimentConfig& experiment);
const EvaluationConfig& require_evaluation(const ExperimentConfig& experiment);

}  // namespace spectre
