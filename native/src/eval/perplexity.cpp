#include "spectre/perplexity.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "spectre/checkpoint.hpp"
#include "spectre/parameter_io.hpp"
#include "spectre/progress_reporter.hpp"
#include "spectre/transplant.hpp"

namespace mx = mlx::core;

namespace spectre {

namespace {

const mx::array& blocks_for_split(const TokenBlocks& blocks, const std::string& split_name) {
  if (split_name == "train") {
    return blocks.train;
  }
  if (split_name == "validation") {
    return blocks.validation;
  }
  if (split_name == "test") {
    return blocks.test;
  }
  throw std::invalid_argument("unknown split '" + split_name + "'");
}

double host_sum_of_floats(const mx::array& values) {
  mx::array contiguous_values = mx::contiguous(values);
  mx::eval(contiguous_values);
  const float* first_value = contiguous_values.data<float>();
  double sum = 0.0;
  for (std::size_t value_index = 0; value_index < contiguous_values.size(); ++value_index) {
    sum += static_cast<double>(first_value[value_index]);
  }
  return sum;
}

double next_token_negative_log_likelihood(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                          const mx::array& token_ids, mx::StreamOrDevice stream) {
  const mx::array logits = gpt2_logits(spec, parameters, token_ids, Gpt2ForwardOptions{}, stream);
  const int batch_size = token_ids.shape(0);
  const int sequence_length = token_ids.shape(1);
  const mx::array next_logits = mx::slice(
      logits, {0, 0, 0}, {batch_size, sequence_length - 1, spec.architecture.vocabulary_size}, stream);
  const mx::array next_tokens = mx::slice(token_ids, {0, 1}, {batch_size, sequence_length}, stream);
  return host_sum_of_floats(mx::fast::cross_entropy(next_logits, next_tokens, stream));
}

ImportedGpt2 load_evaluation_model(const ExperimentConfig& experiment, const EvaluationConfig& evaluation,
                                   mx::StreamOrDevice stream) {
  const int head_count = require_gpt2_source(experiment).head_count;
  if (!evaluation.checkpoint_path.empty()) {
    TrainingCheckpoint checkpoint = load_training_checkpoint(evaluation.checkpoint_path);
    ImportedGpt2 loaded;
    loaded.parameters = std::move(checkpoint.parameters);
    loaded.architecture = read_gpt2_architecture(loaded.parameters, head_count);
    return loaded;
  }
  const NamedParameters hugging_face = load_named_parameters(require_gpt2_source(experiment).weights_path);
  if (evaluation.mixer == MixerChoice::Spectre) {
    if (!experiment.spectre_layer) {
      throw std::invalid_argument("a spectre eval requires a spectre_layer section");
    }
    return transplant_spectre_mixers(hugging_face, head_count, *experiment.spectre_layer, false, stream);
  }
  return import_hugging_face_gpt2(hugging_face, head_count, stream);
}

Gpt2ModelSpec spec_for_evaluation(const ImportedGpt2& imported, const ExperimentConfig& experiment,
                                  const EvaluationConfig& evaluation) {
  Gpt2ModelSpec spec;
  spec.architecture = imported.architecture;
  if (evaluation.mixer == MixerChoice::SoftmaxAttention) {
    spec.mixer = Gpt2MixerKind::SoftmaxAttention;
    return spec;
  }
  spec.mixer = Gpt2MixerKind::Spectre;
  spec.spectre_layer = *experiment.spectre_layer;
  return spec;
}

}  // namespace

PerplexityMeasurement measure_perplexity(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                         const mx::array& token_blocks, int micro_batch, std::ostream& output,
                                         mx::StreamOrDevice stream) {
  if (micro_batch < 1) {
    throw std::invalid_argument("micro_batch must be positive");
  }
  if (token_blocks.ndim() != 2 || token_blocks.dtype() != mx::int32 || token_blocks.shape(0) < 1 ||
      token_blocks.shape(1) < 2) {
    throw std::invalid_argument("perplexity expects int32 blocks of shape (block_count, sequence >= 2)");
  }
  const int block_count = token_blocks.shape(0);
  const int predicted_tokens_per_block = token_blocks.shape(1) - 1;
  ProgressReporter reporter("eval", output, true);
  double negative_log_likelihood_sum = 0.0;
  for (int block_start = 0; block_start < block_count; block_start += micro_batch) {
    const int batch_count = std::min(micro_batch, block_count - block_start);
    std::vector<int> block_indices(static_cast<std::size_t>(batch_count));
    for (int batch_index = 0; batch_index < batch_count; ++batch_index) {
      block_indices[static_cast<std::size_t>(batch_index)] = block_start + batch_index;
    }
    const mx::array token_ids = gather_token_blocks(token_blocks, block_indices, stream);
    negative_log_likelihood_sum += next_token_negative_log_likelihood(spec, parameters, token_ids, stream);
    const int blocks_finished = block_start + batch_count;
    reporter.update(static_cast<double>(blocks_finished) / static_cast<double>(block_count),
                    "blocks " + std::to_string(blocks_finished) + "/" + std::to_string(block_count));
  }
  if (!std::isfinite(negative_log_likelihood_sum)) {
    throw std::runtime_error("perplexity sum is not finite");
  }
  PerplexityMeasurement measurement;
  measurement.predicted_token_count = static_cast<std::int64_t>(block_count) * predicted_tokens_per_block;
  measurement.mean_negative_log_likelihood =
      negative_log_likelihood_sum / static_cast<double>(measurement.predicted_token_count);
  measurement.perplexity = std::exp(measurement.mean_negative_log_likelihood);
  return measurement;
}

PerplexityMeasurement run_evaluation(const ExperimentConfig& experiment, std::ostream& output) {
  const mx::Device device = device_of(experiment);
  mx::set_default_device(device);
  const EvaluationConfig& evaluation = require_evaluation(experiment);
  const TokenBlocks blocks = load_token_blocks(require_token_data(experiment).tokens_path);
  const ImportedGpt2 imported = load_evaluation_model(experiment, evaluation, device);
  const Gpt2ModelSpec spec = spec_for_evaluation(imported, experiment, evaluation);
  const PerplexityMeasurement measurement = measure_perplexity(
      spec, imported.parameters, blocks_for_split(blocks, evaluation.split), evaluation.micro_batch, output, device);
  output << evaluation.split << " mean nll " << measurement.mean_negative_log_likelihood << " perplexity "
         << measurement.perplexity << " tokens " << measurement.predicted_token_count << "\n";
  return measurement;
}

}  // namespace spectre
