#include "spectre/trainer.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <functional>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "spectre/gradient_clipping.hpp"
#include "spectre/lr_schedule.hpp"
#include "spectre/parameter_io.hpp"
#include "spectre/parameter_roles.hpp"
#include "spectre/perplexity.hpp"
#include "spectre/token_blocks.hpp"
#include "spectre/transplant.hpp"

namespace mx = mlx::core;

namespace spectre {

namespace {

std::atomic<bool> stop_after_this_step{false};

void request_training_stop(int) { stop_after_this_step.store(true); }

class TrainingStopSignals {
 public:
  TrainingStopSignals() {
    stop_after_this_step.store(false);
    previous_interrupt_ = std::signal(SIGINT, request_training_stop);
    previous_terminate_ = std::signal(SIGTERM, request_training_stop);
  }
  ~TrainingStopSignals() {
    std::signal(SIGINT, previous_interrupt_);
    std::signal(SIGTERM, previous_terminate_);
  }
  TrainingStopSignals(const TrainingStopSignals&) = delete;
  TrainingStopSignals& operator=(const TrainingStopSignals&) = delete;

 private:
  void (*previous_interrupt_)(int) = SIG_DFL;
  void (*previous_terminate_)(int) = SIG_DFL;
};

double seconds_since(std::chrono::steady_clock::time_point started) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

// Frozen weights are captured by handle. Trainable weights arrive as arguments
// so value_and_grad can see them; they are not also captured.
class MeanTokenLoss {
 public:
  MeanTokenLoss(Gpt2ModelSpec spec, NamedParameters frozen_parameters, std::vector<std::string> trainable_names,
                mx::array token_ids, Gpt2ForwardOptions options, mx::StreamOrDevice stream)
      : spec_(std::move(spec)),
        frozen_parameters_(std::move(frozen_parameters)),
        trainable_names_(std::move(trainable_names)),
        token_ids_(std::move(token_ids)),
        options_(options),
        stream_(std::move(stream)) {}

  mx::array operator()(const std::vector<mx::array>& trainable_values) const {
    NamedParameters forward_parameters = frozen_parameters_;
    for (std::size_t parameter_index = 0; parameter_index < trainable_names_.size(); ++parameter_index) {
      forward_parameters.insert_or_assign(trainable_names_[parameter_index], trainable_values[parameter_index]);
    }
    return language_model_mean_nll(spec_, forward_parameters, token_ids_, options_, stream_);
  }

 private:
  Gpt2ModelSpec spec_;
  NamedParameters frozen_parameters_;
  std::vector<std::string> trainable_names_;
  mx::array token_ids_;
  Gpt2ForwardOptions options_;
  mx::StreamOrDevice stream_;
};

struct MicroBatchDerivative {
  mx::array loss;
  std::vector<mx::array> gradients;
};

NamedParameters frozen_parameters(const NamedParameters& parameters, const std::vector<std::string>& trainable_names) {
  NamedParameters frozen = parameters;
  for (const std::string& parameter_name : trainable_names) {
    frozen.erase(parameter_name);
  }
  return frozen;
}

MicroBatchDerivative differentiate_micro_batch(const NamedParameters& parameters, const Gpt2ModelSpec& spec,
                                               const Gpt2ForwardOptions& options, const mx::array& token_ids,
                                               const std::vector<std::string>& trainable_names,
                                               mx::StreamOrDevice stream) {
  std::vector<mx::array> primals;
  primals.reserve(trainable_names.size());
  for (const std::string& parameter_name : trainable_names) {
    primals.push_back(parameters.at(parameter_name));
  }
  std::vector<int> argument_numbers(trainable_names.size());
  std::iota(argument_numbers.begin(), argument_numbers.end(), 0);
  MeanTokenLoss loss(spec, frozen_parameters(parameters, trainable_names), trainable_names, token_ids, options, stream);
  const std::function<mx::array(const std::vector<mx::array>&)> loss_function(loss);
  const auto loss_and_gradient = mx::value_and_grad(loss_function, argument_numbers)(primals);
  return MicroBatchDerivative{loss_and_gradient.first, loss_and_gradient.second};
}

void add_scaled_gradient(std::vector<mx::array>& accumulated, const std::vector<mx::array>& gradients, float scale,
                         mx::StreamOrDevice stream) {
  if (accumulated.empty()) {
    accumulated.reserve(gradients.size());
    for (const mx::array& gradient : gradients) {
      accumulated.push_back(mx::divide(gradient, mx::array(scale), stream));
    }
    return;
  }
  for (std::size_t gradient_index = 0; gradient_index < accumulated.size(); ++gradient_index) {
    const mx::array scaled = mx::divide(gradients[gradient_index], mx::array(scale), stream);
    accumulated[gradient_index] = mx::add(accumulated[gradient_index], scaled, stream);
  }
}

float read_loss(const mx::array& loss) {
  mx::array loss_value = loss;
  mx::eval(loss_value);
  return loss_value.item<float>();
}

void apply_adamw(NamedParameters& parameters, OptimizerMoments& moments, const std::vector<std::string>& trainable_names,
                 const std::vector<mx::array>& gradients, const OptimizerStepRequest& request,
                 mx::StreamOrDevice stream) {
  std::vector<mx::array> updated_tensors;
  for (std::size_t parameter_index = 0; parameter_index < trainable_names.size(); ++parameter_index) {
    const std::string& parameter_name = trainable_names[parameter_index];
    const mx::array& parameter = parameters.at(parameter_name);
    if (!moments.by_name.contains(parameter_name)) {
      moments.by_name.insert_or_assign(parameter_name, zero_adam_moment(parameter, stream));
    }
    const float decay = parameter_uses_weight_decay(parameter_name, parameter) ? request.weight_decay : 0.0f;
    const float learning_rate =
        request.learning_rate * parameter_learning_rate_scale(parameter_name, request.cotraining);
    parameters.insert_or_assign(
        parameter_name, adamw_update(parameter, gradients[parameter_index], moments.by_name.at(parameter_name),
                                     request.adam_step_index, learning_rate, decay, request.adam, stream));
    updated_tensors.push_back(parameters.at(parameter_name));
    updated_tensors.push_back(moments.by_name.at(parameter_name).first_moment);
    updated_tensors.push_back(moments.by_name.at(parameter_name).second_moment);
  }
  mx::eval(updated_tensors);
}

int steps_in_one_epoch(int block_count, int micro_batch, int accumulation_steps) {
  const int effective_batch = micro_batch * accumulation_steps;
  if (block_count < effective_batch) {
    throw std::invalid_argument("the training split has fewer blocks than one effective batch");
  }
  return block_count / effective_batch;
}

std::vector<mx::array> batches_for_step(const mx::array& train_blocks, int completed_steps, int epoch_step_count,
                                        const TrainingRunConfig& training, mx::StreamOrDevice stream) {
  const int epoch = completed_steps / epoch_step_count;
  const int step_in_epoch = completed_steps % epoch_step_count;
  const std::uint32_t order_seed = static_cast<std::uint32_t>(training.seed) + static_cast<std::uint32_t>(epoch);
  const std::vector<int> block_order = seeded_block_order(train_blocks.shape(0), order_seed);
  const int effective_batch = training.micro_batch * training.accumulation_steps;
  const int first_block = step_in_epoch * effective_batch;
  std::vector<mx::array> batches;
  for (int micro_index = 0; micro_index < training.accumulation_steps; ++micro_index) {
    std::vector<int> block_indices(static_cast<std::size_t>(training.micro_batch));
    for (int row_index = 0; row_index < training.micro_batch; ++row_index) {
      block_indices[static_cast<std::size_t>(row_index)] =
          block_order[static_cast<std::size_t>(first_block + micro_index * training.micro_batch + row_index)];
    }
    batches.push_back(gather_token_blocks(train_blocks, block_indices, stream));
  }
  return batches;
}

Gpt2ForwardOptions training_forward_options(const TrainingRunConfig& training) {
  // The configured dropout applies on every step. The Python trainer left the
  // loaded model in eval, so its first epoch ran with dropout off; that is not copied.
  Gpt2ForwardOptions options;
  options.is_training = true;
  options.embedding_dropout_probability = training.embedding_dropout;
  options.residual_dropout_probability = training.residual_dropout;
  options.attention_dropout_probability = training.attention_dropout;
  return options;
}

Gpt2ModelSpec training_spec(const ImportedGpt2& imported, const ExperimentConfig& experiment,
                            const TrainingRunConfig& training) {
  Gpt2ModelSpec spec;
  spec.architecture = imported.architecture;
  if (training.mixer == MixerChoice::SoftmaxAttention) {
    spec.mixer = Gpt2MixerKind::SoftmaxAttention;
    return spec;
  }
  spec.mixer = Gpt2MixerKind::Spectre;
  spec.spectre_layer = *experiment.spectre_layer;
  return spec;
}

ImportedGpt2 load_training_model(const ExperimentConfig& experiment, const TrainingRunConfig& training,
                                 mx::StreamOrDevice stream) {
  const int head_count = require_gpt2_source(experiment).head_count;
  const NamedParameters hugging_face = load_named_parameters(require_gpt2_source(experiment).weights_path);
  if (training.mixer == MixerChoice::Spectre) {
    return transplant_spectre_mixers(hugging_face, head_count, *experiment.spectre_layer,
                                     training.chunk0_initialization, stream);
  }
  return import_hugging_face_gpt2(hugging_face, head_count, stream);
}

TrainingCheckpoint checkpoint_from(const NamedParameters& parameters, const OptimizerMoments& moments,
                                   int completed_steps, int epoch_step_count, int bad_epochs,
                                   double best_validation_loss, const std::string& run_name) {
  TrainingCheckpoint checkpoint;
  checkpoint.parameters = parameters;
  checkpoint.moments = moments;
  checkpoint.completed_steps = completed_steps;
  checkpoint.epoch = epoch_step_count == 0 ? 0 : completed_steps / epoch_step_count;
  checkpoint.bad_epochs = bad_epochs;
  checkpoint.best_validation_loss = best_validation_loss;
  checkpoint.run_name = run_name;
  return checkpoint;
}

void save_latest(const TrainingRunConfig& training, const TrainingCheckpoint& checkpoint) {
  save_training_checkpoint(latest_checkpoint_path(training.checkpoint_directory, training.run_name), checkpoint);
}

bool validation_should_stop(const Gpt2ModelSpec& spec, NamedParameters& parameters, const mx::array& validation_blocks,
                            const TrainingRunConfig& training, int completed_steps, int epoch_step_count,
                            int& bad_epochs, double& best_validation_loss, const OptimizerMoments& moments,
                            std::ostream& output, mx::Device device) {
  const PerplexityMeasurement measurement =
      measure_perplexity(spec, parameters, validation_blocks, training.micro_batch, output, device);
  output << "epoch " << (completed_steps / epoch_step_count) << " val loss "
         << measurement.mean_negative_log_likelihood << " (ppl " << measurement.perplexity << ")\n"
         << std::flush;
  if (measurement.mean_negative_log_likelihood < best_validation_loss) {
    best_validation_loss = measurement.mean_negative_log_likelihood;
    bad_epochs = 0;
    save_training_checkpoint(best_checkpoint_path(training.checkpoint_directory, training.run_name),
                             checkpoint_from(parameters, moments, completed_steps, epoch_step_count, bad_epochs,
                                             best_validation_loss, training.run_name));
    output << "saved best\n" << std::flush;
    return false;
  }
  ++bad_epochs;
  return bad_epochs >= training.early_stop_patience;
}

void restore_resume(const TrainingRunConfig& training, int head_count, NamedParameters& parameters,
                    OptimizerMoments& moments, int& completed_steps, int& bad_epochs, double& best_validation_loss,
                    std::ostream& output) {
  const std::filesystem::path latest = latest_checkpoint_path(training.checkpoint_directory, training.run_name);
  const std::filesystem::path best = best_checkpoint_path(training.checkpoint_directory, training.run_name);
  const std::filesystem::path chosen =
      std::filesystem::is_regular_file(latest) ? latest : std::filesystem::is_regular_file(best) ? best : "";
  if (chosen.empty()) {
    throw std::runtime_error("resume requested but no checkpoint was found for " + training.run_name);
  }
  const TrainingCheckpoint checkpoint = load_training_checkpoint(chosen);
  parameters = checkpoint.parameters;
  moments = checkpoint.moments;
  completed_steps = checkpoint.completed_steps;
  bad_epochs = checkpoint.bad_epochs;
  best_validation_loss = checkpoint.best_validation_loss;
  if (completed_steps > 0) {
    for (const std::string& parameter_name : trainable_parameter_names(parameters, training.cotraining)) {
      if (!moments.by_name.contains(parameter_name)) {
        throw std::invalid_argument("resume checkpoint is missing the Adam moment for '" + parameter_name + "'");
      }
    }
  }
  read_gpt2_architecture(parameters, head_count);
  output << "resumed from " << chosen.filename().string() << " at step " << completed_steps << "\n";
}

OptimizerStepRequest step_request(const Gpt2ModelSpec& spec, const TrainingRunConfig& training, int completed_steps,
                                  int total_steps) {
  LearningRateSchedule schedule;
  schedule.warmup_steps = training.warmup_steps;
  schedule.peak = training.learning_rate_peak;
  schedule.floor = training.learning_rate_floor;
  OptimizerStepRequest request;
  request.spec = spec;
  request.forward_options = training_forward_options(training);
  request.cotraining = training.cotraining;
  request.learning_rate = static_cast<float>(learning_rate_at_step(completed_steps, total_steps, schedule));
  request.weight_decay = static_cast<float>(training.weight_decay);
  request.gradient_clip_norm = static_cast<float>(training.gradient_clip_norm);
  request.adam_step_index = completed_steps + 1;
  return request;
}

}  // namespace

std::string training_micro_detail(int micro_number, int micro_count, int completed_steps, int total_steps, int epoch) {
  return "micro " + std::to_string(micro_number) + "/" + std::to_string(micro_count) + " step " +
         std::to_string(completed_steps) + "/" + std::to_string(total_steps) + " epoch " + std::to_string(epoch);
}

std::string training_step_detail(int completed_steps, int total_steps, int epoch, float mean_loss) {
  std::ostringstream detail;
  detail << std::fixed << std::setprecision(4) << "step " << completed_steps << "/" << total_steps << " epoch "
         << epoch << " loss " << mean_loss;
  return detail.str();
}

OptimizerStepOutcome one_optimizer_step(NamedParameters& parameters, OptimizerMoments& moments,
                                        const std::vector<mx::array>& token_batches,
                                        const OptimizerStepRequest& request, const StepProgress& progress,
                                        mx::StreamOrDevice stream) {
  if (token_batches.empty()) {
    throw std::invalid_argument("an optimizer step needs at least one micro-batch");
  }
  const std::vector<std::string> trainable_names = trainable_parameter_names(parameters, request.cotraining);
  const float accumulation_scale = static_cast<float>(token_batches.size());
  std::vector<mx::array> accumulated_gradients;
  double loss_sum = 0.0;
  for (std::size_t batch_index = 0; batch_index < token_batches.size(); ++batch_index) {
    if (progress.reporter != nullptr && progress.total_steps > 0) {
      const double fraction = static_cast<double>(progress.completed_steps) / static_cast<double>(progress.total_steps);
      progress.reporter->update(fraction, training_micro_detail(static_cast<int>(batch_index) + 1,
                                                                static_cast<int>(token_batches.size()),
                                                                progress.completed_steps, progress.total_steps,
                                                                progress.epoch));
    }
    const MicroBatchDerivative derivative =
        differentiate_micro_batch(parameters, request.spec, request.forward_options, token_batches[batch_index],
                                  trainable_names, stream);
    loss_sum += static_cast<double>(read_loss(derivative.loss)) / static_cast<double>(token_batches.size());
    add_scaled_gradient(accumulated_gradients, derivative.gradients, accumulation_scale, stream);
    mx::eval(accumulated_gradients);
  }
  clip_gradients_by_global_norm(accumulated_gradients, request.gradient_clip_norm, stream);
  apply_adamw(parameters, moments, trainable_names, accumulated_gradients, request, stream);
  return OptimizerStepOutcome{static_cast<float>(loss_sum)};
}

TrainingReport run_training(const ExperimentConfig& experiment, std::ostream& output) {
  const mx::Device device = device_of(experiment);
  mx::set_default_device(device);
  const TrainingRunConfig& training = require_training_run(experiment);
  mx::random::seed(static_cast<std::uint64_t>(training.seed));
  const TokenBlocks blocks = load_token_blocks(require_token_data(experiment).tokens_path);
  ImportedGpt2 imported = load_training_model(experiment, training, device);
  OptimizerMoments moments;
  int completed_steps = 0;
  int bad_epochs = 0;
  double best_validation_loss = std::numeric_limits<double>::infinity();
  if (training.resume) {
    restore_resume(training, imported.architecture.head_count, imported.parameters, moments, completed_steps, bad_epochs,
                   best_validation_loss, output);
    imported.architecture = read_gpt2_architecture(imported.parameters, imported.architecture.head_count);
  }
  const Gpt2ModelSpec spec = training_spec(imported, experiment, training);
  const int epoch_step_count = steps_in_one_epoch(blocks.train.shape(0), training.micro_batch, training.accumulation_steps);
  const int total_steps = epoch_step_count * training.max_epochs;
  output << "train blocks " << blocks.train.shape(0) << " validation blocks " << blocks.validation.shape(0)
         << " steps/epoch " << epoch_step_count << "\n"
         << std::flush;
  ProgressReporter reporter("train", output, true);
  [[maybe_unused]] const TrainingStopSignals stop_signals;
  const auto training_started = std::chrono::steady_clock::now();
  std::string stop_reason = "completed";
  while (completed_steps < total_steps) {
    if (stop_after_this_step.load()) {
      stop_reason = "signal";
      break;
    }
    if (seconds_since(training_started) > training.wall_clock_budget_seconds) {
      stop_reason = "time budget";
      break;
    }
    const int epoch = completed_steps / epoch_step_count;
    const OptimizerStepRequest request = step_request(spec, training, completed_steps, total_steps);
    const OptimizerStepOutcome outcome = one_optimizer_step(
        imported.parameters, moments, batches_for_step(blocks.train, completed_steps, epoch_step_count, training, device),
        request, StepProgress{&reporter, completed_steps, total_steps, epoch}, device);
    ++completed_steps;
    const double fraction = static_cast<double>(completed_steps) / static_cast<double>(total_steps);
    reporter.update(fraction, training_step_detail(completed_steps, total_steps, epoch, outcome.mean_loss));
    const TrainingCheckpoint checkpoint = checkpoint_from(imported.parameters, moments, completed_steps, epoch_step_count,
                                                          bad_epochs, best_validation_loss, training.run_name);
    if (completed_steps % training.save_every_steps == 0) {
      save_latest(training, checkpoint);
    }
    if (completed_steps % training.log_every_steps == 0) {
      const std::ios::fmtflags previous_flags = output.flags();
      const std::streamsize previous_precision = output.precision();
      output << "step " << completed_steps << " epoch " << epoch << " loss " << outcome.mean_loss << " lr "
             << std::scientific << std::setprecision(2) << request.learning_rate << "\n"
             << std::flush;
      output.flags(previous_flags);
      output.precision(previous_precision);
    }
    const bool epoch_finished = completed_steps % epoch_step_count == 0;
    if (epoch_finished && validation_should_stop(spec, imported.parameters, blocks.validation, training, completed_steps,
                                                 epoch_step_count, bad_epochs, best_validation_loss, moments, output,
                                                 device)) {
      stop_reason = "early stop";
      break;
    }
  }
  if (stop_reason == "time budget" && completed_steps % epoch_step_count != 0) {
    validation_should_stop(spec, imported.parameters, blocks.validation, training, completed_steps, epoch_step_count,
                           bad_epochs, best_validation_loss, moments, output, device);
  }
  save_latest(training, checkpoint_from(imported.parameters, moments, completed_steps, epoch_step_count, bad_epochs,
                                        best_validation_loss, training.run_name));
  output << "TRAIN done: " << stop_reason << ", steps " << completed_steps << ", best val loss " << best_validation_loss
         << "\n"
         << std::flush;
  return TrainingReport{completed_steps, best_validation_loss, stop_reason};
}

}  // namespace spectre
