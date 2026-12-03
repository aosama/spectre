// Lifts a converted Gated DeltaNet (E2) checkpoint into a log-linear Gated DeltaNet (E3) starting
// point, then measures the lifted model's perplexity, which must equal the E2 checkpoint's own: the
// lambda projection starts at lambda = 1, where E3 computes E2.
//
// The config is an evaluation config: eval.mixer must be log_linear_gated_delta and
// eval.checkpoint_path names the E2 checkpoint; the lifted copy is written beside it
// (gated_delta_checkpoint_lift.hpp) and evaluated on eval.split.
#include <iostream>

#include "mixbench/checkpoint.hpp"
#include "mixbench/command_line.hpp"
#include "mixbench/experiment_config.hpp"
#include "mixbench/gpt2_weights.hpp"
#include "mixbench/log_linear_gated_deltanet/gated_delta_checkpoint_lift.hpp"
#include "mixbench/log_linear_gated_deltanet/log_linear_gated_delta_settings.hpp"
#include "mixbench/perplexity.hpp"

namespace {

namespace lift = mixbench::log_linear_gated_deltanet;

// Writes the lifted checkpoint and returns where.
std::filesystem::path write_lifted_checkpoint(const mixbench::ExperimentConfig& experiment) {
  const mixbench::EvaluationConfig& evaluation = mixbench::require_evaluation(experiment);
  if (evaluation.mixer_name != "log_linear_gated_delta" || evaluation.checkpoint_path.empty()) {
    throw std::invalid_argument("the lift needs eval.mixer: log_linear_gated_delta and eval.checkpoint_path naming an E2 checkpoint");
  }
  const auto section = experiment.method_sections.find("log_linear_gated_delta");
  if (section == experiment.method_sections.end()) {
    throw std::invalid_argument("the lift needs a methods.log_linear_gated_delta section");
  }
  const lift::LogLinearGatedDeltaSettings settings = lift::parse_log_linear_gated_delta_method_section(section->second);
  const mixbench::TrainingCheckpoint gated_delta = mixbench::load_training_checkpoint(evaluation.checkpoint_path);
  mixbench::TrainingCheckpoint lifted;
  lifted.parameters = gated_delta.parameters;
  lifted.run_name = gated_delta.run_name + ".log-linear";
  lift::add_level_mix_to_gated_delta_model(
      lifted.parameters,
      mixbench::read_gpt2_architecture(lifted.parameters, mixbench::require_gpt2_source(experiment).head_count),
      settings);
  const std::filesystem::path lifted_path = lift::lifted_checkpoint_path(evaluation.checkpoint_path);
  mixbench::save_training_checkpoint(lifted_path, lifted);
  return lifted_path;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto experiment = mixbench::load_experiment_from_command(argc, argv, std::cerr);
    if (!experiment) {
      return 2;
    }
    const std::filesystem::path lifted_path = write_lifted_checkpoint(*experiment);
    std::cout << "lifted checkpoint " << lifted_path.string() << "\n";
    mixbench::ExperimentConfig lifted_experiment = *experiment;
    lifted_experiment.evaluation->checkpoint_path = lifted_path.string();
    const mixbench::PerplexityMeasurement measurement = mixbench::run_evaluation(lifted_experiment, std::cout);
    std::cout << "perplexity of the lifted model " << measurement.perplexity
              << " (must equal the E2 checkpoint's own perplexity)\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
