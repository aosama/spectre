// GPU kernel profile of one SPECTRE mixer layer, run through the MLX
// performance profiler. The question (Issue #5, T4.3 follow-up): which kernels
// dominate the SPECTRE path on the GPU?
//
// The harness is orchestration only. It wraps the SPECTRE layer's forward pass
// in the profiler's GraphFactory seam (a fresh, unevaluated graph per pass),
// measures it with the profiler's four passes, writes a Spark-style HTML report
// plus its measurement JSON, then prints the kernels that consumed the most GPU
// compute. The graph is built the way the scaling bench builds every method:
// random GPT-2-shaped softmax-attention tensors for one block, handed to the
// mixer's own transplant_block, so SPECTRE runs its real kernels.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

// The profiler exposes its measurement API through headers that live in its own
// source tree (the same headers its demo and tools include by bare name). The
// standalone tool project adds that tree to the include path.
#include "graph_factory.h"
#include "json_writer.h"
#include "measurement_document.h"
#include "measurement_file.h"
#include "measurement_session.h"
#include "report_inputs.h"
#include "report_writer.h"
#include "timeline_console.h"

#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/mixer_registry.hpp"
#include "mixbench/method_sections.hpp"
#include "mixbench/named_parameters.hpp"
#include "mixbench/token_mixer.hpp"

namespace mx = mlx::core;

// The profiler's per-node timeline entry, referenced by bare name below.
using mlx_perf::NodeTimeline;

namespace mixbench {
namespace {

// One SPECTRE block's forward pass, rebuilt unevaluated on every call. The
// profiler asks the factory once per measurement pass (a dozen or more), and
// each ask must be a brand-new graph: evaluation materializes and detaches the
// nodes, so a reused graph would be empty on the second pass.
class SpectreForwardGraphFactory : public mlx_perf::GraphFactory {
 public:
  SpectreForwardGraphFactory(std::shared_ptr<const TokenMixer> mixer, Gpt2Architecture architecture,
                             NamedParameters parameters, mx::array input, mx::StreamOrDevice stream)
      : mixer_(std::move(mixer)),
        architecture_(std::move(architecture)),
        parameters_(std::move(parameters)),
        input_(std::move(input)),
        stream_(std::move(stream)) {}

  std::vector<mx::array> build_fresh_graph() const override {
    return {mixer_->mix(parameters_, kLayerIndex, architecture_, input_, Gpt2ForwardOptions{}, stream_)};
  }

 private:
  static constexpr int kLayerIndex = 0;
  std::shared_ptr<const TokenMixer> mixer_;
  Gpt2Architecture architecture_;
  NamedParameters parameters_;
  mx::array input_;
  mx::StreamOrDevice stream_;
};

// Parsed command line. Every field has a sensible default, so the app runs with
// no arguments against a modest SPECTRE block.
struct GpuProfileArguments {
  std::string output_directory = "runs/gpu_profile";
  std::string variant_name = "spectre";
  std::string report_title = "SPECTRE forward — GPU kernel profile";
  int sequence_length = 2048;
  int n_fft = 1024;
  int head_count = 12;
  int d_model = 768;
  int layer_count = 1;
};

void print_usage(const char* program) {
  std::cerr << "Usage: " << program << " [options]\n"
            << "  --output-dir DIR        where the report is written (default runs/gpu_profile)\n"
            << "  --variant-name NAME      label in the report (default spectre)\n"
            << "  --sequence-length N      tokens in the block (default 2048)\n"
            << "  --n-fft F                spectral window, a power of two (default 1024)\n"
            << "  --head-count H           attention heads (default 12)\n"
            << "  --d-model D              hidden width (default 768)\n"
            << "  --layers L               SPECTRE layers stacked in the graph (default 1)\n";
}

void fail_on_missing_value(const char* program, const std::string& flag) {
  std::cerr << "missing value for " << flag << '\n';
  print_usage(program);
  std::exit(2);
}

GpuProfileArguments parse_arguments(int argc, char** argv) {
  GpuProfileArguments args;
  for (int index = 1; index < argc; ++index) {
    const std::string flag = argv[index];
    const auto next = [&](const std::string& which) -> std::string {
      if (index + 1 >= argc) {
        fail_on_missing_value(argv[0], which);
      }
      return argv[++index];
    };
    if (flag == "--output-dir") {
      args.output_directory = next(flag);
    } else if (flag == "--variant-name") {
      args.variant_name = next(flag);
    } else if (flag == "--sequence-length") {
      args.sequence_length = std::stoi(next(flag));
    } else if (flag == "--n-fft") {
      args.n_fft = std::stoi(next(flag));
    } else if (flag == "--head-count") {
      args.head_count = std::stoi(next(flag));
    } else if (flag == "--d-model") {
      args.d_model = std::stoi(next(flag));
    } else if (flag == "--layers") {
      args.layer_count = std::stoi(next(flag));
    } else if (flag == "--help" || flag == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    } else {
      std::cerr << "unknown option " << flag << '\n';
      print_usage(argv[0]);
      std::exit(2);
    }
  }
  return args;
}

// YAML text of the SPECTRE method section: the same settings the scaling bench
// passes as `methods.spectre`. n_fft is fixed here (the profile is one fixed
// block, not a length sweep), so the spectral kernels are the same size as the
// window being transformed.
std::string spectre_settings_yaml(const GpuProfileArguments& args) {
  std::ostringstream yaml;
  yaml << "d_model: " << args.d_model << '\n'
       << "head_count: " << args.head_count << '\n'
       << "n_fft: " << args.n_fft << '\n'
       << "gate_hidden_width: 64\n"
       << "causal_chunk_count: 4\n"
       << "gate_pooling: causal_prefix_mean\n";
  return yaml.str();
}

// Random GPT-2-shaped tensors for one block, then the mixer's own warm start,
// so every mixer is measured the way it is trained (see scaling_benchmark.cpp).
NamedParameters measured_layer_parameters(const TokenMixer& mixer, const Gpt2Architecture& architecture,
                                          mx::StreamOrDevice stream) {
  const int d_model = architecture.d_model;
  const float projection_scale = 1.0f / static_cast<float>(d_model);
  NamedParameters parameters;
  parameters.emplace(block_parameter_name(0, "mixer.qkv_weight"),
                     mx::multiply(mx::random::normal({d_model, 3 * d_model}, mx::float32, 0.0f, 1.0f,
                                                     mx::random::key(1u), stream),
                                  mx::array(projection_scale), stream));
  parameters.emplace(block_parameter_name(0, "mixer.qkv_bias"), mx::zeros({3 * d_model}, mx::float32, stream));
  parameters.emplace(block_parameter_name(0, "mixer.output_weight"),
                     mx::multiply(mx::random::normal({d_model, d_model}, mx::float32, 0.0f, 1.0f,
                                                     mx::random::key(2u), stream),
                                  mx::array(projection_scale), stream));
  parameters.emplace(block_parameter_name(0, "mixer.output_bias"), mx::zeros({d_model}, mx::float32, stream));
  mixer.transplant_block(parameters, 0, architecture, stream);
  return parameters;
}

// The heaviest kernel first, so the caller can take the top k. A node is any
// primitive in the timeline; its compute slice is the profiler's GPU-measured
// executor time for that one command buffer.
double node_compute_microseconds(const NodeTimeline& node) { return node.breakdown.compute_microseconds; }

// The kernels that ate the most GPU time, top first. The profiler times each
// MLX primitive individually, so a "kernel" is one primitive (MatMul, irfft,
// the custom spectral gate, …); the heaviest ones are the SPECTRE path's hot
// spots. Prints the top k plus the total measured GPU compute.
void print_top_kernels(const mlx_perf::VariantMeasurement& measurement, int top_k) {
  std::vector<NodeTimeline> ranked = measurement.gpu_timeline.nodes;
  std::sort(ranked.begin(), ranked.end(),
            [](const NodeTimeline& a, const NodeTimeline& b) {
              return node_compute_microseconds(a) > node_compute_microseconds(b);
            });

  const double total_gpu_us = measurement.gpu_timeline.measured_gpu_compute_microseconds;
  const int shown = std::min(top_k, static_cast<int>(ranked.size()));
  std::cout << "\nTop " << shown << " kernels by GPU compute:\n";
  for (int rank = 0; rank < shown; ++rank) {
    const NodeTimeline& node = ranked[rank];
    const mlx_perf::GraphNode* graph_node = node.node;
    const double compute = node_compute_microseconds(node);
    const double share = total_gpu_us > 0.0 ? 100.0 * compute / total_gpu_us : 0.0;
    std::cout << "  #" << rank << "  " << (graph_node ? graph_node->kernel_name : "(leaf)") << "  "
              << (graph_node ? graph_node->op_name : "-") << "  " << compute << " us  " << share << "%\n";
  }
  std::cout << "\nTotal measured GPU compute: " << total_gpu_us << " us over "
            << measurement.gpu_timeline.gpu_measured_node_count << " nodes.\n";
}

// Write the measurement JSON and the self-contained HTML+DOT report, reporting
// the paths actually written (empty when the directory could not be created).
void write_reports(const mlx_perf::VariantMeasurement& measurement, const GpuProfileArguments& args) {
  const std::filesystem::path output_path(args.output_directory);
  std::error_code make_directory_error;
  std::filesystem::create_directories(output_path, make_directory_error);
  if (make_directory_error) {
    std::cerr << "cannot create output directory " << output_path << ": " << make_directory_error.message() << '\n';
    return;
  }

  const std::string file_base = args.variant_name;
  const std::string measurement_json = mlx_perf::write_json(mlx_perf::build_measurement_document(measurement));
  mlx_perf::write_measurement_file(measurement, output_path.string(), file_base);

  // ReportInputs holds references into `measurement`, so it is built as an
  // aggregate right here rather than default-constructed and assigned.
  mlx_perf::ReportInputs report_inputs{
      .report_title = args.report_title,
      .timeline_graph = measurement.timeline_graph,
      .gpu_timeline = measurement.gpu_timeline,
      .serial_telemetry = measurement.serial_telemetry,
      .job_totals = measurement.job_totals,
      .machine_ceilings = measurement.machine_ceilings};
  const mlx_perf::ReportPaths report_paths =
      mlx_perf::write_report(report_inputs, measurement_json, output_path.string(), file_base);

  std::cout << "report: " << output_path.string() << '/' << file_base << ".json\n";
  if (report_paths.is_written) {
    std::cout << "report: " << report_paths.html_path << '\n';
  }
}

// One GPU stream is enough for the single-stream SPECTRE forward; the map the
// profiler needs keys that stream by its index.
std::unordered_map<int, mx::Stream> single_gpu_stream_map() {
  const mx::Stream gpu_stream = mx::default_stream(mx::default_device());
  return {{gpu_stream.index, gpu_stream}};
}

}  // namespace

// Entry point, kept out of main() so it can be unit-tested like the other apps.
int run_gpu_profile(int argc, char** argv) {
  const GpuProfileArguments args = parse_arguments(argc, argv);

  // Build one SPECTRE block: the mixer from its YAML settings, random GPT-2-shaped
  // parameters, and the materialized input the forward runs over.
  const MethodSections method_sections{{"spectre", spectre_settings_yaml(args)}};
  const std::shared_ptr<const TokenMixer> mixer = make_token_mixer("spectre", method_sections);
  const mx::Stream stream = mx::default_stream(mx::default_device());

  const Gpt2Architecture architecture{50257,          /*vocabulary_size*/
                                      args.sequence_length, /*context_length*/
                                      args.d_model,         /*d_model*/
                                      args.layer_count,     /*layer_count*/
                                      args.head_count,      /*head_count*/
                                      4 * args.d_model};    /*mlp_width*/
  const NamedParameters parameters = measured_layer_parameters(*mixer, architecture, stream);

  // A single materialized input the forward runs over; the factory rebuilds the
  // graph from it on every measurement pass.
  const mx::Shape hidden_shape{1, args.sequence_length, args.d_model};
  mx::array hidden =
      mx::multiply(mx::random::normal(hidden_shape, mx::float32, 0.0f, 1.0f, mx::random::key(3u), stream),
                   mx::array(1.0f), stream);
  mx::eval(hidden);

  SpectreForwardGraphFactory factory(mixer, architecture, std::move(parameters), std::move(hidden), stream);
  const std::unordered_map<int, mx::Stream> stream_map = single_gpu_stream_map();

  std::cout << "measuring " << args.variant_name << " (n=" << args.sequence_length << ", n_fft=" << args.n_fft
            << ", layers=" << args.layer_count << ") on " << stream.device.type << " ...\n";
  const mlx_perf::VariantMeasurement measurement = mlx_perf::measure_variant(args.variant_name, factory, stream_map);

  std::cout << "\n";
  mlx_perf::print_job_summary(measurement.job_totals, measurement.gpu_timeline);
  mlx_perf::print_node_table(measurement.gpu_timeline);

  write_reports(measurement, args);
  print_top_kernels(measurement, /*top_k*/ 15);
  return 0;
}

}  // namespace mixbench

int main(int argc, char** argv) {
  try {
    return mixbench::run_gpu_profile(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
