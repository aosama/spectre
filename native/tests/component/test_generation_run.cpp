#include "mixbench/generation_run.hpp"

#include <gtest/gtest.h>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "gpt2_test_vocabulary.hpp"
#include "mlx_test_support.hpp"
#include "scoped_temp_path.hpp"
#include "tiny_generation_files.hpp"

namespace {

using mixbench::testing::DeviceTest;
namespace mx = mlx::core;

// A byte-only vocabulary (no merges) has exactly 256 ids, so a tiny model with a 256-row embedding
// can encode any prompt and every token it writes decodes.
constexpr int kByteVocabularySize = 256;
constexpr int kTinyContextLength = 16;

struct TinyGenerationInputs {
  explicit TinyGenerationInputs(const mx::Device& device) : folder("generation-run") {
    mixbench::testing::TinyGpt2Shape shape;
    shape.vocabulary_size = kByteVocabularySize;
    shape.context_length = kTinyContextLength;
    mixbench::testing::write_tiny_generation_files(shape, 31, device, folder.path() / "weights.safetensors",
                                                   folder.path() / "softmax.safetensors");
    mixbench::testing::write_test_vocabulary_files(mixbench::testing::make_test_vocabulary({}),
                                                   folder.path() / "vocab.json", folder.path() / "merges.txt");
  }

  std::string config_text(const std::string& device_name, const std::string& prompts_line, int max_new_tokens) const {
    const std::string folder_text = folder.path().string();
    return "compute:\n  device: " + device_name + "\ngpt2:\n  head_count: 2\n  weights_path: " + folder_text +
           "/weights.safetensors\ngeneration:\n  vocabulary_path: " + folder_text + "/vocab.json\n  merges_path: " +
           folder_text + "/merges.txt\n  " + prompts_line + "\n  max_new_tokens: " + std::to_string(max_new_tokens) +
           "\n  sampling: {strategy: greedy}\n  output_path: " + folder_text +
           "/report/compare.md\n  models:\n    - {name: Transplanted, mixer: softmax, checkpoint_path: \"\"}\n"
           "    - {name: From checkpoint, mixer: softmax, checkpoint_path: " + folder_text + "/softmax.safetensors}\n";
  }

  mixbench::testing::ScopedTempDirectory folder;
};

std::string device_name_of(const mx::Device& device) {
  return device.type == mx::Device::gpu ? "gpu" : "cpu";
}

std::string read_file(const std::filesystem::path& file_path) {
  std::ifstream file_stream(file_path);
  std::ostringstream file_text;
  file_text << file_stream.rdbuf();
  return file_text.str();
}

std::string quoted_text_of(const std::string& markdown, const std::string& model_heading) {
  const std::size_t quote_start = markdown.find("> ", markdown.find(model_heading));
  return markdown.substr(quote_start, markdown.find("\n\n", quote_start) - quote_start);
}

class GenerationRun : public DeviceTest {};

}  // namespace

TEST_P(GenerationRun, should_write_every_model_s_text_for_every_prompt_to_the_report_and_the_log) {
  const TinyGenerationInputs inputs(GetParam());
  const mixbench::ExperimentConfig experiment = mixbench::parse_experiment_config(
      inputs.config_text(device_name_of(GetParam()), "prompts: [\"ab\", \"xyz\"]", 4));
  std::ostringstream log_output;
  const std::string markdown = mixbench::run_text_generation(experiment, log_output);
  EXPECT_EQ(read_file(inputs.folder.path() / "report" / "compare.md"), markdown) << "the folder is created";
  EXPECT_NE(log_output.str().find("## Prompt 2"), std::string::npos) << "the Markdown is also printed";
  EXPECT_NE(log_output.str().find("[heartbeat] generate"), std::string::npos) << "a progress line is printed";
  EXPECT_NE(markdown.find("### Transplanted"), std::string::npos);
  EXPECT_NE(markdown.find("**From checkpoint**: mixer `softmax`, checkpoint"), std::string::npos);
  EXPECT_EQ(quoted_text_of(markdown, "### Transplanted"), quoted_text_of(markdown, "### From checkpoint"))
      << "a checkpoint of the transplanted weights must write the same text";
}

TEST_P(GenerationRun, should_note_a_prompt_that_ran_into_the_context_limit) {
  const TinyGenerationInputs inputs(GetParam());
  const mixbench::ExperimentConfig experiment = mixbench::parse_experiment_config(
      inputs.config_text(device_name_of(GetParam()), "prompts: [\"fourteen chars\"]", 10));
  std::ostringstream log_output;
  const std::string markdown = mixbench::run_text_generation(experiment, log_output);
  EXPECT_NE(markdown.find("*Stopped at the context limit after 2 new tokens.*"), std::string::npos)
      << "16 positions minus a 14-byte prompt";
}

TEST_P(GenerationRun, should_fail_before_generating_when_the_vocabulary_is_missing) {
  const TinyGenerationInputs inputs(GetParam());
  std::filesystem::remove(inputs.folder.path() / "vocab.json");
  const mixbench::ExperimentConfig experiment = mixbench::parse_experiment_config(
      inputs.config_text(device_name_of(GetParam()), "prompts: [\"ab\"]", 2));
  std::ostringstream log_output;
  EXPECT_THROW(mixbench::run_text_generation(experiment, log_output), std::runtime_error);
  EXPECT_FALSE(std::filesystem::exists(inputs.folder.path() / "report" / "compare.md"));
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(GenerationRun);
