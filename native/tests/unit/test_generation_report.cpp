#include "mixbench/generation_report.hpp"

#include <gtest/gtest.h>

#include <string>

namespace {

mixbench::ModelContinuation continuation_of(const std::string& model_name, const std::string& continuation_text) {
  mixbench::ModelContinuation continuation;
  continuation.model_name = model_name;
  continuation.continuation_text = continuation_text;
  continuation.generated_token_count = 3;
  return continuation;
}

mixbench::GenerationReport two_model_report() {
  mixbench::GenerationReport report;
  report.setup_lines = {"Sampling: greedy", "Device: cpu"};
  report.prompt_comparisons.push_back(
      {"The cat", {continuation_of("Original", " sat on the mat."), continuation_of("Window", " was a dog.")}});
  report.prompt_comparisons.push_back({"Once upon", {continuation_of("Original", " a time"), continuation_of("Window", "")}});
  return report;
}

}  // namespace

TEST(GenerationReport, should_list_prompts_then_models_in_config_order_with_the_prompt_in_bold) {
  const std::string markdown = mixbench::generation_markdown(two_model_report());
  EXPECT_NE(markdown.find("- Sampling: greedy\n- Device: cpu\n"), std::string::npos);
  const std::size_t first_prompt = markdown.find("## Prompt 1");
  const std::size_t second_prompt = markdown.find("## Prompt 2");
  ASSERT_NE(first_prompt, std::string::npos);
  ASSERT_NE(second_prompt, std::string::npos);
  EXPECT_LT(first_prompt, second_prompt);
  const std::size_t original_section = markdown.find("### Original", first_prompt);
  const std::size_t window_section = markdown.find("### Window", first_prompt);
  EXPECT_LT(original_section, window_section);
  EXPECT_NE(markdown.find("> **The cat** sat on the mat.\n"), std::string::npos);
}

TEST(GenerationReport, should_show_the_prompt_alone_when_a_model_wrote_nothing) {
  const std::string markdown = mixbench::generation_markdown(two_model_report());
  EXPECT_NE(markdown.find("### Window\n\n> **Once upon**\n"), std::string::npos);
}

TEST(GenerationReport, should_note_a_continuation_cut_by_the_context_limit_only) {
  mixbench::GenerationReport report = two_model_report();
  EXPECT_EQ(mixbench::generation_markdown(report).find("context limit"), std::string::npos);
  report.prompt_comparisons[0].continuations[1].stopped_at_context_limit = true;
  EXPECT_NE(mixbench::generation_markdown(report).find("*Stopped at the context limit after 3 new tokens.*"),
            std::string::npos);
}

TEST(GenerationReport, should_keep_bold_markers_off_the_prompt_s_outer_spaces) {
  mixbench::GenerationReport report;
  report.prompt_comparisons.push_back({" The cat ", {continuation_of("Original", "sat")}});
  EXPECT_NE(mixbench::generation_markdown(report).find(">  **The cat** sat\n"), std::string::npos);
}

TEST(GenerationReport, should_quote_line_breaks_and_paragraphs_as_the_model_wrote_them) {
  mixbench::GenerationReport report;
  report.prompt_comparisons.push_back({"List:", {continuation_of("Original", "\napples\npears\n\nDone")}});
  EXPECT_NE(mixbench::generation_markdown(report).find("> **List:**\\\n> apples\\\n> pears\n>\n> Done\n"),
            std::string::npos);
}

TEST(GenerationReport, should_write_a_run_of_empty_lines_as_one_paragraph_break) {
  mixbench::GenerationReport report;
  report.prompt_comparisons.push_back({"A", {continuation_of("Original", " b\n\n\n\n\nc")}});
  EXPECT_NE(mixbench::generation_markdown(report).find("> **A** b\n>\n> c\n"), std::string::npos);
}

TEST(GenerationReport, should_escape_markdown_the_model_wrote_and_leave_prose_alone) {
  EXPECT_EQ(mixbench::escape_markdown_text("<|endoftext|>"), "\\<\\|endoftext\\|\\>");
  EXPECT_EQ(mixbench::escape_markdown_text("a *bold* _claim_"), "a \\*bold\\* \\_claim\\_");
  EXPECT_EQ(mixbench::escape_markdown_text("It's fine. (Really, \"yes\")!"), "It's fine. (Really, \"yes\")!");
  EXPECT_EQ(mixbench::escape_markdown_text(""), "");
}

TEST(GenerationReport, should_escape_list_and_heading_markers_only_at_a_line_start) {
  EXPECT_EQ(mixbench::escape_markdown_text("- one\n12. two\n# three\nwell-known 3.5"),
            "\\- one\n12\\. two\n\\# three\nwell-known 3.5");
  EXPECT_EQ(mixbench::escape_markdown_text("1990"), "1990") << "digits without a marker are not a list";
}

TEST(GenerationReport, should_describe_sampling_and_models_for_the_setup_list) {
  mixbench::SamplingConfig top_k;
  top_k.strategy = mixbench::SamplingStrategy::TopK;
  top_k.top_k = 40;
  top_k.temperature = 0.8;
  EXPECT_EQ(mixbench::sampling_description(mixbench::SamplingConfig{}, 60, 1),
            "greedy (always the most likely next token), at most 60 new tokens");
  EXPECT_EQ(mixbench::sampling_description(top_k, 20, 3), "top-k (k = 40, temperature 0.8, seed 3), at most 20 new tokens");
  mixbench::GenerationModelConfig model_config;
  model_config.mixer_name = "hedgehog";
  EXPECT_EQ(mixbench::model_description(model_config), "mixer `hedgehog`, GPT-2 weights transplanted, no training");
  model_config.checkpoint_path = "checkpoints/e1.safetensors";
  EXPECT_EQ(mixbench::model_description(model_config), "mixer `hedgehog`, checkpoint `checkpoints/e1.safetensors`");
}
