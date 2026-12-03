#include "mixbench/generation_report.hpp"

#include <cctype>
#include <sstream>

namespace mixbench {

namespace {

// Characters that act anywhere in a line. Apostrophes, quotes, full stops and the rest of ordinary
// prose punctuation are left alone, so the raw file stays readable in an editor too.
constexpr std::string_view kInlineMarkdownCharacters = "\\`*_[]<>|~#";

bool is_ascii_digit(char text_character) {
  return std::isdigit(static_cast<unsigned char>(text_character)) != 0;
}

// A line that starts with "-", "+", "=" or "12." / "12)" would become a list item or a heading
// underline, so its marker is escaped; elsewhere those characters are plain text.
std::string escape_line_start(std::string_view line_text) {
  if (!line_text.empty() && (line_text.front() == '-' || line_text.front() == '+' || line_text.front() == '=')) {
    return "\\" + std::string(line_text);
  }
  std::size_t digit_count = 0;
  while (digit_count < line_text.size() && is_ascii_digit(line_text[digit_count])) {
    ++digit_count;
  }
  const bool is_ordered_list_marker = digit_count > 0 && digit_count < line_text.size() &&
                                      (line_text[digit_count] == '.' || line_text[digit_count] == ')');
  if (is_ordered_list_marker) {
    return std::string(line_text.substr(0, digit_count)) + "\\" + std::string(line_text.substr(digit_count));
  }
  return std::string(line_text);
}

std::vector<std::string> split_lines(std::string_view text) {
  std::vector<std::string> lines;
  std::size_t line_start = 0;
  for (std::size_t newline_offset = text.find('\n'); newline_offset != std::string_view::npos;
       newline_offset = text.find('\n', line_start)) {
    lines.emplace_back(text.substr(line_start, newline_offset - line_start));
    line_start = newline_offset + 1;
  }
  lines.emplace_back(text.substr(line_start));
  return lines;
}

// "**prompt**", with any leading or trailing spaces kept outside the markers: CommonMark does not
// close emphasis on a delimiter next to whitespace.
std::string bold_prompt(const std::string& escaped_prompt) {
  const std::size_t first_visible = escaped_prompt.find_first_not_of(' ');
  if (first_visible == std::string::npos) {
    return escaped_prompt;
  }
  const std::size_t last_visible = escaped_prompt.find_last_not_of(' ');
  return escaped_prompt.substr(0, first_visible) + "**" +
         escaped_prompt.substr(first_visible, last_visible - first_visible + 1) + "**" +
         escaped_prompt.substr(last_visible + 1);
}

// Each text line becomes a quote line. A line followed by another non-empty line ends in "\", a
// CommonMark hard break, so the model's single newlines (a list it wrote) stay visible; an empty line
// stays a paragraph break. A run of empty lines (a weak model can emit dozens) is written once: it
// renders as one paragraph break either way, and the raw file stays readable.
std::string quote_block(std::string_view quoted_markdown) {
  const std::vector<std::string> lines = split_lines(quoted_markdown);
  std::string quoted_text;
  for (std::size_t line_index = 0; line_index < lines.size(); ++line_index) {
    if (line_index > 0 && lines[line_index].empty() && lines[line_index - 1].empty()) {
      continue;
    }
    quoted_text += lines[line_index].empty() ? ">" : "> " + lines[line_index];
    const bool is_followed_by_text = line_index + 1 < lines.size() && !lines[line_index].empty() &&
                                     !lines[line_index + 1].empty();
    quoted_text += is_followed_by_text ? "\\\n" : "\n";
  }
  return quoted_text;
}

// A multi-line prompt is left unbolded: emphasis cannot run across the paragraph breaks it may hold.
std::string continuation_markdown(const std::string& prompt_text, const ModelContinuation& continuation) {
  const std::string escaped_prompt = escape_markdown_text(prompt_text);
  const bool is_single_line_prompt = prompt_text.find('\n') == std::string::npos;
  std::string section_text = "### " + escape_markdown_text(continuation.model_name) + "\n\n";
  section_text += quote_block((is_single_line_prompt ? bold_prompt(escaped_prompt) : escaped_prompt) +
                              escape_markdown_text(continuation.continuation_text));
  if (continuation.stopped_at_context_limit) {
    section_text += "\n*Stopped at the context limit after " + std::to_string(continuation.generated_token_count) +
                    " new tokens.*\n";
  }
  return section_text + "\n";
}

}  // namespace

std::string escape_markdown_text(std::string_view display_text) {
  const std::vector<std::string> lines = split_lines(display_text);
  std::string escaped_text;
  for (std::size_t line_index = 0; line_index < lines.size(); ++line_index) {
    if (line_index > 0) {
      escaped_text += '\n';
    }
    std::string inline_escaped;
    for (const char text_character : lines[line_index]) {
      if (kInlineMarkdownCharacters.find(text_character) != std::string_view::npos) {
        inline_escaped += '\\';
      }
      inline_escaped += text_character;
    }
    escaped_text += escape_line_start(inline_escaped);
  }
  return escaped_text;
}

std::string generation_markdown(const GenerationReport& report) {
  std::string markdown = "# Text generation comparison\n\n## Setup\n\n";
  for (const std::string& setup_line : report.setup_lines) {
    markdown += "- " + setup_line + "\n";
  }
  for (std::size_t prompt_index = 0; prompt_index < report.prompt_comparisons.size(); ++prompt_index) {
    const PromptComparison& comparison = report.prompt_comparisons[prompt_index];
    markdown += "\n## Prompt " + std::to_string(prompt_index + 1) + "\n\n";
    for (const ModelContinuation& continuation : comparison.continuations) {
      markdown += continuation_markdown(comparison.prompt_text, continuation);
    }
  }
  return markdown;
}

std::string sampling_description(const SamplingConfig& sampling, int max_new_tokens, int seed) {
  std::ostringstream description;
  if (sampling.strategy == SamplingStrategy::Greedy) {
    description << "greedy (always the most likely next token)";
  } else {
    description << "top-k (k = " << sampling.top_k << ", temperature " << sampling.temperature << ", seed " << seed
                << ")";
  }
  description << ", at most " << max_new_tokens << " new tokens";
  return description.str();
}

std::string model_description(const GenerationModelConfig& model_config) {
  const std::string mixer_text = "mixer `" + model_config.mixer_name + "`";
  if (model_config.checkpoint_path.empty()) {
    return mixer_text + ", GPT-2 weights transplanted, no training";
  }
  return mixer_text + ", checkpoint `" + model_config.checkpoint_path + "`";
}

}  // namespace mixbench
