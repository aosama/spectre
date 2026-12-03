#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/gpt2_tokenizer.hpp"

namespace {

// Ids recorded once from Hugging Face's fast GPT-2 tokenizer (see the fixture's
// header). After Python is retired (T6.1) this file is the record of what it did.
struct RecordedCase {
  std::string case_name;
  std::string utf8_text;
  std::vector<std::int32_t> token_ids;
};

std::string decode_hex(const std::string& hex_text) {
  std::string decoded_bytes;
  for (std::size_t digit_offset = 0; digit_offset + 1 < hex_text.size(); digit_offset += 2) {
    decoded_bytes.push_back(static_cast<char>(std::stoi(hex_text.substr(digit_offset, 2), nullptr, 16)));
  }
  return decoded_bytes;
}

RecordedCase parse_case_line(const std::string& case_line) {
  RecordedCase recorded_case;
  std::istringstream fields(case_line);
  std::string hex_text;
  std::string token_text;
  std::getline(fields, recorded_case.case_name, '\t');
  std::getline(fields, hex_text, '\t');
  std::getline(fields, token_text);
  recorded_case.utf8_text = decode_hex(hex_text);
  std::istringstream token_stream(token_text);
  std::int32_t token_id = 0;
  while (token_stream >> token_id) {
    recorded_case.token_ids.push_back(token_id);
  }
  return recorded_case;
}

std::vector<RecordedCase> load_recorded_cases() {
  const std::filesystem::path fixture_path = std::filesystem::path(MIXBENCH_FIXTURE_DIR) / "gpt2_tokenizer_cases.tsv";
  std::ifstream fixture(fixture_path);
  if (!fixture) {
    throw std::runtime_error("cannot open " + fixture_path.string());
  }
  std::vector<RecordedCase> recorded_cases;
  std::string case_line;
  while (std::getline(fixture, case_line)) {
    if (!case_line.empty() && case_line.front() != '#') {
      recorded_cases.push_back(parse_case_line(case_line));
    }
  }
  return recorded_cases;
}

std::filesystem::path tokenizer_folder() {
  return std::filesystem::path(MIXBENCH_REPOSITORY_ROOT) / "weights" / "gpt2-tokenizer";
}

}  // namespace

// The real 50,257-entry vocabulary is not committed (it is over the repo's
// file-size limit), so a clone without the weights/gpt2-tokenizer symlink skips
// this test instead of failing; native/README.md shows how to create it.
TEST(Gpt2TokenizerFixture, should_reproduce_the_recorded_python_token_ids) {
  const std::filesystem::path vocabulary_path = tokenizer_folder() / "vocab.json";
  const std::filesystem::path merges_path = tokenizer_folder() / "merges.txt";
  if (!std::filesystem::exists(vocabulary_path) || !std::filesystem::exists(merges_path)) {
    GTEST_SKIP() << "GPT-2 tokenizer files not found under " << tokenizer_folder()
                 << "; see native/README.md, WikiText-2 tokenization";
  }
  mixbench::Gpt2Tokenizer tokenizer = mixbench::Gpt2Tokenizer::from_files(vocabulary_path, merges_path);
  EXPECT_EQ(tokenizer.vocabulary_size(), 50257u);
  const std::vector<RecordedCase> recorded_cases = load_recorded_cases();
  ASSERT_GE(recorded_cases.size(), 20u);
  for (const RecordedCase& recorded_case : recorded_cases) {
    EXPECT_EQ(tokenizer.encode(recorded_case.utf8_text), recorded_case.token_ids) << recorded_case.case_name;
  }
}
