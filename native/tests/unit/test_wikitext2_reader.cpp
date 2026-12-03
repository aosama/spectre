#include <gtest/gtest.h>

#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "parquet_test_files.hpp"
#include "scoped_temp_path.hpp"
#include "mixbench/wikitext2_reader.hpp"

namespace support = mixbench::testing;

namespace {

// EXPECT_THROW cannot check the message, and every reader error must name the file.
void expect_error_naming_path(const std::filesystem::path& parquet_path, const std::string& expected_reason) {
  try {
    (void)mixbench::read_wikitext2_rows(parquet_path);
    FAIL() << "expected the reader to reject " << parquet_path;
  } catch (const std::runtime_error& read_error) {
    const std::string message = read_error.what();
    EXPECT_NE(message.find(parquet_path.string()), std::string::npos) << message;
    EXPECT_NE(message.find(expected_reason), std::string::npos) << message;
  }
}

}  // namespace

TEST(WikiText2Reader, should_read_the_text_rows_in_order_across_row_groups) {
  const support::ScopedTempPath parquet_file("mixbench-wikitext2-rows.parquet");
  const std::vector<std::optional<std::string>> rows = {"", " = Title = \n", "", " Body café 🍕 .\n", " tail"};
  support::write_string_parquet(parquet_file.path(), "text", rows, 2);
  const std::vector<std::string> read_rows = mixbench::read_wikitext2_rows(parquet_file.path());
  ASSERT_EQ(read_rows.size(), rows.size());
  for (std::size_t row_index = 0; row_index < rows.size(); ++row_index) {
    EXPECT_EQ(read_rows[row_index], *rows[row_index]) << "row " << row_index;
  }
}

TEST(WikiText2Reader, should_read_a_file_with_no_rows_as_no_rows) {
  const support::ScopedTempPath parquet_file("mixbench-wikitext2-no-rows.parquet");
  support::write_string_parquet(parquet_file.path(), "text", {});
  EXPECT_TRUE(mixbench::read_wikitext2_rows(parquet_file.path()).empty());
}

TEST(WikiText2Reader, should_join_rows_with_newlines_like_the_python_loader) {
  // "\n".join(["", " = A = ", "", " b"]) keeps every empty row's separator and adds no trailing newline.
  EXPECT_EQ(mixbench::join_wikitext2_rows({"", " = A = ", "", " b"}), "\n = A = \n\n b");
  EXPECT_EQ(mixbench::join_wikitext2_rows({"only"}), "only");
}

TEST(WikiText2Reader, should_join_no_rows_and_one_empty_row_into_the_empty_string) {
  EXPECT_EQ(mixbench::join_wikitext2_rows({}), "");
  EXPECT_EQ(mixbench::join_wikitext2_rows({""}), "");
  EXPECT_EQ(mixbench::join_wikitext2_rows({"", ""}), "\n");
}

TEST(WikiText2Reader, should_reject_a_missing_file_naming_the_path) {
  const support::ScopedTempPath missing_file("mixbench-wikitext2-missing.parquet");
  expect_error_naming_path(missing_file.path(), "no such file");
}

TEST(WikiText2Reader, should_reject_a_file_that_is_not_parquet_naming_the_path) {
  const support::ScopedTempPath text_file("mixbench-wikitext2-not-parquet.parquet");
  {
    std::ofstream output(text_file.path());
    output << "this is plain text, not a Parquet file\n";
  }
  expect_error_naming_path(text_file.path(), "cannot read WikiText-2 Parquet file");
}

TEST(WikiText2Reader, should_reject_a_file_without_a_text_column_naming_the_path) {
  const support::ScopedTempPath parquet_file("mixbench-wikitext2-no-text.parquet");
  support::write_string_parquet(parquet_file.path(), "body", {"a"});
  expect_error_naming_path(parquet_file.path(), "no column 'text'");
}

TEST(WikiText2Reader, should_reject_a_text_column_that_is_not_strings) {
  const support::ScopedTempPath parquet_file("mixbench-wikitext2-int-text.parquet");
  support::write_int64_parquet(parquet_file.path(), "text", {1, 2});
  expect_error_naming_path(parquet_file.path(), "not string");
}

TEST(WikiText2Reader, should_reject_a_null_row_naming_its_index) {
  const support::ScopedTempPath parquet_file("mixbench-wikitext2-null.parquet");
  support::write_string_parquet(parquet_file.path(), "text", {"a", std::nullopt, "c"});
  expect_error_naming_path(parquet_file.path(), "row 1 of column 'text' is null");
}
