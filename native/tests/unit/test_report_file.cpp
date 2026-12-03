#include "mixbench/report_file.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "scoped_temp_path.hpp"

namespace support = mixbench::testing;

namespace {

std::string file_text(const std::filesystem::path& file_path) {
  std::ifstream file_stream(file_path, std::ios::binary);
  std::ostringstream text;
  text << file_stream.rdbuf();
  return text.str();
}

}  // namespace

TEST(ReportFile, should_write_the_text_and_replace_an_earlier_report) {
  const support::ScopedTempDirectory report_directory("mixbench_report_file_write");
  const std::filesystem::path report_path = report_directory.path() / "mqar.csv";
  mixbench::write_report_file(report_path, "pair_count,accuracy\n16,0.9\n");
  mixbench::write_report_file(report_path, "pair_count,accuracy\n");
  EXPECT_EQ(file_text(report_path), "pair_count,accuracy\n") << "a shorter report must not keep the old tail";
}

TEST(ReportFile, should_write_an_empty_report_as_an_empty_file) {
  const support::ScopedTempDirectory report_directory("mixbench_report_file_empty");
  const std::filesystem::path report_path = report_directory.path() / "probes.md";
  mixbench::write_report_file(report_path, "");
  EXPECT_TRUE(std::filesystem::is_regular_file(report_path));
  EXPECT_EQ(std::filesystem::file_size(report_path), 0u);
}

// Before, the probe suite wrote through a temporary std::ofstream and ignored a
// failed open, so a missing directory produced no report and no error.
TEST(ReportFile, should_throw_naming_the_path_when_the_file_cannot_be_opened) {
  const support::ScopedTempDirectory report_directory("mixbench_report_file_missing");
  const std::filesystem::path unreachable = report_directory.path() / "no_such_directory" / "probes.md";
  try {
    mixbench::write_report_file(unreachable, "# Probes\n");
    FAIL() << "writing into a missing directory must throw";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("no_such_directory"), std::string::npos) << error.what();
  }
  EXPECT_THROW(mixbench::write_report_file(report_directory.path(), "# Probes\n"), std::runtime_error)
      << "a directory is not a writable file";
}
