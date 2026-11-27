#pragma once

#include <filesystem>
#include <string>

namespace spectre::testing {

// A path in the system temp directory that is removed on scope exit, so a failing
// assertion cannot leave test files behind.
class ScopedTempPath {
 public:
  explicit ScopedTempPath(const std::string& file_name)
      : path_(std::filesystem::temp_directory_path() / file_name) {
    std::filesystem::remove(path_);
  }
  ~ScopedTempPath() { std::filesystem::remove(path_); }
  ScopedTempPath(const ScopedTempPath&) = delete;
  ScopedTempPath& operator=(const ScopedTempPath&) = delete;
  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

}  // namespace spectre::testing
