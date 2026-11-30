#pragma once

#include <filesystem>
#include <string>

namespace mixbench::testing {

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

// A fresh directory in the system temp directory, removed with everything in it
// on scope exit. Training writes several files (weights, tokens, checkpoints),
// so a single-file guard is not enough.
class ScopedTempDirectory {
 public:
  explicit ScopedTempDirectory(const std::string& directory_name)
      : path_(std::filesystem::temp_directory_path() / directory_name) {
    std::filesystem::remove_all(path_);
    std::filesystem::create_directories(path_);
  }
  ~ScopedTempDirectory() { std::filesystem::remove_all(path_); }
  ScopedTempDirectory(const ScopedTempDirectory&) = delete;
  ScopedTempDirectory& operator=(const ScopedTempDirectory&) = delete;
  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

}  // namespace mixbench::testing
