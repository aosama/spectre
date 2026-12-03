#pragma once

#include <filesystem>
#include <string>

namespace mixbench {

// Writes a report (CSV or Markdown) to `file_path`, replacing it. Throws std::runtime_error naming the
// path when the file cannot be opened or written: a report that silently failed to land would look
// like a run that produced nothing, or leave a stale file from an earlier run in its place.
void write_report_file(const std::filesystem::path& file_path, const std::string& report_text);

}  // namespace mixbench
