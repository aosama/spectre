#include "mixbench/report_file.hpp"

#include <fstream>
#include <stdexcept>

namespace mixbench {

void write_report_file(const std::filesystem::path& file_path, const std::string& report_text) {
  std::ofstream report_stream(file_path, std::ios::binary | std::ios::trunc);
  if (!report_stream) {
    throw std::runtime_error("cannot open " + file_path.string() + " for writing");
  }
  report_stream << report_text;
  // close() flushes, so a full disk surfaces here rather than in a destructor that cannot report it.
  report_stream.close();
  if (!report_stream) {
    throw std::runtime_error("cannot write " + file_path.string());
  }
}

}  // namespace mixbench
