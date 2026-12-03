#include "mixbench/elapsed_time.hpp"

namespace mixbench {

double seconds_since(std::chrono::steady_clock::time_point started) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

}  // namespace mixbench
