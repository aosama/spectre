#pragma once

#include <chrono>

namespace mixbench {

// Seconds of steady (monotonic) time since `started`. The trainer and the
// distillation runner measure wall-clock budgets and step times with it; the
// steady clock never jumps when the system clock is adjusted mid-run.
double seconds_since(std::chrono::steady_clock::time_point started);

}  // namespace mixbench
