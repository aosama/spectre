#pragma once

#include <memory>
#include <ostream>
#include <string>

namespace spectre {

// Clock seam so tests can move time without sleeping. Production uses the steady clock.
class ProgressClock {
 public:
  virtual ~ProgressClock() = default;
  virtual double seconds() const = 0;
};

// Prints percent complete, elapsed time and ETA at least every five seconds
// (Issue #5). The caller supplies the detail. Training passes a loss only
// after a full accumulated batch, never a partial micro-batch sum (trap 15).
class ProgressReporter {
 public:
  // `run_thread` prints even while the caller is blocked inside one long step.
  // Tests pass false and drive time through the clock.
  ProgressReporter(std::string job_name, std::ostream& output, bool run_thread = true);
  ProgressReporter(std::string job_name, std::ostream& output, const ProgressClock& clock, bool run_thread = false);
  ~ProgressReporter();

  ProgressReporter(const ProgressReporter&) = delete;
  ProgressReporter& operator=(const ProgressReporter&) = delete;

  void update(double fraction_complete, const std::string& detail);

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace spectre
