#pragma once

#include <memory>
#include <ostream>
#include <string>

namespace mixbench {

// Clock seam so tests can move time without sleeping. Production uses the steady clock.
class ProgressClock {
 public:
  virtual ~ProgressClock() = default;
  virtual double seconds() const = 0;
};

// Prints percent complete, elapsed time and ETA at least every five seconds
// (Issue #5). The caller supplies the detail. Training passes a loss only
// after a full accumulated batch, never a partial micro-batch sum (trap 15).
// Writes one whole line under a process-wide lock. A reporter's heartbeat
// thread prints while the caller prints its own log lines, and validation runs
// an eval reporter inside a training run; without one shared lock their lines
// interleave, and on a stream other than std::cout the writes race.
// Every line of a long job's output goes through here.
void write_progress_line(std::ostream& output, const std::string& line);

class ProgressReporter {
 public:
  // `run_thread` prints even while the caller is blocked inside one long step.
  // Tests pass false and drive time through the clock.
  ProgressReporter(std::string job_name, std::ostream& output, bool run_thread = true);
  ProgressReporter(std::string job_name, std::ostream& output, const ProgressClock& clock, bool run_thread = false);
  ~ProgressReporter();

  ProgressReporter(const ProgressReporter&) = delete;
  ProgressReporter& operator=(const ProgressReporter&) = delete;

  // Starts the clock now with the job already `starting_fraction` done, as a
  // resumed run is. The ETA then divides elapsed time by the progress made since
  // this call, not by the whole fraction. Without a call the job starts at 0 at
  // the first update. Throws std::invalid_argument outside [0, 1] and
  // std::logic_error after the first update.
  void begin_at_fraction(double starting_fraction);

  void update(double fraction_complete, const std::string& detail);

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace mixbench
