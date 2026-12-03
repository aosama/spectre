#pragma once

namespace mixbench {

// SIGINT and SIGTERM ask a long run to stop after the step in flight, so it
// still writes its latest checkpoint and can be resumed. Shared by the trainer
// and the distillation runner. One guard per run; the previous handlers come
// back when it goes out of scope.
class TrainingStopSignals {
 public:
  TrainingStopSignals();
  ~TrainingStopSignals();
  TrainingStopSignals(const TrainingStopSignals&) = delete;
  TrainingStopSignals& operator=(const TrainingStopSignals&) = delete;

 private:
  void (*previous_interrupt_)(int) = nullptr;
  void (*previous_terminate_)(int) = nullptr;
};

// True once a stop signal arrived after the current guard was installed.
bool training_stop_requested();

}  // namespace mixbench
