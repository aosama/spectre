#include "mixbench/training_stop_signals.hpp"

#include <atomic>
#include <csignal>

namespace mixbench {

namespace {

std::atomic<bool> stop_after_this_step{false};

void request_training_stop(int) { stop_after_this_step.store(true); }

}  // namespace

TrainingStopSignals::TrainingStopSignals() {
  stop_after_this_step.store(false);
  previous_interrupt_ = std::signal(SIGINT, request_training_stop);
  previous_terminate_ = std::signal(SIGTERM, request_training_stop);
}

TrainingStopSignals::~TrainingStopSignals() {
  std::signal(SIGINT, previous_interrupt_);
  std::signal(SIGTERM, previous_terminate_);
}

bool training_stop_requested() { return stop_after_this_step.load(); }

}  // namespace mixbench
