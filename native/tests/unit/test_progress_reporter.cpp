#include <gtest/gtest.h>

#include <sstream>
#include <string>

#include "mixbench/progress_reporter.hpp"
#include "mixbench/trainer.hpp"

namespace {

class ManualClock : public mixbench::ProgressClock {
 public:
  double seconds() const override { return now_seconds; }
  double now_seconds = 0.0;
};

}  // namespace

TEST(ProgressReporter, should_print_at_the_first_update_then_wait_five_seconds) {
  ManualClock clock;
  std::ostringstream output;
  mixbench::ProgressReporter reporter("train", output, clock, false);
  reporter.update(0.0, "step 0/10 epoch 0");
  const std::string first_line = output.str();
  EXPECT_NE(first_line.find("0.0%"), std::string::npos);
  EXPECT_NE(first_line.find("ETA unknown"), std::string::npos);
  reporter.update(0.1, "step 1/10 epoch 0");
  EXPECT_EQ(output.str(), first_line);
  clock.now_seconds = 5.0;
  reporter.update(0.5, "step 5/10 epoch 0");
  EXPECT_NE(output.str().find("50.0%"), std::string::npos);
  EXPECT_NE(output.str().find("ETA 0m05s"), std::string::npos);
}

TEST(ProgressReporter, should_print_again_when_the_job_finishes_inside_the_interval) {
  ManualClock clock;
  std::ostringstream output;
  mixbench::ProgressReporter reporter("eval", output, clock, false);
  reporter.update(0.2, "blocks 1/5");
  clock.now_seconds = 1.0;
  reporter.update(1.0, "blocks 5/5");
  EXPECT_NE(output.str().find("100.0%"), std::string::npos);
}

TEST(TrainingProgressDetail, should_omit_the_loss_from_a_micro_batch_heartbeat) {
  const std::string micro = mixbench::training_micro_detail(2, 4, 4, 73, 0);
  EXPECT_EQ(micro, "micro 2/4 step 4/73 epoch 0");
  EXPECT_EQ(micro.find("loss"), std::string::npos);
  const std::string step = mixbench::training_step_detail(4, 73, 0, 7.591f);
  EXPECT_NE(step.find("loss 7.5910"), std::string::npos);
}
