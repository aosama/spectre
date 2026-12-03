#include "mixbench/probe_report.hpp"

#include <gtest/gtest.h>

#include <string>

namespace {

mixbench::InductionResult induction_result(int repeat_length, double accuracy) {
  mixbench::InductionResult result;
  result.repeat_length = repeat_length;
  result.sequence_count = 64;
  result.first_copy_nll = 10.8;
  result.second_copy_nll = 0.5;
  result.second_copy_top1_accuracy = accuracy;
  return result;
}

mixbench::MqarProbeConfig mqar_config() {
  mixbench::MqarProbeConfig config;
  config.informative_pair_count = 16;
  config.informative_accuracy_floor = 0.5;
  return config;
}

}  // namespace

TEST(ProbeReport, should_write_the_induction_csv_with_a_header_and_one_row_per_length) {
  const std::string csv = mixbench::induction_csv({induction_result(16, 0.9), induction_result(64, 0.8)});
  EXPECT_EQ(csv.substr(0, csv.find('\n')),
            "repeat_length,sequence_count,first_copy_nll,second_copy_nll,second_copy_top1");
  EXPECT_NE(csv.find("16,64,10.8,0.5,0.9"), std::string::npos);
  EXPECT_NE(csv.find("64,64,10.8,0.5,0.8"), std::string::npos);
}

TEST(ProbeReport, should_write_only_a_header_for_no_results) {
  EXPECT_EQ(mixbench::induction_csv({}),
            "repeat_length,sequence_count,first_copy_nll,second_copy_nll,second_copy_top1\n");
  EXPECT_EQ(mixbench::mqar_csv({}), "pair_count,query_count,sequence_count,accuracy\n");
}

TEST(ProbeReport, should_state_whether_the_negative_control_held) {
  const mixbench::InductionControlVerdict held{true, "ok"};
  const mixbench::InductionControlVerdict broken{false, "bad"};
  EXPECT_NE(mixbench::induction_markdown({induction_result(16, 0.9)}, &held).find("HELD"), std::string::npos);
  EXPECT_NE(mixbench::induction_markdown({induction_result(16, 0.9)}, &broken).find("BROKEN"), std::string::npos);
  EXPECT_EQ(mixbench::induction_markdown({induction_result(16, 0.9)}, nullptr).find("Negative control"),
            std::string::npos);
}

TEST(ProbeReport, should_say_plainly_when_mqar_is_not_informative_and_point_to_the_follow_up) {
  const std::vector<mixbench::MqarResult> results = {{16, 16, 32, 0.2}};
  const std::string uninformative = mixbench::mqar_markdown(results, mqar_config(), false);
  EXPECT_NE(uninformative.find("NOT"), std::string::npos);
  EXPECT_NE(uninformative.find("Zoology"), std::string::npos);
  const std::string informative = mixbench::mqar_markdown(results, mqar_config(), true);
  EXPECT_EQ(informative.find("Zoology"), std::string::npos);
}

TEST(ProbeReport, should_bucket_the_position_loss_table_with_a_column_per_reference) {
  mixbench::PositionLossReport report;
  report.block_count = 3;
  report.mean_nll_by_position = {1.0, 2.0, 3.0, 4.0};
  report.reference_divergences.push_back({"pretrained", {0.1, 0.1, 0.3, 0.3}});
  const std::string table = mixbench::position_loss_markdown(report, {2, 4});
  EXPECT_NE(table.find("KL to pretrained"), std::string::npos);
  EXPECT_NE(table.find("| 0-1 | 1.5000 | 0.1000 |"), std::string::npos);
  EXPECT_NE(table.find("| 2-3 | 3.5000 | 0.3000 |"), std::string::npos);
}
