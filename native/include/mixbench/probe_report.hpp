#pragma once

#include <string>
#include <vector>

#include "mixbench/induction_probe.hpp"
#include "mixbench/mqar_probe.hpp"
#include "mixbench/position_loss_probe.hpp"
#include "mixbench/probe_config.hpp"

namespace mixbench {

// Text forms of the probe results (#25, E0.4): CSV for the plots and Markdown for the issue and the docs.
// Pure formatting, so the probes never write files and these never touch a model.

// "repeat_length,sequence_count,first_copy_nll,second_copy_nll,second_copy_top1"
std::string induction_csv(const std::vector<InductionResult>& results);
// "pair_count,query_count,sequence_count,accuracy"
std::string mqar_csv(const std::vector<MqarResult>& results);

// Markdown tables. A control verdict, when given, is printed under the induction table.
std::string induction_markdown(const std::vector<InductionResult>& results, const InductionControlVerdict* control);

// States plainly when the probe is not informative: the issue requires the report to say so, and to point
// to the synthetic-model MQAR (Zoology) follow-up, rather than leave a low curve to be misread.
std::string mqar_markdown(const std::vector<MqarResult>& results, const MqarProbeConfig& config, bool is_informative);

std::string position_loss_markdown(const PositionLossReport& report, const std::vector<int>& bucket_edges);

}  // namespace mixbench
