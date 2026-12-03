#include "mixbench/probe_report.hpp"

#include <iomanip>
#include <sstream>

namespace mixbench {

std::string induction_csv(const std::vector<InductionResult>& results) {
  std::ostringstream document;
  document << std::setprecision(9)
           << "repeat_length,sequence_count,first_copy_nll,second_copy_nll,second_copy_top1\n";
  for (const InductionResult& induction_row : results) {
    document << induction_row.repeat_length << ',' << induction_row.sequence_count << ','
             << induction_row.first_copy_nll << ',' << induction_row.second_copy_nll << ',' << induction_row.second_copy_top1_accuracy << '\n';
  }
  return document.str();
}

std::string mqar_csv(const std::vector<MqarResult>& results) {
  std::ostringstream document;
  document << std::setprecision(9) << "pair_count,query_count,sequence_count,accuracy\n";
  for (const MqarResult& mqar_row : results) {
    document << mqar_row.pair_count << ',' << mqar_row.query_count << ',' << mqar_row.sequence_count << ','
             << mqar_row.accuracy << '\n';
  }
  return document.str();
}

std::string induction_markdown(const std::vector<InductionResult>& results, const InductionControlVerdict* control) {
  std::ostringstream document;
  document << std::fixed << std::setprecision(4);
  document << "## Induction (second copy excludes its first token)\n\n"
           << "| repeat length | sequences | first-copy NLL | second-copy NLL | second-copy top-1 |\n"
           << "|---|---|---|---|---|\n";
  for (const InductionResult& induction_row : results) {
    document << "| " << induction_row.repeat_length << " | " << induction_row.sequence_count << " | "
             << induction_row.first_copy_nll << " | " << induction_row.second_copy_nll << " | " << induction_row.second_copy_top1_accuracy << " |\n";
  }
  if (control != nullptr) {
    document << "\nNegative control: " << (control->control_held ? "HELD" : "BROKEN") << " (" << control->explanation
             << ")\n";
  }
  return document.str();
}

std::string mqar_markdown(const std::vector<MqarResult>& results, const MqarProbeConfig& config,
                          std::optional<bool> teacher_gate_passed) {
  std::ostringstream document;
  document << std::fixed << std::setprecision(4);
  document << "## MQAR\n\n| pairs | queries | sequences | accuracy |\n|---|---|---|---|\n";
  for (const MqarResult& mqar_row : results) {
    document << "| " << mqar_row.pair_count << " | " << mqar_row.query_count << " | " << mqar_row.sequence_count
             << " | " << mqar_row.accuracy << " |\n";
  }
  if (!teacher_gate_passed) {
    document << "\nGate not applied: whether MQAR on GPT-2 can measure recall at all is decided on pretrained "
                "GPT-2 (probes-gpt2-pretrained.yaml), not on this model. Read this curve against the teacher's.\n";
    return document.str();
  }
  document << "\nGate (pretrained GPT-2): accuracy at " << config.informative_pair_count << " pairs must reach "
           << config.informative_accuracy_floor << " for the probe to be informative. ";
  document << (*teacher_gate_passed
                   ? "It does, so MQAR curves of converted models are a usable measure of recall.\n"
                   : "It does NOT: this probe is not informative for GPT-2. Open a ticket for a "
                     "synthetic-model MQAR (Zoology) instead of reading MQAR curves of converted models.\n");
  return document.str();
}

std::string position_loss_markdown(const PositionLossReport& report, const std::vector<int>& bucket_edges) {
  std::ostringstream document;
  document << std::fixed << std::setprecision(4);
  document << "## Per-position loss over " << report.block_count << " blocks\n\n| positions | mean NLL |";
  std::string separator = "\n|---|---|";
  std::vector<std::vector<PositionBucket>> kl_buckets;
  for (const ReferenceDivergence& divergence : report.reference_divergences) {
    document << " KL to " << divergence.label << " |";
    separator += "---|";
    kl_buckets.push_back(bucket_position_means(divergence.mean_kl_by_position, bucket_edges));
  }
  document << separator << '\n';
  const std::vector<PositionBucket> nll_buckets = bucket_position_means(report.mean_nll_by_position, bucket_edges);
  for (std::size_t bucket_index = 0; bucket_index < nll_buckets.size(); ++bucket_index) {
    document << "| " << nll_buckets[bucket_index].label << " | " << nll_buckets[bucket_index].mean_value << " |";
    for (const std::vector<PositionBucket>& reference_buckets : kl_buckets) {
      document << " " << reference_buckets[bucket_index].mean_value << " |";
    }
    document << '\n';
  }
  return document.str();
}

}  // namespace mixbench
