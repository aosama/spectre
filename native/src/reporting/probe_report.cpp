#include "mixbench/probe_report.hpp"

#include <iomanip>
#include <sstream>

namespace mixbench {

std::string induction_csv(const std::vector<InductionResult>& results) {
  std::ostringstream document;
  document << std::setprecision(9)
           << "repeat_length,sequence_count,first_copy_nll,second_copy_nll,second_copy_top1\n";
  for (const InductionResult& result : results) {
    document << result.repeat_length << ',' << result.sequence_count << ',' << result.first_copy_nll << ','
             << result.second_copy_nll << ',' << result.second_copy_top1_accuracy << '\n';
  }
  return document.str();
}

std::string mqar_csv(const std::vector<MqarResult>& results) {
  std::ostringstream document;
  document << std::setprecision(9) << "pair_count,query_count,sequence_count,accuracy\n";
  for (const MqarResult& result : results) {
    document << result.pair_count << ',' << result.query_count << ',' << result.sequence_count << ','
             << result.accuracy << '\n';
  }
  return document.str();
}

std::string induction_markdown(const std::vector<InductionResult>& results, const InductionControlVerdict* control) {
  std::ostringstream document;
  document << std::fixed << std::setprecision(4);
  document << "## Induction (second copy excludes its first token)\n\n"
           << "| repeat length | sequences | first-copy NLL | second-copy NLL | second-copy top-1 |\n"
           << "|---|---|---|---|---|\n";
  for (const InductionResult& result : results) {
    document << "| " << result.repeat_length << " | " << result.sequence_count << " | " << result.first_copy_nll
             << " | " << result.second_copy_nll << " | " << result.second_copy_top1_accuracy << " |\n";
  }
  if (control != nullptr) {
    document << "\nNegative control: " << (control->control_held ? "HELD" : "BROKEN") << " (" << control->explanation
             << ")\n";
  }
  return document.str();
}

std::string mqar_markdown(const std::vector<MqarResult>& results, const MqarProbeConfig& config, bool is_informative) {
  std::ostringstream document;
  document << std::fixed << std::setprecision(4);
  document << "## MQAR on the transplanted GPT-2\n\n| pairs | queries | sequences | accuracy |\n|---|---|---|---|\n";
  for (const MqarResult& result : results) {
    document << "| " << result.pair_count << " | " << result.query_count << " | " << result.sequence_count << " | "
             << result.accuracy << " |\n";
  }
  document << "\nGate: accuracy at " << config.informative_pair_count << " pairs must reach "
           << config.informative_accuracy_floor << " for the probe to be informative. ";
  document << (is_informative
                   ? "It does, so the curve above is a usable measure of recall.\n"
                   : "It does NOT: this probe is not informative for this model. Open a ticket for a "
                     "synthetic-model MQAR (Zoology) instead of reading the curve above.\n");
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
