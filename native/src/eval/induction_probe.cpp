#include "mixbench/induction_probe.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <string>

#include "mixbench/host_reduction.hpp"
#include "mixbench/progress_reporter.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

constexpr int kInductionProbeId = 1;

void validate_induction_batch(const mx::array& logits, const mx::array& token_ids, int repeat_length) {
  const int expected_length = induction_sequence_length(repeat_length);
  if (repeat_length < 2 || logits.ndim() != 3 || token_ids.ndim() != 2 || token_ids.shape(1) != expected_length ||
      logits.shape(0) != token_ids.shape(0) || logits.shape(1) != expected_length) {
    throw std::invalid_argument("induction batch must be logits (batch, 2 * repeat_length + 1, vocabulary) and ids " +
                                std::string("(batch, 2 * repeat_length + 1) with repeat_length >= 2"));
  }
}

// Columns [first_column, stop_column) of a (batch, predicted_positions) array.
mx::array position_range(const mx::array& per_position, int first_column, int stop_column, mx::StreamOrDevice stream) {
  return mx::slice(per_position, {0, first_column}, {per_position.shape(0), stop_column}, stream);
}

}  // namespace

int induction_sequence_length(int repeat_length) { return 2 * repeat_length + 1; }

TokenSequences make_induction_sequences(int sequence_count, int repeat_length, int bos_token_id,
                                        std::uint64_t seed) {
  if (sequence_count < 1 || repeat_length < 2 || bos_token_id < 2) {
    throw std::invalid_argument("induction sequences need a count >= 1, a repeat length >= 2 and a start token >= 2");
  }
  TokenSequences sequences;
  sequences.sequence_count = sequence_count;
  sequences.sequence_length = induction_sequence_length(repeat_length);
  sequences.token_ids.reserve(static_cast<std::size_t>(sequence_count) * sequences.sequence_length);
  ProbeRandom random(seed);
  for (int sequence_index = 0; sequence_index < sequence_count; ++sequence_index) {
    std::vector<std::int32_t> repeated_string(static_cast<std::size_t>(repeat_length));
    for (std::int32_t& token_id : repeated_string) {
      token_id = random.next_below(bos_token_id);
    }
    sequences.token_ids.push_back(bos_token_id);
    sequences.token_ids.insert(sequences.token_ids.end(), repeated_string.begin(), repeated_string.end());
    sequences.token_ids.insert(sequences.token_ids.end(), repeated_string.begin(), repeated_string.end());
  }
  return sequences;
}

void accumulate_induction_batch(InductionTotals& totals, const mx::array& logits, const mx::array& token_ids,
                                int repeat_length, mx::StreamOrDevice stream) {
  validate_induction_batch(logits, token_ids, repeat_length);
  const int batch_size = token_ids.shape(0);
  const int sequence_length = token_ids.shape(1);
  const int vocabulary_size = logits.shape(2);
  const mx::array predicting_logits =
      mx::slice(logits, {0, 0, 0}, {batch_size, sequence_length - 1, vocabulary_size}, stream);
  const mx::array targets = mx::slice(token_ids, {0, 1}, {batch_size, sequence_length}, stream);
  const mx::array negative_log_likelihood = mx::fast::cross_entropy(predicting_logits, targets, stream);
  const mx::array is_correct = mx::equal(mx::astype(mx::argmax(predicting_logits, -1, false, stream), mx::int32, stream),
                                         targets, stream);
  // Position p predicts token p + 1. First copy: targets 1 .. L, positions 0 .. L - 1. Second copy
  // without its first token: targets L + 2 .. 2L, positions L + 1 .. 2L - 1.
  totals.first_copy_nll_sum += host_sum(position_range(negative_log_likelihood, 0, repeat_length, stream), stream);
  totals.first_copy_token_count += static_cast<std::int64_t>(batch_size) * repeat_length;
  const int second_start = repeat_length + 1;
  const int second_stop = 2 * repeat_length;
  totals.second_copy_nll_sum += host_sum(position_range(negative_log_likelihood, second_start, second_stop, stream), stream);
  totals.second_copy_correct_count +=
      static_cast<std::int64_t>(host_sum(position_range(is_correct, second_start, second_stop, stream), stream));
  totals.second_copy_token_count += static_cast<std::int64_t>(batch_size) * (repeat_length - 1);
}

InductionResult summarize_induction(const InductionTotals& totals, int repeat_length, int sequence_count) {
  if (totals.first_copy_token_count < 1 || totals.second_copy_token_count < 1) {
    throw std::invalid_argument("no induction tokens were scored");
  }
  InductionResult length_score;
  length_score.repeat_length = repeat_length;
  length_score.sequence_count = sequence_count;
  length_score.first_copy_nll = totals.first_copy_nll_sum / static_cast<double>(totals.first_copy_token_count);
  length_score.second_copy_nll = totals.second_copy_nll_sum / static_cast<double>(totals.second_copy_token_count);
  length_score.second_copy_top1_accuracy =
      static_cast<double>(totals.second_copy_correct_count) / static_cast<double>(totals.second_copy_token_count);
  return length_score;
}

std::vector<InductionResult> run_induction_probe(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                                 const InductionProbeConfig& config, int suite_seed,
                                                 std::ostream& output, mx::StreamOrDevice stream) {
  const int batches_per_length = (config.sequence_count + config.micro_batch - 1) / config.micro_batch;
  const int total_batches = batches_per_length * static_cast<int>(config.repeat_lengths.size());
  ProgressReporter reporter("induction", output, true);
  std::vector<InductionResult> scores_by_length;
  int batches_finished = 0;
  for (const int repeat_length : config.repeat_lengths) {
    const TokenSequences sequences = make_induction_sequences(
        config.sequence_count, repeat_length, config.bos_token_id, probe_seed(suite_seed, kInductionProbeId, repeat_length));
    InductionTotals totals;
    for (int first_row = 0; first_row < config.sequence_count; first_row += config.micro_batch) {
      const int row_count = std::min(config.micro_batch, config.sequence_count - first_row);
      const mx::array token_ids = token_rows(sequences, first_row, row_count, stream);
      accumulate_induction_batch(totals, gpt2_logits(spec, parameters, token_ids, Gpt2ForwardOptions{}, stream),
                                 token_ids, repeat_length, stream);
      reporter.update(static_cast<double>(++batches_finished) / total_batches,
                      "repeat length " + std::to_string(repeat_length));
    }
    scores_by_length.push_back(summarize_induction(totals, repeat_length, config.sequence_count));
  }
  return scores_by_length;
}

namespace {

const InductionResult& score_for_length(const std::vector<InductionResult>& scores_by_length, int repeat_length) {
  for (const InductionResult& length_score : scores_by_length) {
    if (length_score.repeat_length == repeat_length) {
      return length_score;
    }
  }
  throw std::invalid_argument("no induction score for repeat length " + std::to_string(repeat_length));
}

}  // namespace

InductionControlVerdict check_induction_control(const std::vector<InductionResult>& scores_by_length,
                                                const InductionControlConfig& control) {
  const double passing_accuracy =
      score_for_length(scores_by_length, control.passing_repeat_length).second_copy_top1_accuracy;
  const double failing_accuracy =
      score_for_length(scores_by_length, control.failing_repeat_length).second_copy_top1_accuracy;
  InductionControlVerdict verdict;
  std::ostringstream explanation;
  explanation << "second-copy top-1 " << passing_accuracy << " at L=" << control.passing_repeat_length << " and "
              << failing_accuracy << " at L=" << control.failing_repeat_length << " against threshold "
              << control.top1_threshold;
  verdict.control_held = passing_accuracy >= control.top1_threshold && failing_accuracy < control.top1_threshold;
  verdict.explanation = explanation.str();
  return verdict;
}

}  // namespace mixbench
