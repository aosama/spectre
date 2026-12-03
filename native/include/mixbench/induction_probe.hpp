#pragma once

#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include <mlx/mlx.h>

#include "mixbench/gpt2_model.hpp"
#include "mixbench/probe_config.hpp"
#include "mixbench/probe_sequences.hpp"

namespace mixbench {

// Induction probe (#25, E0.4). Each sequence is <|endoftext|>, a random string R of repeat_length
// tokens, then R again. The first copy is unpredictable, so its loss should sit near ln(vocabulary).
// The second copy is predictable only by recognizing that the string repeats: an induction head
// finds the earlier occurrence of the current token and copies the token that followed it.
//
// Position p of a sequence predicts token p + 1. The second copy's FIRST token is excluded from the
// score: it follows the last token of R, and nothing before it says that the repeat has begun. Every
// later token of the second copy (repeat_length - 1 of them) is fair game.

// Tokens in one induction sequence: the start token and two copies of R, 2 * repeat_length + 1.
int induction_sequence_length(int repeat_length);

// Sequences for one repeat length. Tokens are uniform over [0, bos_token_id), so R never contains the
// start token. Deterministic for (sequence_count, repeat_length, bos_token_id, seed).
// Throws std::invalid_argument for a count below 1, a repeat length below 2, or a bos_token_id below 2
// (which would leave no random tokens to draw from).
TokenSequences make_induction_sequences(int sequence_count, int repeat_length, int bos_token_id,
                                        std::uint64_t seed);

// Running sums over any number of batches.
struct InductionTotals {
  double first_copy_nll_sum = 0;
  std::int64_t first_copy_token_count = 0;
  double second_copy_nll_sum = 0;
  std::int64_t second_copy_correct_count = 0;
  std::int64_t second_copy_token_count = 0;
};

// Adds one batch: logits (batch, 2 * repeat_length + 1, vocabulary) and the token ids they were
// computed from (batch, 2 * repeat_length + 1). Throws std::invalid_argument when the shapes disagree
// with repeat_length.
void accumulate_induction_batch(InductionTotals& totals, const mlx::core::array& logits,
                                const mlx::core::array& token_ids, int repeat_length,
                                mlx::core::StreamOrDevice stream = {});

struct InductionResult {
  int repeat_length = 0;
  int sequence_count = 0;
  double first_copy_nll = 0;
  double second_copy_nll = 0;
  double second_copy_top1_accuracy = 0;
};

// Means from the totals. Throws std::invalid_argument for an empty total.
InductionResult summarize_induction(const InductionTotals& totals, int repeat_length, int sequence_count);

// Runs every repeat length of the config through the model, micro_batch sequences at a time, printing
// percent, elapsed and ETA at least every five seconds.
std::vector<InductionResult> run_induction_probe(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                                 const InductionProbeConfig& config, int suite_seed,
                                                 std::ostream& output, mlx::core::StreamOrDevice stream = {});

// The negative control's verdict: the passing length reaches the threshold and the failing one does not.
// An empty reason means the control held; otherwise it says which side broke. Throws
// std::invalid_argument when a control length has no result.
struct InductionControlVerdict {
  bool control_held = false;
  std::string explanation;
};
InductionControlVerdict check_induction_control(const std::vector<InductionResult>& scores_by_length,
                                                const InductionControlConfig& control);

}  // namespace mixbench
