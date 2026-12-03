#pragma once

#include <cstdint>
#include <ostream>
#include <vector>

#include <mlx/mlx.h>

#include "mixbench/gpt2_model.hpp"
#include "mixbench/probe_config.hpp"
#include "mixbench/probe_sequences.hpp"

namespace mixbench {

// Multi-query associative recall (MQAR) probe (#25, E0.4), run on the transplanted GPT-2 itself: a
// synthetic model would need its own trainer. The layout of one sequence, with D pairs and Q = min(D, max_queries):
//
//   position 0                      <|endoftext|>
//   positions 1 + 2p, 2 + 2p        key_p, value_p            for p = 0 .. D - 1
//   positions 1 + 2D + 2q, + 1      queried key, its value    for q = 0 .. Q - 1
//
// The keys are D distinct random tokens, the values are random tokens, and the queried keys are Q distinct
// keys in random order. The score is the accuracy of the prediction made at each queried key, which must be
// its value. A model that recalls bindings scores near 1; guessing scores near 1 / vocabulary.
// Gate (from the issue): below about 50% at 16 pairs for pretrained GPT-2, the probe is not informative and
// a synthetic-model MQAR (Zoology) is needed.

int mqar_query_count(int pair_count, int max_queries);
int mqar_sequence_length(int pair_count, int max_queries);
// Position of the q-th queried key; its value sits one position later.
int mqar_query_key_position(int pair_count, int query_index);

// Sequences for one pair count. Deterministic for (sequence_count, pair_count, max_queries,
// bos_token_id, seed). Throws std::invalid_argument for a count or pair count below 1, or a
// bos_token_id too small to draw pair_count distinct keys below it.
TokenSequences make_mqar_sequences(int sequence_count, int pair_count, int max_queries, int bos_token_id,
                                   std::uint64_t seed);

struct MqarTotals {
  std::int64_t correct_count = 0;
  std::int64_t query_count = 0;
};

// Adds one batch: logits (batch, length, vocabulary) for ids (batch, length) of the layout above.
// Throws std::invalid_argument when the length does not match the layout.
void accumulate_mqar_batch(MqarTotals& totals, const mlx::core::array& logits, const mlx::core::array& token_ids,
                           int pair_count, int max_queries, mlx::core::StreamOrDevice stream = {});

struct MqarResult {
  int pair_count = 0;
  int query_count = 0;
  int sequence_count = 0;
  double accuracy = 0;
};

// Accuracy for every pair count of the config, with progress, elapsed and ETA at least every five seconds.
std::vector<MqarResult> run_mqar_probe(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                       const MqarProbeConfig& config, int suite_seed, std::ostream& output,
                                       mlx::core::StreamOrDevice stream = {});

// False when the accuracy at the config's informative pair count is below its floor (or was not measured):
// the probe then says nothing about the model and the report must say so.
bool mqar_is_informative(const std::vector<MqarResult>& accuracy_by_pair_count, const MqarProbeConfig& config);

}  // namespace mixbench
