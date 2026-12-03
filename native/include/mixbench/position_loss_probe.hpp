#pragma once

#include <ostream>
#include <string>
#include <vector>

#include <mlx/mlx.h>

#include "mixbench/gpt2_model.hpp"
#include "mixbench/named_parameters.hpp"

namespace mixbench {

// Per-position loss probe (#25, E0.4). A mixer that is close to attention in perplexity can still be
// far from it in the places that matter: early positions, where little context exists, and late ones,
// where long-range recall decides the loss. This probe reports, for every position p (the prediction
// of token p + 1), the mean next-token negative log likelihood over a split's blocks, and the mean
// KL(reference || subject) of the next-token distributions against each reference model. A control's own
// KL to pretrained GPT-2 is the floor a method's KL is judged against.

// A model to compare the subject with. Its tensors are already loaded (a checkpoint, or pretrained
// GPT-2 transplanted to softmax attention).
struct ProbeReferenceModel {
  std::string label;
  Gpt2ModelSpec spec;
  NamedParameters parameters;
};

// KL(reference || subject) of the softmax distributions over the last axis, in nats: (batch, tokens).
// TODO(#26): this is a private copy kept here so the probe app is complete before the shared
// logit_divergence module lands. Replace the call in measure_position_loss with that module's function,
// then delete this one and its test.
mlx::core::array probe_logit_kl_per_position(const mlx::core::array& reference_logits,
                                             const mlx::core::array& subject_logits,
                                             mlx::core::StreamOrDevice stream = {});

struct ReferenceDivergence {
  std::string label;
  std::vector<double> mean_kl_by_position;
};

struct PositionLossReport {
  int block_count = 0;
  std::vector<double> mean_nll_by_position;
  std::vector<ReferenceDivergence> reference_divergences;
};

// token_blocks is (blocks, length) int32; the first `block_count` rows are used, micro_batch at a time.
// Position count is length - 1. Prints percent, elapsed and ETA at least every five seconds. Throws
// std::invalid_argument for fewer rows than block_count or a length below 2.
PositionLossReport measure_position_loss(const Gpt2ModelSpec& subject_spec, const NamedParameters& subject_parameters,
                                         const std::vector<ProbeReferenceModel>& references,
                                         const mlx::core::array& token_blocks, int block_count, int micro_batch,
                                         std::ostream& output, mlx::core::StreamOrDevice stream = {});

// Mean of a per-position series over [first_position, stop_position), e.g. positions 64-255.
struct PositionBucket {
  std::string label;
  int first_position = 0;
  int stop_position = 0;
  double mean_value = 0;
};

// Buckets from exclusive upper edges: edges {64, 256, 1024} over 1023 positions give 0-63, 64-255 and
// 256-1022. An edge past the last position is clipped to it; a bucket that starts past it is dropped.
// Throws std::invalid_argument for an empty series or edges that are not strictly increasing and positive.
std::vector<PositionBucket> bucket_position_means(const std::vector<double>& mean_by_position,
                                                  const std::vector<int>& bucket_edges);

// "position,mean_nll[,kl_to_<label>...]" with one row per position.
std::string position_loss_csv(const PositionLossReport& report);

}  // namespace mixbench
