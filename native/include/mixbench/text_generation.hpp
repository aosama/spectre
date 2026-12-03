#pragma once

#include <cstdint>
#include <vector>

#include <mlx/mlx.h>

#include "mixbench/gpt2_model.hpp"
#include "mixbench/next_token_sampler.hpp"

namespace mixbench {

// Told after every generated token, so a long comparison can report percent, elapsed and ETA.
class GenerationProgressObserver {
 public:
  virtual ~GenerationProgressObserver() = default;
  virtual void on_token_generated() = 0;
};

enum class GenerationStopReason { MaxNewTokens, ContextFull };

struct GeneratedContinuation {
  // The new tokens only, without the prompt.
  std::vector<std::int32_t> token_ids;
  GenerationStopReason stop_reason = GenerationStopReason::MaxNewTokens;
};

// Autoregressive decoding by recomputing the full forward over the growing context at every step and
// reading the last position's logits. That is correct for every causal mixer without any per-mixer
// decode state, which is the point: a mixer whose recurrent decode had a bug would otherwise show up as
// bad text and be blamed on the conversion. The quadratic cost in the number of steps is irrelevant at
// GPT-2's 1024 positions.
//
// Stops after `max_new_tokens` tokens, or when prompt plus continuation fill the model's position table
// (architecture.context_length), whichever comes first. Throws std::invalid_argument for an empty prompt,
// a prompt longer than the position table, or max_new_tokens < 1. `progress_observer` may be null.
GeneratedContinuation generate_continuation(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                            const std::vector<std::int32_t>& prompt_token_ids, int max_new_tokens,
                                            NextTokenSampler& sampler, GenerationProgressObserver* progress_observer,
                                            mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
