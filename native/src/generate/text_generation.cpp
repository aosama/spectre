#include "mixbench/text_generation.hpp"

#include <stdexcept>
#include <string>

namespace mx = mlx::core;

namespace mixbench {

namespace {

void require_generation_inputs(const Gpt2ModelSpec& spec, const std::vector<std::int32_t>& prompt_token_ids,
                               int max_new_tokens) {
  if (prompt_token_ids.empty()) {
    throw std::invalid_argument("a generation prompt must hold at least one token");
  }
  if (static_cast<int>(prompt_token_ids.size()) > spec.architecture.context_length) {
    throw std::invalid_argument("the prompt has " + std::to_string(prompt_token_ids.size()) +
                                " tokens, more than the model's " + std::to_string(spec.architecture.context_length) +
                                " positions");
  }
  if (max_new_tokens < 1) {
    throw std::invalid_argument("max_new_tokens must be at least 1");
  }
}

// One full forward over the context; only the last position's row is copied to the host.
std::vector<float> last_position_logits(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                        const std::vector<std::int32_t>& context_token_ids, mx::StreamOrDevice stream) {
  const int context_length = static_cast<int>(context_token_ids.size());
  const mx::array context_tokens =
      mx::array(context_token_ids.begin(), {1, context_length}, mx::int32);
  const mx::array logits = gpt2_logits(spec, parameters, context_tokens, Gpt2ForwardOptions{}, stream);
  const int vocabulary_size = logits.shape(2);
  const mx::array last_row = mx::contiguous(
      mx::astype(mx::reshape(mx::slice(logits, {0, context_length - 1, 0}, {1, context_length, vocabulary_size},
                                       stream),
                             {vocabulary_size}, stream),
                 mx::float32, stream),
      false, stream);
  mx::eval(last_row);
  return std::vector<float>(last_row.data<float>(), last_row.data<float>() + last_row.size());
}

}  // namespace

GeneratedContinuation generate_continuation(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                            const std::vector<std::int32_t>& prompt_token_ids, int max_new_tokens,
                                            NextTokenSampler& sampler, GenerationProgressObserver* progress_observer,
                                            mx::StreamOrDevice stream) {
  require_generation_inputs(spec, prompt_token_ids, max_new_tokens);
  std::vector<std::int32_t> context_token_ids = prompt_token_ids;
  GeneratedContinuation continuation;
  while (true) {
    if (static_cast<int>(continuation.token_ids.size()) >= max_new_tokens) {
      continuation.stop_reason = GenerationStopReason::MaxNewTokens;
      return continuation;
    }
    if (static_cast<int>(context_token_ids.size()) >= spec.architecture.context_length) {
      continuation.stop_reason = GenerationStopReason::ContextFull;
      return continuation;
    }
    const std::vector<float> next_token_logits = last_position_logits(spec, parameters, context_token_ids, stream);
    const std::int32_t next_token_id = sampler.choose_next_token(next_token_logits);
    context_token_ids.push_back(next_token_id);
    continuation.token_ids.push_back(next_token_id);
    if (progress_observer != nullptr) {
      progress_observer->on_token_generated();
    }
  }
}

}  // namespace mixbench
