#pragma once

#include <optional>

#include <mlx/mlx.h>

namespace mixbench::gated_deltanet {

// One token of the rule's inputs for every batch row and head.
struct DecodeTokenInputs {
  mlx::core::array query;           // (B, H, d_k): unit length times the readout scale
  mlx::core::array key;             // (B, H, d_k): unit length
  mlx::core::array value;           // (B, H, d_v)
  mlx::core::array log_decay;       // (B, H): log(alpha) <= 0
  mlx::core::array write_strength;  // (B, H): beta in [0, 1]
  // (B, H, levels): the readout weight of every Fenwick level, for a multi-level state such as the
  // log-linear variant's (E3, #29). A single-state rule has nothing to weight and rejects it.
  std::optional<mlx::core::array> level_weights = std::nullopt;
};

// Token-by-token decoding behind an interface: Gated DeltaNet keeps one d_k x d_v state per head;
// the log-linear variant (E3, #29) keeps a Fenwick set of them behind the same calls.
class RecurrentDecodeState {
 public:
  virtual ~RecurrentDecodeState() = default;
  // Advances the state by one token and returns its output (B, H, d_v). Throws
  // std::invalid_argument for wrong shapes or gate values outside their domain, without advancing.
  virtual mlx::core::array step(const DecodeTokenInputs& token) = 0;
  virtual int tokens_seen() const = 0;
};

// The recurrent form of the rule, per head: h <- alpha h + k (beta (v - alpha h^T k))^T, o = h^T q,
// with h = S^T (d_k x d_v). That is S_t = alpha S_{t-1} (I - beta k k^T) + beta v k^T rearranged so
// one step costs two rank-1 updates, O(d_k * d_v) per head, independent of how many tokens came
// before: about 2.25 MiB of float32 state for all 12 layers of GPT-2 small at any length.
//
// MLX arrays are immutable, so each step replaces the state and evaluates it, which stops the lazy
// graph from growing across tokens.
class GatedDeltaDecodeState final : public RecurrentDecodeState {
 public:
  // Throws std::invalid_argument for a non-positive batch size, head count or width.
  GatedDeltaDecodeState(int batch_size, int head_count, int key_width, int value_width,
                        mlx::core::StreamOrDevice stream = {});

  mlx::core::array step(const DecodeTokenInputs& token) override;
  int tokens_seen() const override { return tokens_seen_; }
  // (B, H, d_k, d_v): S transposed, laid out like DeltaRuleOutputs::final_state.
  const mlx::core::array& state() const { return state_; }

 private:
  void require_token_shapes(const DecodeTokenInputs& token) const;

  int batch_size_;
  int head_count_;
  int key_width_;
  int value_width_;
  mlx::core::StreamOrDevice stream_;
  int tokens_seen_ = 0;
  mlx::core::array state_;
};

}  // namespace mixbench::gated_deltanet
