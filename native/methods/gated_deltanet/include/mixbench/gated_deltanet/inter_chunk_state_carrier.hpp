#pragma once

#include <mlx/mlx.h>

#include "mixbench/gated_deltanet/chunk_local_solve.hpp"

namespace mixbench::gated_deltanet {

// What one chunk does to, and reads from, the state carried in from earlier chunks, written as a
// linear state-space step. Substituting U = U~ - W h into the chunk equations (chunk_local_solve.hpp):
//   outputs from the carried state:  Q~ h,       Q~ = e^g o Q - (Q K^T o Gamma) W
//   next state:                      h+ = P h + B,  P = e^{g_C} I - K~^T W,  B = K~^T U~,  K~ = e^{g_C - g} o K
// None of them depends on h, so all chunks are formed in one batched pass.
struct ChunkStateTerms {
  mlx::core::array effective_queries;  // Q~, (B, H, n, C, d_k)
  mlx::core::array state_transitions;  // P,  (B, H, n, d_k, d_k)
  mlx::core::array state_writes;       // B,  (B, H, n, d_k, d_v)
};

// Builds the terms above. decay_weighted_scores is (Q K^T) o Gamma o tril_inclusive (weighted_chunk_scores
// with the plain decays): the erase that a chunk's keys apply to the carried state is the rule's own,
// whatever readout weights a variant puts on the chunk's writes.
ChunkStateTerms chunk_state_terms(const mlx::core::array& query_tiles, const mlx::core::array& key_tiles,
                                  const ChunkDecays& decays, const ChunkLocalSolution& solution,
                                  const mlx::core::array& decay_weighted_scores, mlx::core::StreamOrDevice stream = {});

// The carried readout of every chunk and the state after the last one.
struct CarriedReadout {
  mlx::core::array inter_chunk_outputs;  // (B, H, n, C, d_v)
  mlx::core::array final_state;          // (B, H, d_k, d_v): the paper's S transposed
};

// The one sequential part of the chunkwise form, behind an interface: Gated DeltaNet carries one
// state; the log-linear variant (E3, #29) will carry a Fenwick set of states with the same terms.
class InterChunkStateCarrier {
 public:
  virtual ~InterChunkStateCarrier() = default;
  // Starts from a zero state. Throws std::invalid_argument for mismatched term shapes.
  virtual CarriedReadout carry(const ChunkStateTerms& terms, mlx::core::StreamOrDevice stream) const = 0;
};

// h_0 = 0; chunk j reads Q~_j h_j and leaves h_{j+1} = P_j h_j + B_j.
class SingleStateCarrier final : public InterChunkStateCarrier {
 public:
  CarriedReadout carry(const ChunkStateTerms& terms, mlx::core::StreamOrDevice stream) const override;
};

}  // namespace mixbench::gated_deltanet
