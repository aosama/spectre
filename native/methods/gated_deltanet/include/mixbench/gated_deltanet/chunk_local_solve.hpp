#pragma once

#include <mlx/mlx.h>

namespace mixbench::gated_deltanet {

// The chunk-local half of the chunkwise (WY / UT) form of the gated delta rule. Everything here
// depends only on the tokens of one chunk, so every chunk of every head is solved in one batched
// pass, and only the inter-chunk state carrier is sequential.
//
// Inside a chunk with positions i = 1..C, g_i = sum_{m <= i} log(alpha_m) (inclusive) and
// Gamma_ij = exp(g_i - g_j) for i >= j. With the carried state h (d_k x d_v, the paper's S
// transposed) the rule is exactly
//   A  = [I + strictLower(diag(beta) (Gamma o K K^T))]^-1
//   U~ = A diag(beta) V,      W = A diag(beta e^g) K,      U = U~ - W h
//   O  = (e^g o Q) h + (Q K^T o Gamma) U,      h+ = e^{g_C} h + (e^{g_C - g} o K)^T U.
//
// Float32 safety: every exponent is a difference g_i - g_j with i >= j, or g_C - g_i, or g_i itself,
// so it is <= 0 and every exp is in [0, 1]; the masked (i < j) differences are replaced by 0
// before the exp, so no inf is ever formed; no decay is ever divided by another.

// All (B, H, chunks, C) or (B, H, chunks, C, C), from the log decays of the tiled sequence.
struct ChunkDecays {
  mlx::core::array within_chunk_decays;     // Gamma o tril_inclusive, (B, H, n, C, C)
  mlx::core::array decay_from_chunk_start;  // e^{g_i}, (B, H, n, C)
  mlx::core::array decay_to_chunk_end;      // e^{g_C - g_i}, (B, H, n, C)
  mlx::core::array whole_chunk_decay;       // e^{g_C}, (B, H, n)
};

// U~ and W of every chunk, and A itself. A is kept because the log-linear variant (E3, #29) weights
// the chunk's whole delta-rule matrix (Q K^T o Gamma) A diag(beta) per level, after the inverse, and
// that matrix cannot be recovered from U~.
struct ChunkLocalSolution {
  mlx::core::array pseudo_values;      // U~ = A diag(beta) V,      (B, H, n, C, d_v)
  mlx::core::array state_corrections;  // W  = A diag(beta e^g) K,  (B, H, n, C, d_k)
  mlx::core::array solve_matrix;       // A, unit lower-triangular, (B, H, n, C, C)
};

// log_decay_tiles (B, H, n, C) -> the decays above. Throws std::invalid_argument for a rank other than 4.
ChunkDecays chunk_decays(const mlx::core::array& log_decay_tiles, mlx::core::StreamOrDevice stream = {});

// key_tiles (B, H, n, C, d_k), value_tiles (B, H, n, C, d_v), write_strength_tiles (B, H, n, C).
// Throws std::invalid_argument for mismatched shapes.
ChunkLocalSolution solve_chunk_local(const mlx::core::array& key_tiles, const mlx::core::array& value_tiles,
                                     const mlx::core::array& write_strength_tiles, const ChunkDecays& decays,
                                     mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::gated_deltanet
