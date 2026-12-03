#pragma once

namespace mixbench::log_linear_gated_deltanet {

// The Fenwick (hierarchical) partition of a token's past used by log-linear attention
// (arXiv:2506.04761, Sec. 3). With 0-indexed tokens, query position t and source position s <= t:
//   level 0 holds s = t alone;
//   for s < t the level is bit_length(t XOR s): t and s agree above that bit and differ at it.
// Level l >= 1 is non-empty only when bit l-1 of t is set, and then holds 2^(l-1) tokens. Plain
// integer arithmetic: the test oracle partitions by the paper's greedy lowest-set-bit subtraction
// instead, so the two cannot share a mistake.

// Number of binary digits of value (0 for 0). Throws std::invalid_argument for a negative value.
int bit_length(int value);

// Index of the lowest set bit of a positive value (0 for odd values). Throws std::invalid_argument
// for value <= 0, which has no set bit.
int lowest_set_bit(int value);

// The level of source position source_position in the past of query_position. Throws
// std::invalid_argument for a negative position or a source after the query.
int fenwick_level(int query_position, int source_position);

// Levels a sequence of token_count tokens can reach: bit_length(token_count - 1) + 1, so 11 at 1024,
// 17 at 65536, and 1 for a single token. Throws std::invalid_argument for token_count < 1.
int level_count_for_length(int token_count);

bool is_power_of_two(int value);

// log2 of a positive power of two. Throws std::invalid_argument for anything else.
int log2_of_power_of_two(int value);

}  // namespace mixbench::log_linear_gated_deltanet
