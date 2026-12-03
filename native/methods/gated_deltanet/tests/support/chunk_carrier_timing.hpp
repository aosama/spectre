#pragma once

// Shared by the carrier performance tests (E2's single state, E3's Fenwick set): time one forward +
// backward pass of an InterChunkStateCarrier alone, on random chunk terms, so a superlinear cost in
// the chunk count shows up without the batched chunk-local work diluting it.
#include <mlx/mlx.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <iostream>
#include <limits>
#include <vector>

#include "mixbench/gated_deltanet/inter_chunk_state_carrier.hpp"

namespace mixbench::gated_deltanet::testing {

// Small heads and widths keep each chunk's matmuls cheap, so the timing is dominated by how the
// loop over chunks scales, which is what the tests guard.
struct CarrierTimingShape {
  int batch_size = 1;
  int head_count = 2;
  int chunk_length = 16;
  int key_width = 16;
  int value_width = 16;
};

inline ChunkStateTerms random_chunk_state_terms(const CarrierTimingShape& shape, int chunk_count, mlx::core::Device device) {
  namespace mx = mlx::core;
  const mx::array transition_scale(0.1f);  // keeps the carried state bounded over a thousand chunks
  ChunkStateTerms terms{
      mx::random::normal({shape.batch_size, shape.head_count, chunk_count, shape.chunk_length, shape.key_width},
                         mx::float32, 0.0f, 1.0f, mx::random::key(11), device),
      mx::multiply(mx::random::normal({shape.batch_size, shape.head_count, chunk_count, shape.key_width, shape.key_width},
                                      mx::float32, 0.0f, 1.0f, mx::random::key(12), device),
                   transition_scale, device),
      mx::random::normal({shape.batch_size, shape.head_count, chunk_count, shape.key_width, shape.value_width},
                         mx::float32, 0.0f, 1.0f, mx::random::key(13), device)};
  mx::eval(terms.effective_queries, terms.state_transitions, terms.state_writes);
  return terms;
}

// Fastest of timed_run_count forward + backward passes (after one warm-up), in seconds. The
// minimum, not the mean, because other processes share this machine and only ever add time.
inline double fastest_forward_backward_seconds(const InterChunkStateCarrier& carrier, const ChunkStateTerms& terms,
                                               mlx::core::Device device, int timed_run_count) {
  namespace mx = mlx::core;
  const std::function<std::vector<mx::array>(const std::vector<mx::array>&)> carried_total =
      [&carrier, device](const std::vector<mx::array>& term_arrays) {
        const CarriedReadout readout = carrier.carry(ChunkStateTerms{term_arrays[0], term_arrays[1], term_arrays[2]}, device);
        return std::vector<mx::array>{
            mx::add(mx::sum(readout.inter_chunk_outputs, device), mx::sum(readout.final_state, device), device)};
      };
  const std::vector<mx::array> primals{terms.effective_queries, terms.state_transitions, terms.state_writes};
  double fastest_seconds = std::numeric_limits<double>::infinity();
  for (int run_index = 0; run_index <= timed_run_count; ++run_index) {
    const auto started_at = std::chrono::steady_clock::now();
    const auto [carried_totals, term_gradients] = mx::vjp(carried_total, primals, {mx::array(1.0f)});
    mx::eval(term_gradients);
    const double run_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started_at).count();
    if (run_index > 0) fastest_seconds = std::min(fastest_seconds, run_seconds);  // run 0 is the warm-up
  }
  return fastest_seconds;
}

inline void report_doubling(const char* carrier_name, int chunk_count, double seconds_at_chunk_count,
                            double seconds_at_double) {
  std::cout << "[performance] " << carrier_name << " forward+backward: " << chunk_count << " chunks "
            << seconds_at_chunk_count << " s, " << 2 * chunk_count << " chunks " << seconds_at_double
            << " s, ratio " << seconds_at_double / seconds_at_chunk_count << "\n";
}

}  // namespace mixbench::gated_deltanet::testing
