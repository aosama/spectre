#pragma once

#include <mlx/mlx.h>

namespace mixbench {

// The sum of every element of `values`, accumulated on the host in double.
// Shared by perplexity, distillation validation and the probes, which all add
// up per-token losses or per-query hits across a whole split: a float32 device
// sum of a few hundred thousand NLL terms keeps only ~7 significant digits and
// stops counting hits exactly past 2^24. Any real or boolean dtype is accepted
// (converted to float32 first); the array is made contiguous before it is read
// on the host, because data<T>() ignores strides.
double host_sum(const mlx::core::array& values, mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
