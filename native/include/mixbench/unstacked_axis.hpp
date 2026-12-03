#pragma once

#include <vector>

#include <mlx/mlx.h>

namespace mixbench {

// The inverse of mx::stack along one axis: entry k of the result is stacked[..., k, ...] with that
// axis removed. Sequential loops over chunks (the Gated DeltaNet state carriers) use it to walk a
// batched tensor one slice at a time; neither method owns it.
//
// Why not mx::split(stacked, extent, axis): from 10 pieces up, MLX 0.32.5 builds one Slice node per
// piece instead of one multi-output Split node, and each Slice's VJP writes its cotangent into a
// zero tensor the size of the WHOLE input (zeros_like + slice_update), after which autodiff adds the
// n full-size results together. The backward pass of an n-slice loop therefore moves n times the
// input, O(n^2) in the chunk count: one Gated DeltaNet layer at 64k tokens took longer than softmax
// attention. A single n-output custom_vjp is no cure either: every use of one output walks all n - 1
// siblings in MLX's graph traversal, again O(n^2). This helper splits into at most 9 pieces per
// node, the widest split MLX still builds as one Split primitive, and recurses; Split's VJP is one
// concatenate, so the backward pass moves each element once per tree level, log_9(n) levels in all.
// Forward values are views and gradients are concatenations, so results are bit-identical.
//
// Throws std::invalid_argument for an axis outside the array's rank. A zero-length axis gives an
// empty vector.
std::vector<mlx::core::array> unstack_along_axis(const mlx::core::array& stacked, int axis,
                                                 mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
