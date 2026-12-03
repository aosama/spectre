#pragma once

#include <string>
#include <vector>

#include <mlx/mlx.h>

#include "mixbench/named_parameters.hpp"

namespace mixbench {

// Pieces every optimizer step needs, whatever its loss: the trainer's
// cross-entropy and each distillation stage split the model into trainable and
// frozen tensors, differentiate one micro-batch at a time and average.

// `parameters` without `trainable_names`. Loss closures capture this by handle
// and receive the trainable tensors as arguments, so value_and_grad sees them once.
NamedParameters frozen_parameters(const NamedParameters& parameters, const std::vector<std::string>& trainable_names);

// The tensors named, in that order: the primals for value_and_grad.
std::vector<mlx::core::array> trainable_values(const NamedParameters& parameters,
                                               const std::vector<std::string>& trainable_names);

// accumulated += gradients / divisor, element-wise. An empty `accumulated`
// starts the sum. Dividing each micro-batch before adding keeps the average in
// range for long accumulations, and is the order the parity fixtures were made with.
void add_scaled_gradient(std::vector<mlx::core::array>& accumulated, const std::vector<mlx::core::array>& gradients,
                         float divisor, mlx::core::StreamOrDevice stream = {});

// Evaluates a scalar and copies it to the host.
float read_scalar_float(const mlx::core::array& scalar);

}  // namespace mixbench
