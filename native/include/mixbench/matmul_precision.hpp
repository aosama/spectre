#pragma once

namespace mixbench {

// How MLX computes float32 matrix products on the GPU.
// On GPUs with matrix units (Apple M5 and later), MLX's default rounds float32
// matmul inputs to TF32 (about 10 mantissa bits): measured relative error is
// ~8e-4 of the largest output against ~1e-7 on the CPU, at every shape tried.
// That alone breaks parity with the Python reference (atol 1e-4) and the
// finite-difference gradient gate, so research runs default to Float32.
// TensorFloat32 is an explicit opt-in for runs that trade precision for speed.
enum class MatmulPrecision { Float32, TensorFloat32 };

// Sets the process-wide MLX setting. It is global (MLX keeps one config table),
// so call it once at start-up, before any matmul is evaluated.
// Throws std::invalid_argument for a value outside the enum.
void apply_matmul_precision(MatmulPrecision precision);

// The setting MLX will use for the next GPU matmul.
MatmulPrecision current_matmul_precision();

}  // namespace mixbench
