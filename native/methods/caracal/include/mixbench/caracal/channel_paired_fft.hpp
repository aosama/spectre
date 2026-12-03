#pragma once

#include <mlx/mlx.h>

namespace mixbench::caracal {

// Real FFTs along the last axis of (..., C, N) rows, laid out so that rows with
// different leading indices (everything before the channel axis C) never share
// any arithmetic, on CPU or GPU. Two channels of one leading index may share
// rounding; for the blocked convolution that is one block of one sequence, so
// whatever they share covers the same positions and cannot carry the future
// into the past.
//
// Why this is needed: MLX's Metal real FFT (MLX 0.32.5) packs two real rows x
// and y into one complex FFT of x + iy and separates them afterwards
// (mlx/backend/metal/fft.cpp: "We can perform 2 RFFTs at once so the batch size
// is halved"; kernels/fft/readwrite.h: ReadWriter<float, float2>::load reads
// rows batch_idx and batch_idx + n, ReadWriter<float2, float>::load likewise).
// The shared FFT's rounding is about float32 epsilon times the larger row, so a
// large row moves its partner. Partners are rows 2m and 2m + 1 of the buffer the
// kernel reads; when the FFT axis is not already unit-stride, fft_op first copies
// the input with that axis innermost and the other axes in order 0, 1, ...
// fastest first, so for (1, blocks, 2s, D) along axis 2 block i was paired with
// block i + 1 and later inputs leaked into earlier outputs on GPU only.
//
// How: the input is made row-contiguous with the FFT axis last, so the kernel
// reads it as is and row 2m pairs with row 2m + 1, the next channel of the same
// leading index; an odd channel count gets one zero channel so no pair crosses
// a leading index. This keeps the packed real FFT's speed. Measured at
// L = 1024, D = 768 (Debug build): an unpacked complex-to-complex FFT made the
// whole blocked convolution 3.6x slower on CPU; this layout leaves the band
// FFTs about 0.6-0.8x the old time on GPU (no strided copy before the kernel)
// and about 1.13x on CPU.

// The fft_length / 2 + 1 bins (complex64) of each float32 row of `channel_rows`
// (..., C, N), zero-padded to fft_length as mx::fft::rfft does.
// Throws std::invalid_argument unless the rows are float32 with ndim >= 2 and
// fft_length >= N (a truncating FFT would reintroduce the cross-row copy).
mlx::core::array channel_paired_rfft(const mlx::core::array& channel_rows, int fft_length,
                                     mlx::core::StreamOrDevice stream = {});

// The float32 rows (..., C, fft_length) whose half spectra are `channel_spectra`
// (..., C, fft_length / 2 + 1), as mx::fft::irfft computes them.
// Throws std::invalid_argument unless the spectra are complex64 with ndim >= 2
// and exactly fft_length / 2 + 1 bins.
mlx::core::array channel_paired_irfft(const mlx::core::array& channel_spectra, int fft_length,
                                      mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::caracal
