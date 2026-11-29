// GPU-pending diagnostic for T1.3 (do NOT run while the owner is using the GPU).
// Recomputes each stage of the v1 gate for the failing randomized case on CPU and GPU and
// prints the largest absolute and relative difference per stage, so the first stage where the
// devices diverge identifies the cause (precision-sized vs structural).
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include <mlx/mlx.h>
namespace mx = mlx::core;

static std::vector<float> normal_values(size_t count, unsigned seed, float scale) {
  std::mt19937 engine(seed); std::normal_distribution<float> normal(0.f, 1.f);
  std::vector<float> values(count); for (auto& v : values) v = normal(engine) * scale; return values;
}
static std::vector<float> host(const mx::array& a) {
  mx::array c = mx::contiguous(mx::astype(a, mx::float32)); mx::eval(c);
  return std::vector<float>(c.data<float>(), c.data<float>() + c.size());
}
struct Stages { std::vector<std::pair<const char*, std::vector<float>>> named; };
static Stages run(const mx::Device& device) {
  const int H = 3, M = 4, d = 8, hid = 16, F = 17;
  auto arr = [&](size_t n, unsigned seed, float scale, mx::Shape shape) {
    auto v = normal_values(n, seed, scale); return mx::copy(mx::array(v.begin(), shape, mx::float32), device); };
  mx::array pooled = arr(H*M*d, 10, 1.f, {H,M,d});
  mx::array ln_w = mx::add(arr(H*d, 11, 0.2f, {H,d}), mx::array(1.0f)), ln_b = arr(H*d, 12, 0.2f, {H,d});
  mx::array w1 = arr(H*d*hid, 13, 0.5f, {H,d,hid}), b1 = arr(H*hid, 14, 0.3f, {H,hid});
  mx::array w2 = arr(H*hid*2*F, 15, 0.5f, {H,hid,2*F}), b2 = arr(H*2*F, 16, 0.5f, {H,2*F});
  mx::array mrb = arr(H*F, 17, 0.1f, {H,F});
  Stages s; auto s_ = device;
  auto mean = mx::mean(pooled, -1, true, s_); auto cen = mx::subtract(pooled, mean, s_);
  auto var = mx::mean(mx::square(cen, s_), -1, true, s_);
  auto norm = mx::multiply(cen, mx::rsqrt(mx::add(var, mx::array(1e-5f), s_), s_), s_);
  auto ln = mx::add(mx::multiply(norm, mx::expand_dims(ln_w, 1, s_), s_), mx::expand_dims(ln_b, 1, s_), s_);
  s.named.push_back({"layer_norm", host(ln)});
  auto pre = mx::add(mx::matmul(ln, w1, s_), mx::expand_dims(b1, 1, s_), s_);
  s.named.push_back({"hidden_pre_activation", host(pre)});
  const float c = std::sqrt(2.0f / float(M_PI));
  auto cubed = mx::multiply(pre, mx::square(pre, s_), s_);
  auto inner = mx::multiply(mx::array(c), mx::add(pre, mx::multiply(mx::array(0.044715f), cubed, s_), s_), s_);
  auto act = mx::multiply(mx::multiply(mx::array(0.5f), pre, s_), mx::add(mx::array(1.0f), mx::tanh(inner, s_), s_), s_);
  s.named.push_back({"gelu_tanh", host(act)});
  auto logits = mx::add(mx::matmul(act, w2, s_), mx::expand_dims(b2, 1, s_), s_);
  s.named.push_back({"logits", host(logits)});
  auto re = mx::slice(logits, {0,0,0}, {H,M,2*F}, {1,1,2}, s_), im = mx::slice(logits, {0,0,1}, {H,M,2*F}, {1,1,2}, s_);
  s.named.push_back({"real_slice", host(re)}); s.named.push_back({"imag_slice", host(im)});
  auto sq = mx::add(mx::square(re, s_), mx::square(im, s_), s_);
  auto mag = mx::sqrt(sq, s_);
  s.named.push_back({"magnitude", host(mag)});
  auto shifted = mx::add(mag, mx::expand_dims(mrb, 1, s_), s_);
  s.named.push_back({"shifted_magnitude", host(shifted)});
  auto scale = mx::where(mx::greater(shifted, mx::array(0.f), s_), mx::divide(shifted, mag, s_), mx::array(0.f), s_);
  s.named.push_back({"modrelu_scale", host(scale)});
  s.named.push_back({"out_real", host(mx::multiply(re, scale, s_))});
  s.named.push_back({"out_imag", host(mx::multiply(im, scale, s_))});
  return s;
}
int main() {
  Stages cpu = run(mx::Device(mx::Device::cpu)), gpu = run(mx::Device(mx::Device::gpu));
  for (size_t i = 0; i < cpu.named.size(); ++i) {
    const auto& a = cpu.named[i].second; const auto& b = gpu.named[i].second;
    double worst_abs = 0, worst_rel = 0, peak = 0; size_t worst_index = 0;
    for (size_t k = 0; k < a.size(); ++k) {
      double diff = std::abs(a[k] - b[k]); peak = std::max(peak, (double)std::abs(a[k]));
      if (diff > worst_abs) { worst_abs = diff; worst_index = k; }
      worst_rel = std::max(worst_rel, diff / (1e-6 + std::abs(a[k])));
    }
    std::cout << cpu.named[i].first << ": max|abs diff| " << worst_abs << " at " << worst_index
              << " (peak value " << peak << ", max rel " << worst_rel << ")\n";
  }
}
// Build (after the GPU is free), from native/:
//   MLX=$HOME/.local/mlx-0.32.5; clang++ -std=c++20 -I $MLX/include <this file> -L$MLX/lib -lmlx -Wl,-rpath,$MLX/lib -o gate_stage_probe
