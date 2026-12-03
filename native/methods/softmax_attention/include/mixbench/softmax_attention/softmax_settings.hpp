#pragma once

#include <string>

namespace mixbench::softmax_attention {

// E0.2 (#25): where the softmax mixer's attention tensors come from. `pretrained` keeps GPT-2's own
// (the control and the zero-shot baseline); `random_normal` throws them away and draws fresh
// projections, so a run measures what the training protocol alone can recover with a perfect
// mixer class.
enum class AttentionInitialization { Pretrained, RandomNormal };

struct SoftmaxMethodSettings {
  AttentionInitialization initialization = AttentionInitialization::Pretrained;
  // Selects the random draw. Layer index and tensor are mixed in, so layers never share values.
  unsigned seed = 0;
};

// Parses the text of `methods.softmax`:
//   attention_initialization: pretrained | random_normal   (required)
//   seed: <non-negative integer>                           (optional, default 0)
// Throws std::invalid_argument naming the offending key for a missing, unknown or malformed entry.
SoftmaxMethodSettings parse_softmax_method_section(const std::string& section_yaml);

}  // namespace mixbench::softmax_attention
