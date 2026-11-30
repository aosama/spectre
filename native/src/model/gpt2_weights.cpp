#include "mixbench/gpt2_weights.hpp"

#include <cctype>
#include <stdexcept>
#include <string>
#include <utility>

namespace mx = mlx::core;

namespace mixbench {

namespace {

bool is_attention_mask(const std::string& tensor_name) {
  return tensor_name.size() >= 10 && tensor_name.compare(tensor_name.size() - 10, 10, ".attn.bias") == 0;
}

bool is_all_digits(const std::string& text) {
  if (text.empty()) {
    return false;
  }
  for (const char character : text) {
    if (!std::isdigit(static_cast<unsigned char>(character))) {
      return false;
    }
  }
  return true;
}

bool parse_layer_remainder(const std::string& tensor_name, int& layer_index, std::string& remainder) {
  if (tensor_name.rfind("h.", 0) != 0) {
    return false;
  }
  const std::size_t dot_after_index = tensor_name.find('.', 2);
  if (dot_after_index == std::string::npos) {
    return false;
  }
  const std::string index_text = tensor_name.substr(2, dot_after_index - 2);
  if (!is_all_digits(index_text)) {
    return false;
  }
  layer_index = std::stoi(index_text);
  remainder = tensor_name.substr(dot_after_index + 1);
  return true;
}

std::string mixer_leaf(const std::string& hugging_face_leaf) {
  if (hugging_face_leaf == "attn.c_attn.weight") {
    return "mixer.qkv_weight";
  }
  if (hugging_face_leaf == "attn.c_attn.bias") {
    return "mixer.qkv_bias";
  }
  if (hugging_face_leaf == "attn.c_proj.weight") {
    return "mixer.output_weight";
  }
  if (hugging_face_leaf == "attn.c_proj.bias") {
    return "mixer.output_bias";
  }
  if (hugging_face_leaf == "mlp.c_fc.weight") {
    return "mlp.up_weight";
  }
  if (hugging_face_leaf == "mlp.c_fc.bias") {
    return "mlp.up_bias";
  }
  if (hugging_face_leaf == "mlp.c_proj.weight") {
    return "mlp.down_weight";
  }
  if (hugging_face_leaf == "mlp.c_proj.bias") {
    return "mlp.down_bias";
  }
  return "";
}

std::string parameter_name_for_hugging_face_key(const std::string& tensor_name) {
  if (tensor_name == "wte.weight") {
    return "token_embedding.weight";
  }
  if (tensor_name == "wpe.weight") {
    return "position_embedding.weight";
  }
  if (tensor_name == "ln_f.weight") {
    return "final_layer_norm.weight";
  }
  if (tensor_name == "ln_f.bias") {
    return "final_layer_norm.bias";
  }
  int layer_index = 0;
  std::string remainder;
  if (!parse_layer_remainder(tensor_name, layer_index, remainder)) {
    return "";
  }
  if (remainder == "ln_1.weight" || remainder == "ln_1.bias" || remainder == "ln_2.weight" ||
      remainder == "ln_2.bias") {
    return block_parameter_name(layer_index, remainder);
  }
  const std::string leaf = mixer_leaf(remainder);
  if (leaf.empty()) {
    return "";
  }
  return block_parameter_name(layer_index, leaf);
}

mx::array place_float_parameter(const mx::array& tensor, mx::StreamOrDevice stream) {
  if (!mx::issubdtype(tensor.dtype(), mx::floating)) {
    throw std::invalid_argument("Hugging Face weights must be floating point");
  }
  return mx::copy(mx::astype(tensor, mx::float32, stream), stream);
}

void require_rank_and_width(const mx::array& tensor, int rank, const std::string& parameter_name) {
  if (static_cast<int>(tensor.ndim()) != rank) {
    throw std::invalid_argument(parameter_name + " has rank " + std::to_string(tensor.ndim()) + ", expected " +
                                std::to_string(rank));
  }
}

}  // namespace

Gpt2Architecture read_gpt2_architecture(const NamedParameters& parameters, int head_count) {
  const auto token_embedding = parameters.find("token_embedding.weight");
  const auto position_embedding = parameters.find("position_embedding.weight");
  const auto first_up = parameters.find(block_parameter_name(0, "mlp.up_weight"));
  if (token_embedding == parameters.end() || position_embedding == parameters.end() || first_up == parameters.end()) {
    throw std::invalid_argument("imported GPT-2 is missing embeddings or the first MLP");
  }
  require_rank_and_width(token_embedding->second, 2, "token_embedding.weight");
  require_rank_and_width(position_embedding->second, 2, "position_embedding.weight");
  require_rank_and_width(first_up->second, 2, "blocks.0.mlp.up_weight");
  Gpt2Architecture architecture;
  architecture.vocabulary_size = token_embedding->second.shape(0);
  architecture.d_model = token_embedding->second.shape(1);
  architecture.context_length = position_embedding->second.shape(0);
  architecture.mlp_width = first_up->second.shape(1);
  architecture.head_count = head_count;
  if (position_embedding->second.shape(1) != architecture.d_model ||
      first_up->second.shape(0) != architecture.d_model) {
    throw std::invalid_argument("embedding and MLP widths disagree with d_model");
  }
  if (head_count < 1 || architecture.d_model % head_count != 0) {
    throw std::invalid_argument("head_count must be positive and divide d_model");
  }
  int layer_index = 0;
  while (parameters.find(block_parameter_name(layer_index, "ln_1.weight")) != parameters.end()) {
    ++layer_index;
  }
  if (layer_index == 0) {
    throw std::invalid_argument("imported GPT-2 has no transformer blocks");
  }
  architecture.layer_count = layer_index;
  return architecture;
}

namespace {

void require_block_tensors(const NamedParameters& parameters, const Gpt2Architecture& architecture) {
  const int d_model = architecture.d_model;
  const int mlp_width = architecture.mlp_width;
  for (int layer_index = 0; layer_index < architecture.layer_count; ++layer_index) {
    require_parameter(parameters, block_parameter_name(layer_index, "ln_1.weight"), {d_model});
    require_parameter(parameters, block_parameter_name(layer_index, "ln_1.bias"), {d_model});
    require_parameter(parameters, block_parameter_name(layer_index, "ln_2.weight"), {d_model});
    require_parameter(parameters, block_parameter_name(layer_index, "ln_2.bias"), {d_model});
    require_parameter(parameters, block_parameter_name(layer_index, "mlp.up_weight"), {d_model, mlp_width});
    require_parameter(parameters, block_parameter_name(layer_index, "mlp.up_bias"), {mlp_width});
    require_parameter(parameters, block_parameter_name(layer_index, "mlp.down_weight"), {mlp_width, d_model});
    require_parameter(parameters, block_parameter_name(layer_index, "mlp.down_bias"), {d_model});
    require_parameter(parameters, block_parameter_name(layer_index, "mixer.qkv_weight"), {d_model, 3 * d_model});
    require_parameter(parameters, block_parameter_name(layer_index, "mixer.qkv_bias"), {3 * d_model});
    require_parameter(parameters, block_parameter_name(layer_index, "mixer.output_weight"), {d_model, d_model});
    require_parameter(parameters, block_parameter_name(layer_index, "mixer.output_bias"), {d_model});
  }
  require_parameter(parameters, "final_layer_norm.weight", {d_model});
  require_parameter(parameters, "final_layer_norm.bias", {d_model});
}

}  // namespace

std::string block_parameter_name(int layer_index, const std::string& leaf_name) {
  return "blocks." + std::to_string(layer_index) + "." + leaf_name;
}

ImportedGpt2 import_hugging_face_gpt2(const NamedParameters& hugging_face_weights, int head_count,
                                       mx::StreamOrDevice stream) {
  ImportedGpt2 imported;
  for (const auto& [tensor_name, tensor] : hugging_face_weights) {
    if (is_attention_mask(tensor_name)) {
      continue;
    }
    const std::string parameter_name = parameter_name_for_hugging_face_key(tensor_name);
    if (parameter_name.empty()) {
      throw std::invalid_argument("unknown Hugging Face tensor '" + tensor_name + "'");
    }
    if (!imported.parameters.emplace(parameter_name, place_float_parameter(tensor, stream)).second) {
      throw std::invalid_argument("duplicate parameter '" + parameter_name + "'");
    }
  }
  imported.architecture = read_gpt2_architecture(imported.parameters, head_count);
  require_block_tensors(imported.parameters, imported.architecture);
  std::vector<mx::array> placed_parameters;
  placed_parameters.reserve(imported.parameters.size());
  for (const auto& [parameter_name, parameter] : imported.parameters) {
    placed_parameters.push_back(parameter);
  }
  mx::eval(placed_parameters);
  return imported;
}

}  // namespace mixbench
