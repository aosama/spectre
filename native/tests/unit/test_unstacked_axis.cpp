// unstack_along_axis replaces mx::split(x, n, axis) in the chunk carriers because the wide split's
// backward pass is O(n^2). These pin the slices themselves, the gradient, and the graph shape that
// keeps the backward pass linear.
#include "mixbench/unstacked_axis.hpp"

#include <gtest/gtest.h>
#include <mlx/primitives.h>

#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class UnstackedAxis : public support::DeviceTest {};

constexpr int kLeadingWidth = 2;
constexpr int kTrailingWidth = 3;

// (2, extent, 3) with entries 1, 2, 3, ... so every slice holds distinct values.
mx::array counting_tensor(int extent, const mx::Device& device) {
  std::vector<float> counting_entries(static_cast<std::size_t>(kLeadingWidth) * extent * kTrailingWidth);
  std::iota(counting_entries.begin(), counting_entries.end(), 1.0f);
  return support::to_device_array(counting_entries, {kLeadingWidth, extent, kTrailingWidth}, device);
}

void expect_slices_match_take(const mx::array& stacked, int extent, const mx::Device& device) {
  const std::vector<mx::array> slices = mixbench::unstack_along_axis(stacked, 1, device);
  ASSERT_EQ(slices.size(), static_cast<std::size_t>(extent));
  for (int slice_index = 0; slice_index < extent; ++slice_index) {
    EXPECT_EQ(slices[slice_index].shape(), (mx::Shape{kLeadingWidth, kTrailingWidth}));
    EXPECT_EQ(support::to_host_floats(slices[slice_index]),
              support::to_host_floats(mx::take(stacked, mx::array(slice_index), 1, device)))
        << "slice " << slice_index << " of " << extent;
  }
}

// Number of nodes in the graph behind `root` whose primitive has the given name.
int count_primitives_named(const mx::array& root, const std::string& primitive_name) {
  std::unordered_set<std::uintptr_t> visited_ids;
  std::vector<mx::array> pending_nodes{root};
  int matching_node_count = 0;
  while (!pending_nodes.empty()) {
    const mx::array node = pending_nodes.back();
    pending_nodes.pop_back();
    if (!visited_ids.insert(node.id()).second || !node.has_primitive()) continue;
    if (primitive_name == node.primitive().name()) ++matching_node_count;
    pending_nodes.insert(pending_nodes.end(), node.inputs().begin(), node.inputs().end());
  }
  return matching_node_count;
}

// d/dx of sum_k (k + 1) * sum(slice_k): every entry of slice k gets k + 1.
mx::array weighted_slice_sum_gradient(const mx::array& stacked) {
  const auto weighted_slice_sum = [](const std::vector<mx::array>& primals) {
    const std::vector<mx::array> slices = mixbench::unstack_along_axis(primals[0], 1);
    mx::array total = mx::array(0.0f);
    for (std::size_t slice_index = 0; slice_index < slices.size(); ++slice_index) {
      total = mx::add(total, mx::multiply(mx::sum(slices[slice_index]), mx::array(static_cast<float>(slice_index + 1))));
    }
    return std::vector<mx::array>{total};
  };
  return mx::vjp(weighted_slice_sum, {stacked}, {mx::array(1.0f)}).second[0];
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(UnstackedAxis);

TEST_P(UnstackedAxis, should_return_every_slice_in_order_for_an_axis_wider_than_one_split_node) {
  expect_slices_match_take(counting_tensor(100, GetParam()), 100, GetParam());
}

TEST_P(UnstackedAxis, should_return_every_slice_at_the_widest_single_split_and_one_past_it) {
  expect_slices_match_take(counting_tensor(9, GetParam()), 9, GetParam());
  expect_slices_match_take(counting_tensor(10, GetParam()), 10, GetParam());
}

TEST_P(UnstackedAxis, should_squeeze_a_length_one_axis_into_one_slice) {
  expect_slices_match_take(counting_tensor(1, GetParam()), 1, GetParam());
}

TEST_P(UnstackedAxis, should_return_no_slices_for_an_empty_axis) {
  EXPECT_TRUE(mixbench::unstack_along_axis(mx::zeros({kLeadingWidth, 0, kTrailingWidth}), 1, GetParam()).empty());
}

TEST_P(UnstackedAxis, should_accept_a_negative_axis) {
  const mx::array stacked = counting_tensor(12, GetParam());
  const std::vector<mx::array> slices = mixbench::unstack_along_axis(stacked, -1, GetParam());
  ASSERT_EQ(slices.size(), static_cast<std::size_t>(kTrailingWidth));
  EXPECT_EQ(support::to_host_floats(slices[2]), support::to_host_floats(mx::take(stacked, mx::array(2), 2, GetParam())));
}

TEST_P(UnstackedAxis, should_reject_an_axis_outside_the_rank) {
  const mx::array stacked = counting_tensor(4, GetParam());
  EXPECT_THROW(mixbench::unstack_along_axis(stacked, 3, GetParam()), std::invalid_argument);
  EXPECT_THROW(mixbench::unstack_along_axis(stacked, -4, GetParam()), std::invalid_argument);
}

TEST_P(UnstackedAxis, should_route_each_slice_cotangent_back_to_its_own_entries) {
  constexpr int kExtent = 37;
  const mx::array gradient = weighted_slice_sum_gradient(counting_tensor(kExtent, GetParam()));
  std::vector<float> expected_gradient;
  for (int leading_index = 0; leading_index < kLeadingWidth; ++leading_index) {
    for (int slice_index = 0; slice_index < kExtent; ++slice_index) {
      expected_gradient.insert(expected_gradient.end(), kTrailingWidth, static_cast<float>(slice_index + 1));
    }
  }
  EXPECT_EQ(support::to_host_floats(gradient), expected_gradient);
}

TEST_P(UnstackedAxis, should_build_a_backward_graph_without_full_size_slice_scatters) {
  // The quadratic signature of mx::split(x, n, axis) for n >= 10: one SliceUpdate into a zero tensor
  // of the whole input per slice. The unstacked form's backward pass is concatenations only.
  const mx::array gradient = weighted_slice_sum_gradient(counting_tensor(200, GetParam()));
  EXPECT_EQ(count_primitives_named(gradient, "SliceUpdate"), 0);
  EXPECT_GT(count_primitives_named(gradient, "Concatenate"), 0);
}
