#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/parameter_roles.hpp"

namespace mx = mlx::core;

namespace {

mixbench::NamedParameters role_sample_parameters() {
  mixbench::NamedParameters parameters;
  for (const char* parameter_name :
       {"blocks.0.mixer.qkv_weight", "blocks.0.mixer.feature_map_query", "blocks.1.mixer.qkv_weight",
        "blocks.0.mlp.up_weight", "token_embedding.weight"}) {
    parameters.emplace(parameter_name, mx::zeros({2, 2}, mx::float32));
  }
  return parameters;
}

std::vector<std::string> names_in_group(const std::vector<mixbench::GroupedParameterName>& grouped_names,
                                        std::size_t group_index) {
  std::vector<std::string> group_names;
  for (const mixbench::GroupedParameterName& grouped : grouped_names) {
    if (grouped.group_index == group_index) {
      group_names.push_back(grouped.parameter_name);
    }
  }
  return group_names;
}

}  // namespace

TEST(ParameterRoles, should_match_the_role_keywords_and_globs) {
  EXPECT_TRUE(mixbench::parameter_matches_selector("blocks.3.mixer.qkv_weight", "mixer"));
  EXPECT_FALSE(mixbench::parameter_matches_selector("blocks.3.mlp.up_weight", "mixer"));
  EXPECT_TRUE(mixbench::parameter_matches_selector("blocks.3.mlp.up_weight", "backbone"));
  EXPECT_TRUE(mixbench::parameter_matches_selector("token_embedding.weight", "all"));
  EXPECT_TRUE(mixbench::parameter_matches_selector("blocks.11.mixer.feature_map_query", "blocks.*.mixer.feature_map_*"));
  EXPECT_FALSE(mixbench::parameter_matches_selector("blocks.11.mixer.qkv_weight", "blocks.*.mixer.feature_map_*"));
  EXPECT_TRUE(mixbench::parameter_matches_selector("token_embedding.weight", "token_embedding.weight"));
  EXPECT_FALSE(mixbench::parameter_matches_selector("token_embedding.weight", "token_embedding"));
  EXPECT_TRUE(mixbench::parameter_matches_selector("a.b", "*"));
  EXPECT_TRUE(mixbench::parameter_matches_selector("aXbXc", "a*b*c"));
}

TEST(ParameterRoles, should_give_each_parameter_to_the_first_group_that_selects_it_in_map_order) {
  const std::vector<mixbench::ParameterGroupSelection> groups = {
      {"feature_maps", {"blocks.*.mixer.feature_map_*"}}, {"mixer", {"mixer"}}};
  const std::vector<mixbench::GroupedParameterName> grouped_names =
      mixbench::assign_parameter_groups(role_sample_parameters(), groups);
  EXPECT_EQ(names_in_group(grouped_names, 0), (std::vector<std::string>{"blocks.0.mixer.feature_map_query"}));
  EXPECT_EQ(names_in_group(grouped_names, 1),
            (std::vector<std::string>{"blocks.0.mixer.qkv_weight", "blocks.1.mixer.qkv_weight"}));
  ASSERT_EQ(grouped_names.size(), 3u);
  EXPECT_EQ(grouped_names[0].parameter_name, "blocks.0.mixer.feature_map_query") << "map order, not group order";
}

TEST(ParameterRoles, should_leave_unselected_parameters_frozen_and_reproduce_the_cotraining_defaults) {
  const std::vector<mixbench::ScaledLearningRateGroup> frozen_backbone =
      mixbench::default_scaled_learning_rate_groups(false);
  ASSERT_EQ(frozen_backbone.size(), 1u);
  EXPECT_EQ(mixbench::assign_parameter_groups(role_sample_parameters(), {frozen_backbone[0].selection}).size(), 3u);
  const std::vector<mixbench::ScaledLearningRateGroup> cotraining = mixbench::default_scaled_learning_rate_groups(true);
  ASSERT_EQ(cotraining.size(), 2u);
  EXPECT_EQ(cotraining[1].selection.selectors, (std::vector<std::string>{"backbone"}));
  EXPECT_EQ(static_cast<float>(cotraining[1].learning_rate_scale), 1.0f / 30.0f)
      << "must equal the old float constant bit for bit, or co-training runs change";
  EXPECT_EQ(cotraining[0].learning_rate_scale, 1.0);
}

TEST(ParameterRoles, should_reject_a_selector_that_matches_nothing_and_a_group_that_owns_nothing) {
  EXPECT_THROW(mixbench::assign_parameter_groups(role_sample_parameters(), {{"typo", {"blocks.*.mixr.*"}}}),
               std::invalid_argument);
  EXPECT_THROW(mixbench::assign_parameter_groups(role_sample_parameters(), {{"all", {"all"}}, {"mixer", {"mixer"}}}),
               std::invalid_argument);
  EXPECT_THROW(mixbench::assign_parameter_groups(role_sample_parameters(), {}), std::invalid_argument);
}
