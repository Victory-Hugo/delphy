#include "api.h"

#include <ranges>
#include <sstream>

#include "absl/strings/str_format.h"

#include "calibration.h"
#include "run.h"
#include "site_partition.h"
#include "sequence.h"
#include "dates.h"
#include "newick.h"
#include "generic_tree_prober.h"
#include "site_states_tree_prober.h"
#include "ancestral_tree_prober.h"
#include "whole_tree_prober.h"
#include "phylo_tree_calc.h"

namespace delphy {

static auto to_real_seq_letter(api::RealSeqLetter c) -> Real_seq_letter {
  switch (c) {
    case api::RealSeqLetter_A: return Real_seq_letter::A;
    case api::RealSeqLetter_C: return Real_seq_letter::C;
    case api::RealSeqLetter_G: return Real_seq_letter::G;
    case api::RealSeqLetter_T: return Real_seq_letter::T;
    default: throw std::invalid_argument("c");
  }
}

static auto to_api_real_seq_letter(Real_seq_letter c) -> api::RealSeqLetter {
  switch (c) {
    case Real_seq_letter::A: return api::RealSeqLetter_A;
    case Real_seq_letter::C: return api::RealSeqLetter_C;
    case Real_seq_letter::G: return api::RealSeqLetter_G;
    case Real_seq_letter::T: return api::RealSeqLetter_T;
    default: throw std::invalid_argument("c");
  }
}

auto phylo_tree_to_api_tree(const Phylo_tree& tree) -> flatbuffers::DetachedBuffer {
  auto num_muts = 0;
  auto num_missation_intervals = 0;
  for (const auto& node : index_order_traversal(tree)) {
    num_muts += std::ssize(tree.at(node).mutations);
    num_missation_intervals += tree.at(node).missations.intervals.num_intervals();
  }

  // Make initial buffer size large enough to avoid reallocations later
  auto fbb = flatbuffers::FlatBufferBuilder{
    1024
    + sizeof(api::Node) * std::ssize(tree)
    + sizeof(api::Mutation) * num_muts
    + sizeof(api::MissationInterval) * num_missation_intervals
    + sizeof(api::RealSeqLetter) * tree.num_sites()
  };
  
  auto api_ref_seq = fbb.CreateVector(tree.ref_sequence).o;  // .o = Work around small typing glitch in gen'd code

  auto out_mutation = (api::Mutation*){nullptr};
  auto api_mutations = fbb.CreateUninitializedVectorOfStructs(num_muts, &out_mutation);

  auto out_missation_interval = (api::MissationInterval*){nullptr};
  auto api_missation_intervals = fbb.CreateUninitializedVectorOfStructs(
      num_missation_intervals, &out_missation_interval);

  auto out_node = (api::Node*){nullptr};
  auto api_nodes = fbb.CreateUninitializedVectorOfStructs(std::ssize(tree), &out_node);

  for (auto node = Node_index{0}; node != std::ssize(tree); ++node) {
    *out_node = api::Node{
      tree.at(node).parent,
      tree.at(node).is_tip() ? -1 : tree.at(node).left_child(),
      tree.at(node).is_tip() ? -1 : tree.at(node).right_child(),
      static_cast<float>(tree.at(node).t)};
    ++out_node;

    for (const auto& m : tree.at(node).mutations) {
      *out_mutation = api::Mutation{
        node,
        m.site,
        to_api_real_seq_letter(m.from),
        to_api_real_seq_letter(m.to),
        static_cast<float>(m.t)};
      ++out_mutation;
    }

    auto by_start = [](const Site_interval& r) { return r.first; };
    CHECK(std::ranges::is_sorted(tree.at(node).missations.intervals, {}, by_start));
    for (const auto& [start, end] : tree.at(node).missations.intervals) {
      *out_missation_interval = api::MissationInterval{
        node,
        start,
        end
      };
      ++out_missation_interval;
    }
  }

  auto api_tree = api::CreateTree(fbb, api_nodes, api_mutations, api_missation_intervals, api_ref_seq, tree.root);

  fbb.FinishSizePrefixed(api_tree);

  return fbb.Release();
}

auto phylo_tree_to_api_tree_info(const Phylo_tree& tree) -> flatbuffers::DetachedBuffer {
  auto fbb = flatbuffers::FlatBufferBuilder{};

  auto node_infos = std::vector<flatbuffers::Offset<api::NodeInfo>>{};

  for (const auto& node : index_order_traversal(tree)) {
    auto api_name = fbb.CreateString(tree.at(node).name);

    auto builder = api::NodeInfoBuilder{fbb};
    builder.add_name(api_name);
    if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
      builder.add_has_uncertain_t(true);
      builder.add_t_min(tree.at(node).t_min);
      builder.add_t_max(tree.at(node).t_max);
    }
    auto node_info = builder.Finish();
    
    node_infos.push_back(node_info);
  }

  auto api_node_infos = fbb.CreateVector(node_infos);
  auto api_tree_info = api::CreateTreeInfo(fbb, api_node_infos);

  fbb.FinishSizePrefixed(api_tree_info);
  return fbb.Release();
}

auto api_tree_and_tree_info_to_phylo_tree(const uint8_t* tree_fb, const uint8_t* tree_info_fb) -> Phylo_tree {
  auto api_tree = flatbuffers::GetSizePrefixedRoot<api::Tree>(tree_fb);
  auto api_tree_info = flatbuffers::GetSizePrefixedRoot<api::TreeInfo>(tree_info_fb);

  auto num_nodes = static_cast<Node_index>(api_tree->nodes()->size());
  CHECK_EQ(num_nodes, std::ssize(*api_tree_info->node_infos()));
  
  auto tree = Phylo_tree{num_nodes};
  
  tree.ref_sequence.reserve(api_tree->ref_seq()->size());
  for (auto c : *api_tree->ref_seq()) {
    tree.ref_sequence.push_back(to_real_seq_letter(api::EnumValuesRealSeqLetter()[c]));
  }

  for (auto node = Node_index{0}; node != num_nodes; ++node) {
    auto api_node = api_tree->nodes()->Get(node);
    auto api_node_info = api_tree_info->node_infos()->Get(node);
    tree.at(node).name = api_node_info->name()->str();
    tree.at(node).parent = api_node->parent();
    if (api_node->left_child() == k_no_node && api_node->right_child() == k_no_node) {
      tree.at(node).children = {};
    } else {
      tree.at(node).children = {api_node->left_child(), api_node->right_child()};
    }
    tree.at(node).t = api_node->t();
    if (tree.at(node).is_tip()) {
      if (api_node_info->has_uncertain_t()) {
        tree.at(node).t_min = api_node_info->t_min();
        tree.at(node).t_max = api_node_info->t_max();
      } else {
        tree.at(node).t_min = tree.at(node).t;
        tree.at(node).t_max = tree.at(node).t;
      }
    } else {
      tree.at(node).t_min = -std::numeric_limits<float>::max();
      tree.at(node).t_max = +std::numeric_limits<float>::max();
    }
  }

  for (const auto& api_mutation : *api_tree->mutations()) {
    auto branch = api_mutation->branch();
    tree.at(branch).mutations.emplace_back(to_real_seq_letter(api_mutation->from()),
                                           api_mutation->site(),
                                           to_real_seq_letter(api_mutation->to()),
                                           api_mutation->t());
  }

  for (const auto& api_missation_interval : *api_tree->missation_intervals()) {
    auto branch = api_missation_interval->branch();
    tree.at(branch).missations.intervals.insert({
        api_missation_interval->start_site(),
        api_missation_interval->end_site()});
  }

  tree.root = api_tree->root_node();

  fix_up_missations(tree);  // Fill in from_states wherever they differ from the reference sequence

  return tree;
}

auto api_to_skygrid_pop_model_type(api::SkygridType api_type) -> Skygrid_pop_model::Type {
  switch (api_type) {
    case api::SkygridType_Staircase:
      return Skygrid_pop_model::Type::k_staircase;
    case api::SkygridType_LogLinear:
      return Skygrid_pop_model::Type::k_log_linear;
    default:
      CHECK(false) << "unrecognized SkygridType " << api_type;
  }
}

auto skygrid_pop_model_type_to_api(Skygrid_pop_model::Type type) -> api::SkygridType {
  switch (type) {
    case Skygrid_pop_model::Type::k_staircase:
      return api::SkygridType_Staircase;
    case Skygrid_pop_model::Type::k_log_linear:
      return api::SkygridType_LogLinear;
    default:
      CHECK(false) << "unrecognized Skygrid_pop_model::Type " << static_cast<int>(type);
  }
}

auto run_to_api_params(const Run& run) -> flatbuffers::DetachedBuffer {
  const auto& tree = run.tree();
  auto fbb = flatbuffers::FlatBufferBuilder{
    512    // Large enough initial buffer to avoid reallocations later
    + sizeof(api::Params)
    + sizeof(double) * tree.num_sites()};

  // Create api_nu vector before starting Params object (can't nest object creation in flatbuffers)
  auto api_nu = flatbuffers::Offset<flatbuffers::Vector<double>>{};
  if (not std::ranges::all_of(run.nu(), [](auto nu_l) { return nu_l == 1.0; })) {
    api_nu = fbb.CreateVector(run.nu());
  }

  auto api_freerate_weights = flatbuffers::Offset<flatbuffers::Vector<double>>{};
  auto api_freerate_rates = flatbuffers::Offset<flatbuffers::Vector<double>>{};
  if (run.freerate()) {
    api_freerate_weights = fbb.CreateVector(run.freerate()->w);
    api_freerate_rates = fbb.CreateVector(run.freerate()->r);
  }
  auto api_branch_rates = flatbuffers::Offset<flatbuffers::Vector<double>>{};
  if (run.relaxed_clock()) {
    api_branch_rates = fbb.CreateVector(run.branch_rates());
  }

  // Create the calibration config string before starting the Params object (can't nest object
  // creation in flatbuffers)
  auto api_site_partition_config = flatbuffers::Offset<flatbuffers::String>{};
  auto api_site_partition_rates = flatbuffers::Offset<flatbuffers::Vector<double>>{};
  if (run.has_site_partitions()) {
    api_site_partition_config = fbb.CreateString(site_partition_config_to_string(run.site_partition_config()));
    api_site_partition_rates = fbb.CreateVector(run.site_partition_rates());
  }

  // The substitution model is written only when it is not the default HKY85 with estimated
  // frequencies, so that files of existing workflows stay byte-identical; HKY85 is reconstructed from
  // `hky_kappa` and `hky_pi_*` on restore.
  auto writes_subst_model = not (run.is_hky() &&
                                 run.subst_model().frequency_mode == Frequency_mode::estimated);
  auto api_subst_model_code = flatbuffers::Offset<flatbuffers::String>{};
  auto api_subst_frequency_mode = flatbuffers::Offset<flatbuffers::String>{};
  auto api_subst_class_rates = flatbuffers::Offset<flatbuffers::Vector<double>>{};
  auto api_subst_exchangeability_prior = flatbuffers::Offset<flatbuffers::Vector<double>>{};
  if (writes_subst_model) {
    api_subst_model_code = fbb.CreateString(run.subst_model().grouping.code());
    api_subst_frequency_mode =
        fbb.CreateString(std::string{to_string(run.subst_model().frequency_mode)});
    api_subst_class_rates = fbb.CreateVector(run.subst_model().class_rate);
    api_subst_exchangeability_prior = fbb.CreateVector(std::vector<double>{
        run.subst_exchangeability_prior_log_mean_transition(),
        run.subst_exchangeability_prior_log_mean_other(),
        run.subst_exchangeability_prior_sd()});
  }

  auto api_calibration_config = flatbuffers::Offset<flatbuffers::String>{};
  if (run.has_calibrations()) {
    api_calibration_config = fbb.CreateString(calibration_config_to_string(run.calibrations()));
  }

  // Opt-in sampler features and the state that lets a resumed run continue exactly (written only when a feature is on, so that
  // files of existing workflows are byte-identical)
  auto opt_in_features = run.exact_coalescent_correction() || run.global_scale_move_enabled();
  auto api_prng_state = flatbuffers::Offset<flatbuffers::String>{};
  auto api_sub_prng_states = flatbuffers::Offset<flatbuffers::Vector<flatbuffers::Offset<flatbuffers::String>>>{};
  auto api_stencil_cut_points = flatbuffers::Offset<flatbuffers::Vector<int32_t>>{};
  auto stencil_refresh_step = int64_t{-1};
  if (opt_in_features) {
    auto resume = run.resume_state();
    api_prng_state = fbb.CreateString(resume.prng);
    api_sub_prng_states = fbb.CreateVectorOfStrings(resume.sub_prngs);
    auto flat = std::vector<int32_t>{};
    for (const auto& cut_points : resume.stencils) {
      for (auto cut_point : cut_points) { flat.push_back(cut_point); }
      flat.push_back(-1);
    }
    if (not flat.empty()) { api_stencil_cut_points = fbb.CreateVector(flat); }
    stencil_refresh_step = resume.stencil_refresh_step;
  }

  // Opt-in moves at batch boundaries (written only when on, so files of existing workflows are unchanged)
  auto boundary_move = [&](int every, int count, uint64_t seed, const std::vector<std::array<int64_t, 4>>& grouped,
                           const std::vector<std::string>& prng_states, const Run::Auto_tune& tune,
                           double full_support = 0.0,
                           double full_temperature = 36.0, bool cross_root = false,
                           bool move_missing_boundaries = false, bool remap_calibrations = false) {
    auto flat = std::vector<int64_t>{};
    for (const auto& block : grouped) { flat.insert(flat.end(), block.begin(), block.end()); }
    auto api_flat = fbb.CreateVector(flat);
    auto api_states = fbb.CreateVectorOfStrings(prng_states);
    return api::CreateBoundaryMove(fbb, every, count, seed, api_flat, api_states, full_support, full_temperature,
                                   cross_root, move_missing_boundaries, remap_calibrations, tune.warmup_steps,
                                   tune.frozen, tune.decided, tune.accepted);
  };
  auto api_long_range_regraft = flatbuffers::Offset<api::BoundaryMove>{};
  if (const auto& lr = run.long_range_regraft_settings(); lr.every > 0) {
    api_long_range_regraft = boundary_move(lr.every, lr.count, lr.seed, lr.grouped_constant_sites,
                                           {run.long_range_regraft_stream_state()}, lr.auto_tune, lr.full_support,
                                           lr.full_temperature, lr.cross_root, lr.move_missing_boundaries,
                                           lr.remap_calibrations);
  }
  auto api_local_block = flatbuffers::Offset<api::BoundaryMove>{};
  if (const auto& lb = run.local_block_settings(); lb.every > 0) {
    api_local_block = boundary_move(lb.every, lb.count, lb.seed, lb.grouped_constant_sites,
                                    run.local_block_stream_states(), lb.auto_tune);
  }

  auto pop_model_type = api::PopModel_NONE;
  auto pop_model_offset = flatbuffers::Offset<void>{};

  const auto& pop_model = run.pop_model();
  if (typeid(pop_model) == typeid(Exp_pop_model)) {
    const auto& exp_pop_model = static_cast<const Exp_pop_model&>(pop_model);
    pop_model_type = api::PopModel_ExpPopModel;
    pop_model_offset = api::CreateExpPopModel(
        fbb,
        exp_pop_model.t0(),
        exp_pop_model.pop_at_t0(),
        exp_pop_model.growth_rate(),
        exp_pop_model.min_pop()).o;  // .o = slight typing glitch in flatbuffers
    
  } else if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
    const auto& skygrid_pop_model = static_cast<const Skygrid_pop_model&>(pop_model);
    pop_model_type = api::PopModel_SkygridPopModel;

    pop_model_offset = api::CreateSkygridPopModelDirect(
        fbb,
        skygrid_pop_model_type_to_api(skygrid_pop_model.type()),
        &skygrid_pop_model.x(),
        &skygrid_pop_model.gamma()).o;  // .o = slight typing glitch in flatbuffers
  }
  
  auto params_builder = api::ParamsBuilder{fbb};

  params_builder.add_step(run.step());
  params_builder.add_num_local_moves_per_global_move(run.local_moves_per_global_move());
  params_builder.add_num_parts(run.num_parts());
  params_builder.add_mu(run.mu());
  params_builder.add_mu_prior_alpha(run.mu_prior_alpha());
  params_builder.add_mu_prior_beta(run.mu_prior_beta());
  params_builder.add_alpha(run.alpha());
  params_builder.add_nu(api_nu);
  params_builder.add_hky_kappa(run.is_hky() ? run.hky_kappa() : 1.0);
  params_builder.add_hky_pi_A(run.hky_pi()[Real_seq_letter::A]);
  params_builder.add_hky_pi_C(run.hky_pi()[Real_seq_letter::C]);
  params_builder.add_hky_pi_G(run.hky_pi()[Real_seq_letter::G]);
  params_builder.add_hky_pi_T(run.hky_pi()[Real_seq_letter::T]);
  params_builder.add_pop_model_type(pop_model_type);
  if (pop_model_type != api::PopModel_NONE) {
    params_builder.add_pop_model(pop_model_offset);
  }
  params_builder.add_pop_inv_n0_prior_alpha(run.pop_inv_n0_prior_alpha());
  params_builder.add_pop_inv_n0_prior_beta(run.pop_inv_n0_prior_beta());
  params_builder.add_pop_g_prior_mu(run.pop_g_prior_mu());
  params_builder.add_pop_g_prior_scale(run.pop_g_prior_scale());
  params_builder.add_pop_g_min(run.pop_g_min());
  params_builder.add_pop_g_max(run.pop_g_max());
  params_builder.add_skygrid_tau(run.skygrid_tau());
  params_builder.add_skygrid_tau_prior_alpha(run.skygrid_tau_prior_alpha());
  params_builder.add_skygrid_tau_prior_beta(run.skygrid_tau_prior_beta());
  params_builder.add_skygrid_low_gamma_barrier_loc(run.skygrid_low_gamma_barrier_loc());
  params_builder.add_skygrid_low_gamma_barrier_scale(run.skygrid_low_gamma_barrier_scale());
  params_builder.add_skygrid_inv_nbar_prior_alpha(run.skygrid_inv_nbar_prior_alpha());
  params_builder.add_skygrid_inv_nbar_prior_beta(run.skygrid_inv_nbar_prior_beta());

  // Set the deprecated hard-coded exponential pop model parameters for compatibility
  if (typeid(pop_model) == typeid(Exp_pop_model)) {
    const auto& exp_pop_model = static_cast<const Exp_pop_model&>(run.pop_model());
    params_builder.add_pop_t0(exp_pop_model.t0());
    params_builder.add_pop_n0(exp_pop_model.pop_at_t0());
    params_builder.add_pop_g(exp_pop_model.growth_rate());
  }
  
  params_builder.add_only_displacing_inner_nodes(run.only_displacing_inner_nodes());
  params_builder.add_topology_moves_enabled(run.topology_moves_enabled());
  params_builder.add_repartitioning_enabled(run.repartitioning_enabled());
  params_builder.add_alpha_move_enabled(run.alpha_move_enabled());
  params_builder.add_mu_move_enabled(run.mu_move_enabled());
  params_builder.add_final_pop_size_move_enabled(run.final_pop_size_move_enabled());
  params_builder.add_pop_growth_rate_move_enabled(run.pop_growth_rate_move_enabled());
  params_builder.add_skygrid_tau_move_enabled(run.skygrid_tau_move_enabled());
  params_builder.add_skygrid_low_gamma_barrier_enabled(run.skygrid_low_gamma_barrier_enabled());

  if (run.has_calibrations()) {
    params_builder.add_calibration_config(api_calibration_config);
  }

  if (writes_subst_model) {
    params_builder.add_subst_model_code(api_subst_model_code);
    params_builder.add_subst_frequency_mode(api_subst_frequency_mode);
    params_builder.add_subst_class_rates(api_subst_class_rates);
    params_builder.add_subst_exchangeability_prior(api_subst_exchangeability_prior);
  }

  if (run.has_site_partitions()) {
    params_builder.add_site_partition_config(api_site_partition_config);
    params_builder.add_site_partition_rates(api_site_partition_rates);
    params_builder.add_site_partition_rate_move_enabled(run.site_partition_rate_move_enabled());
    params_builder.add_site_partition_rate_prior_concentration(run.site_partition_rate_prior_concentration());
  }

  if (run.coal_prior_cell_growth() != 1.0) {
    if (not opt_in_features) { params_builder.add_coal_prior_fixed_t_step(run.coal_prior_fixed_t_step()); }
    params_builder.add_coal_prior_cell_growth(run.coal_prior_cell_growth());
  }
  if (opt_in_features) {
    params_builder.add_exact_coalescent_correction(run.exact_coalescent_correction());
    params_builder.add_coal_prior_fixed_t_step(run.coal_prior_fixed_t_step());
    params_builder.add_global_scale_move_enabled(run.global_scale_move_enabled());
    if (run.global_scale_move_enabled()) {
      params_builder.add_global_scale_move_window(run.global_scale_move_window());
      params_builder.add_global_scale_moves_per_global_move(run.global_scale_moves_per_global_move());
      if (run.global_scale_anchors() != Run::Global_scale_anchors::youngest_sample) {
        params_builder.add_global_scale_anchors(static_cast<int32_t>(run.global_scale_anchors()));
      }
    }
    if (run.fast_global_step()) { params_builder.add_fast_global_step(true); }
    params_builder.add_prng_state(api_prng_state);
    params_builder.add_sub_prng_states(api_sub_prng_states);
    if (not api_stencil_cut_points.IsNull()) { params_builder.add_partition_stencil_cut_points(api_stencil_cut_points); }
    params_builder.add_partition_stencil_refresh_step(stencil_refresh_step);
  }
  if (not api_long_range_regraft.IsNull()) { params_builder.add_long_range_regraft(api_long_range_regraft); }
  if (not api_local_block.IsNull()) { params_builder.add_local_block(api_local_block); }
  if (run.boundary_move_order() != Run::Boundary_move_order::lr_first) {
    params_builder.add_boundary_move_order(static_cast<int32_t>(run.boundary_move_order()));
  }

  params_builder.add_log_posterior(
      run.log_G() + run.log_coalescent_prior() + run.log_other_priors() + run.log_calibration_prior());
  params_builder.add_log_other_priors(run.log_other_priors());
  params_builder.add_log_coalescent_prior(run.log_coalescent_prior());
  params_builder.add_log_G(run.log_G());
  params_builder.add_total_branch_length(calc_T(run.tree()));

  if (run.relaxed_clock()) {
    params_builder.add_relaxed_clock_s(run.relaxed_clock()->s);
    params_builder.add_relaxed_clock_s_prior_mean(run.relaxed_clock()->s_prior_mean);
    params_builder.add_branch_rates(api_branch_rates);
  }
  if (run.freerate()) {
    params_builder.add_freerate_weights(api_freerate_weights);
    params_builder.add_freerate_rates(api_freerate_rates);
    params_builder.add_freerate_weight_prior_concentration(run.freerate()->weight_prior_concentration);
    params_builder.add_freerate_share_prior_concentration(run.freerate()->share_prior_concentration);
  }

  if (run.mpox_hack_enabled()) {
    params_builder.add_mpox_hack_enabled(run.mpox_hack_enabled());
    params_builder.add_mpox_mu(run.mpox_mu());
    params_builder.add_mpox_mu_star(run.mpox_mu_star());
  }

  auto api_params = params_builder.Finish();

  fbb.FinishSizePrefixed(api_params);
  return fbb.Release();
}

auto apply_api_params_to_run(const uint8_t* params_fb, Run& run) -> void {
  // Not every param is settable, but we'll do our best
  // FIXME: Make more things settable, e.g. coalescent prior staircase resolution
  auto api_params = flatbuffers::GetSizePrefixedRoot<api::Params>(params_fb);

  // Clear any calibrations first: they constrain which other settings are legal (a calibrated run must
  // keep its topology fixed), and the restored configuration is applied at the end of this function.
  run.set_calibrations(Calibration_set{});

  // The opt-in sampler features are switched off first, because each constrains the settings below (the joint time-scale move
  // needs the exact correction, which needs the pinned grid and a fixed topology); the saved configuration is applied at the end.
  run.set_global_scale_move_enabled(false);
  // The intensity-preserving time move is not saved: a restored run has it off
  run.set_global_warp_move_enabled(false);
  run.set_exact_coalescent_correction(false);
  run.set_freerate(std::nullopt);
  run.set_relaxed_clock(std::nullopt);

  run.set_step(api_params->step());
  run.set_local_moves_per_global_move(api_params->num_local_moves_per_global_move());
  run.set_num_parts(api_params->num_parts());
  run.set_mu(api_params->mu());
  run.set_mu_prior_alpha(api_params->mu_prior_alpha());
  run.set_mu_prior_beta(api_params->mu_prior_beta());
  run.set_alpha(api_params->alpha());
  if (api_params->nu() != nullptr) {
    auto new_nu = std::vector<double>{api_params->nu()->cbegin(), api_params->nu()->cend()};
    run.set_nu(std::move(new_nu));
  } else {
    run.set_nu(std::vector<double>(run.tree().num_sites(), 1.0));
  }
  // The substitution model.  An absent or empty code means HKY85 with estimated frequencies, which is
  // what every file written before these fields existed holds; `hky_kappa` then carries the transition
  // rate as it always did.
  if (api_params->subst_model_code() != nullptr && api_params->subst_model_code()->size() > 0) {
    auto model = Subst_model{};
    model.grouping = Exchangeability_grouping::from_code(api_params->subst_model_code()->str());
    model.frequency_mode = api_params->subst_frequency_mode() != nullptr
        ? frequency_mode_from_string(api_params->subst_frequency_mode()->str())
        : Frequency_mode::estimated;
    model.reset_class_rates();
    if (api_params->subst_class_rates() != nullptr) {
      auto rates = std::vector<double>{};
      for (auto r : *api_params->subst_class_rates()) { rates.push_back(r); }
      if (std::ssize(rates) != model.grouping.num_classes()) {
        throw std::invalid_argument(absl::StrFormat(
            "The file carries %d exchangeability rates for the model code %s, which has %d classes",
            rates.size(), model.grouping.code(), model.grouping.num_classes()));
      }
      model.class_rate = std::move(rates);
    }
    model.pi_a = Seq_vector<double>{api_params->hky_pi_A(),
                                    api_params->hky_pi_C(),
                                    api_params->hky_pi_G(),
                                    api_params->hky_pi_T()};
    if (api_params->subst_exchangeability_prior() != nullptr &&
        api_params->subst_exchangeability_prior()->size() == 3) {
      const auto* prior = api_params->subst_exchangeability_prior();
      run.set_subst_exchangeability_prior(prior->Get(0), prior->Get(1), prior->Get(2));
    }
    run.set_subst_model(std::move(model));
  } else {
    run.set_hky_kappa(api_params->hky_kappa());
    run.set_hky_pi({api_params->hky_pi_A(),
                    api_params->hky_pi_C(),
                    api_params->hky_pi_G(),
                    api_params->hky_pi_T()});
  }

  if (api_params->pop_model_type() == api::PopModel_NONE) {
    run.set_pop_model(std::make_shared<Exp_pop_model>(
        api_params->pop_t0(),
        api_params->pop_n0(),
        api_params->pop_g(),
        0.0));
  } else {
    switch (api_params->pop_model_type()) {
      case api::PopModel_ExpPopModel: {
        auto api_exp_pop_model = api_params->pop_model_as_ExpPopModel();
        run.set_pop_model(std::make_shared<Exp_pop_model>(
            api_exp_pop_model->t0(),
            api_exp_pop_model->n0(),
            api_exp_pop_model->g(),
            api_exp_pop_model->min_pop()));
        break;
      }
      case api::PopModel_SkygridPopModel: {
        auto api_skygrid_pop_model = api_params->pop_model_as_SkygridPopModel();
        auto new_x = std::vector<double>{
          api_skygrid_pop_model->x_k()->cbegin(),
          api_skygrid_pop_model->x_k()->cend()};
        auto new_gamma = std::vector<double>{
          api_skygrid_pop_model->gamma_k()->cbegin(),
          api_skygrid_pop_model->gamma_k()->cend()};

        CHECK_EQ(std::ssize(new_x), std::ssize(new_gamma));
        
        run.set_pop_model(std::make_shared<Skygrid_pop_model>(
            std::move(new_x),
            std::move(new_gamma),
            api_to_skygrid_pop_model_type(api_skygrid_pop_model->type())));
        break;
      }
      default:
        CHECK(false) << "unrecognized pop_model_type " << api_params->pop_model_type();
    }
  }
  run.set_pop_inv_n0_prior_alpha(api_params->pop_inv_n0_prior_alpha());
  run.set_pop_inv_n0_prior_beta(api_params->pop_inv_n0_prior_beta());
  auto pop_g_prior_scale = api_params->pop_g_prior_scale();
  if (pop_g_prior_scale != 0.0) {
    run.set_pop_g_prior_mu(api_params->pop_g_prior_mu());
    run.set_pop_g_prior_scale(pop_g_prior_scale);
    run.set_pop_g_min(api_params->pop_g_min());
    run.set_pop_g_max(api_params->pop_g_max());
  } else {
    // Old file without these fields — scale == 0.0 is never a valid value,
    // so this reliably indicates the fields are absent.
    // Use values hard-coded into earlier versions of Delphy.
    run.set_pop_g_prior_mu(0.001 / 365.0);
    run.set_pop_g_prior_scale(30.701135 / 365.0);
    run.set_pop_g_min(-std::numeric_limits<double>::infinity());
    run.set_pop_g_max(+std::numeric_limits<double>::infinity());
  }
  run.set_skygrid_tau(api_params->skygrid_tau());
  run.set_skygrid_tau_prior_alpha(api_params->skygrid_tau_prior_alpha());
  run.set_skygrid_tau_prior_beta(api_params->skygrid_tau_prior_beta());
  run.set_skygrid_low_gamma_barrier_loc(api_params->skygrid_low_gamma_barrier_loc());
  run.set_skygrid_low_gamma_barrier_scale(api_params->skygrid_low_gamma_barrier_scale());
  run.set_skygrid_inv_nbar_prior_alpha(api_params->skygrid_inv_nbar_prior_alpha());
  run.set_skygrid_inv_nbar_prior_beta(api_params->skygrid_inv_nbar_prior_beta());

  run.set_only_displacing_inner_nodes(api_params->only_displacing_inner_nodes());
  run.set_topology_moves_enabled(api_params->topology_moves_enabled());
  run.set_repartitioning_enabled(api_params->repartitioning_enabled());
  run.set_alpha_move_enabled(api_params->alpha_move_enabled());
  run.set_mu_move_enabled(api_params->mu_move_enabled());
  run.set_final_pop_size_move_enabled(api_params->final_pop_size_move_enabled());
  run.set_pop_growth_rate_move_enabled(api_params->pop_growth_rate_move_enabled());
  run.set_skygrid_tau_move_enabled(api_params->skygrid_tau_move_enabled());
  run.set_skygrid_low_gamma_barrier_enabled(api_params->skygrid_low_gamma_barrier_enabled());

  // The relaxed clock.  Absent, as in every file written before these fields existed, means a strict clock.
  if (api_params->branch_rates() != nullptr) {
    auto model = Relaxed_clock_model{.s = api_params->relaxed_clock_s(),
                                     .s_prior_mean = api_params->relaxed_clock_s_prior_mean()};
    validate_relaxed_clock(model);
    run.set_relaxed_clock(model);
    auto rho = Node_vector<double>{};
    rho.assign(api_params->branch_rates()->cbegin(), api_params->branch_rates()->cend());
    run.set_branch_rates(std::move(rho));
  }

  // FreeRate site rates.  Absent, as in every file written before these fields existed, means none.  The category
  // of every site is the index of its rate nu_l, restored above, among the category rates.
  if (api_params->freerate_weights() != nullptr) {
    auto model = Freerate_model{};
    model.w.assign(api_params->freerate_weights()->cbegin(), api_params->freerate_weights()->cend());
    if (api_params->freerate_rates() != nullptr) {
      model.r.assign(api_params->freerate_rates()->cbegin(), api_params->freerate_rates()->cend());
    } else {
      model.r.clear();
    }
    model.weight_prior_concentration = api_params->freerate_weight_prior_concentration();
    model.share_prior_concentration = api_params->freerate_share_prior_concentration();
    validate_freerate(model);
    for (auto nu_l : run.nu()) {
      if (std::ranges::find(model.r, nu_l) == model.r.end()) {
        throw std::invalid_argument(absl::StrFormat(
            "The file has FreeRate site rates, but the site rate %.17g is none of the category rates", nu_l));
      }
    }
    run.set_freerate(std::move(model));
  }

  // Site partitions.  An absent or empty configuration means one partition covering every site, which is
  // what every file written before this field existed means.  The configuration is re-resolved against the
  // restored tree, which recomputes the weights from the tree; the rates are set afterwards and renormalized.
  if (api_params->site_partition_config() != nullptr && api_params->site_partition_config()->size() > 0) {
    auto iss = std::istringstream{api_params->site_partition_config()->str()};
    run.set_site_partition(read_site_partition_config(iss));
    if (api_params->site_partition_rates() != nullptr) {
      auto rates = std::vector<double>{};
      for (auto r : *api_params->site_partition_rates()) { rates.push_back(r); }
      if (std::ssize(rates) != run.site_partition().num_partitions()) {
        throw std::invalid_argument(absl::StrFormat(
            "The file carries %d site-partition rates for %d partitions", rates.size(),
            run.site_partition().num_partitions()));
      }
      run.set_site_partition_rates(std::move(rates));
    }
    run.set_site_partition_rate_prior_concentration(api_params->site_partition_rate_prior_concentration());
    run.set_site_partition_rate_move_enabled(api_params->site_partition_rate_move_enabled());
  }

  // Age calibrations.  An absent or empty field means "no calibrations", which is also what every file
  // written before this field existed means.  A configuration that no longer resolves against the
  // restored tree throws Calibration_error rather than being dropped.
  if (api_params->calibration_config() != nullptr && api_params->calibration_config()->size() > 0) {
    auto iss = std::istringstream{api_params->calibration_config()->str()};
    run.set_calibrations(read_calibration_config(iss));
  }

  // Opt-in sampler features.  Anything the restored configuration cannot support is refused by the setters (std::invalid_argument),
  // never replaced by an approximation.
  if (api_params->coal_prior_cell_growth() != 1.0) {
    if (not (api_params->coal_prior_fixed_t_step() > 0.0)) {
      throw std::invalid_argument("The file asks for a geometric coalescent grid but does not give its youngest cell's width");
    }
    run.set_coal_prior_fixed_t_step(api_params->coal_prior_fixed_t_step());
    run.set_coal_prior_cell_growth(api_params->coal_prior_cell_growth());
  }
  if (api_params->exact_coalescent_correction()) {
    if (not (api_params->coal_prior_fixed_t_step() > 0.0)) {
      throw std::invalid_argument("The file asks for the exact coalescent correction but does not give the pinned grid width");
    }
    run.set_coal_prior_fixed_t_step(api_params->coal_prior_fixed_t_step());
    run.set_exact_coalescent_correction(true);
  }
  if (api_params->global_scale_move_enabled()) {
    if (not api_params->exact_coalescent_correction()) {
      throw std::invalid_argument("The file asks for the joint time-scale move without the exact coalescent correction");
    }
    run.set_global_scale_move_window(api_params->global_scale_move_window());
    run.set_global_scale_moves_per_global_move(api_params->global_scale_moves_per_global_move());
    auto anchors = api_params->global_scale_anchors();
    if (anchors < 0 || anchors > 2) {
      throw std::invalid_argument(absl::StrFormat("Unknown anchors %d of the joint time-scale move", anchors));
    }
    run.set_global_scale_anchors(static_cast<Run::Global_scale_anchors>(anchors));
    run.set_global_scale_move_enabled(true);
  }
  run.set_fast_global_step(api_params->fast_global_step());

  // Mpox hack
  run.set_mpox_hack_enabled(api_params->mpox_hack_enabled());
  if (api_params->mpox_hack_enabled()) {
    run.set_mpox_mu(api_params->mpox_mu());
    run.set_mpox_mu_star(api_params->mpox_mu_star());
  }

  // Opt-in moves at batch boundaries: the settings (checked against the restored configuration, which must support
  // them, e.g. threshold partitioning set by the caller with more than one part), then their streams' states
  auto read_boundary_move = [](const api::BoundaryMove& m, auto& settings) {
    settings.every = m.every();
    settings.count = m.count();
    settings.seed = m.seed();
    settings.grouped_constant_sites.clear();
    settings.auto_tune.warmup_steps = m.auto_tune_warmup_steps();
    settings.auto_tune.frozen = m.auto_tune_frozen();
    settings.auto_tune.decided = m.auto_tune_decided();
    settings.auto_tune.accepted = m.auto_tune_accepted();
    if (m.grouped_constant_sites() != nullptr) {
      const auto& flat = *m.grouped_constant_sites();
      if (flat.size() % 4 != 0) {
        throw std::invalid_argument(absl::StrFormat(
            "The file carries %d grouped constant site counts, not a multiple of 4", flat.size()));
      }
      for (auto i = flatbuffers::uoffset_t{0}; i != flat.size(); i += 4) {
        settings.grouped_constant_sites.push_back({flat[i], flat[i + 1], flat[i + 2], flat[i + 3]});
      }
    }
    auto states = std::vector<std::string>{};
    if (m.prng_states() != nullptr) { for (const auto* state : *m.prng_states()) { states.push_back(state->str()); } }
    return states;
  };
  if (const auto* m = api_params->long_range_regraft(); m != nullptr) {
    auto settings = Run::Long_range_regraft_settings{};
    auto states = read_boundary_move(*m, settings);
    settings.full_support = m->full_support();
    settings.full_temperature = m->full_temperature();
    settings.cross_root = m->cross_root();
    settings.move_missing_boundaries = m->move_missing_boundaries();
    settings.remap_calibrations = m->remap_calibrations();
    run.set_long_range_regraft_settings(settings);
    if (std::ssize(states) != 1) {
      throw std::invalid_argument(absl::StrFormat(
          "The file carries %d random number stream states for the long-range regraft, not 1", std::ssize(states)));
    }
    run.set_long_range_regraft_stream_state(states[0]);
  }
  if (const auto* m = api_params->local_block(); m != nullptr) {
    auto settings = Run::Local_block_settings{};
    auto states = read_boundary_move(*m, settings);
    run.set_local_block_settings(settings);
    run.set_local_block_stream_states(states);
  }
  {
    auto order = api_params->boundary_move_order();
    if (order != 0 && order != 1) {
      throw std::invalid_argument(absl::StrFormat("Unknown boundary move order %d", order));
    }
    run.set_boundary_move_order(static_cast<Run::Boundary_move_order>(order));
  }

  // Random number generators and partition stencils, last: the setters above discard the stencil pool
  if (api_params->prng_state() != nullptr && api_params->prng_state()->size() > 0) {
    auto resume = Run::Resume_state{};
    resume.prng = api_params->prng_state()->str();
    if (api_params->sub_prng_states() != nullptr) {
      for (const auto* sub : *api_params->sub_prng_states()) { resume.sub_prngs.push_back(sub->str()); }
    }
    if (api_params->partition_stencil_cut_points() != nullptr) {
      auto current = std::vector<Node_index>{};
      for (auto cut_point : *api_params->partition_stencil_cut_points()) {
        if (cut_point == -1) { resume.stencils.push_back(std::move(current)); current = {}; } else { current.push_back(cut_point); }
      }
    }
    resume.stencil_refresh_step = api_params->partition_stencil_refresh_step();
    run.restore_resume_state(resume);
  }

  // Derived quantities not settable
}

auto api_probe_site_states_on_tree(
    const Phylo_tree& tree,
    const Pop_model& pop_model,
    int32_t site,
    double t_start,
    double t_end,
    int32_t num_t_cells,
    double* out_values)
    -> void {

  auto L = tree.num_sites();
  if (site < 0 || site >= L) {
    throw std::out_of_range(absl::StrFormat(
        "Site %d is outside the valid range [1, %d]", site+1, L));
  }

  auto probe_times = make_uniform_probe_times(t_start, t_end, num_t_cells);
  auto out_values_span = std::span{out_values, static_cast<size_t>(k_num_real_seq_letters * num_t_cells)};
  
  probe_site_states_on_tree(tree, pop_model, site, probe_times, out_values_span);
}

auto api_probe_ancestors_on_tree(
    const Phylo_tree& tree,
    const Pop_model& pop_model,
    const int32_t* marked_ancestors,
    int32_t num_marked_ancestors,
    double t_start,
    double t_end,
    int32_t num_t_cells,
    double* out_values)
    -> void {
  
  if (num_marked_ancestors < 0) {
    throw std::invalid_argument(absl::StrFormat(
        "Number of marked ancestor cannot be negative (got %d)", num_marked_ancestors));
  }
  
  auto marked_ancestors_span = std::span{marked_ancestors, static_cast<size_t>(num_marked_ancestors)};
  auto probe_times = make_uniform_probe_times(t_start, t_end, num_t_cells);
  auto out_values_span = std::span{out_values, static_cast<size_t>((num_marked_ancestors+1) * num_t_cells)};
  
  probe_ancestors_on_tree(tree, pop_model, marked_ancestors_span, probe_times, out_values_span);
}

auto api_probe_whole_tree(
    const Phylo_tree& tree,
    const Pop_model& pop_model,
    const double* probe_times,
    int32_t num_probe_times,
    bool include_indirect_descendants,
    double* out_values)
    -> void {
  
  if (num_probe_times < 0) {
    throw std::invalid_argument(absl::StrFormat(
        "Number of probe times must be positive (got %d)", num_probe_times));
  }
  
  auto probe_times_span = std::span{probe_times, static_cast<size_t>(num_probe_times)};
  auto out_values_span = std::span{out_values, static_cast<size_t>(num_probe_times) * tree.size()};
  
  probe_whole_tree(tree, pop_model, probe_times_span, include_indirect_descendants, out_values_span);
}

auto api_render_population_curve(
    const Pop_model& pop_model,
    double t_start,
    double t_end,
    int32_t num_t_cells,
    double* out_values)
    -> void {
  
  if (not (t_start < t_end)) {
    throw std::invalid_argument(absl::StrFormat(
        "Invalid probe times: need t_start < t_end, but t_start=%g and t_end=%g", t_start, t_end));
  }
  if (num_t_cells <= 0) {
    throw std::invalid_argument(absl::StrFormat("Number of probe cells should be positive, not %d", num_t_cells));
  }
  
  auto out_values_span = std::span{out_values, static_cast<std::size_t>(num_t_cells)};
  
  render_population_curve(pop_model, t_start, t_end, num_t_cells, out_values_span);
}

auto api_export_mcc_tree(const Mcc_tree& tree, bool inner_nodes_defined_as_mrcas_of_tips) -> std::string {
  auto t_for = [&](const auto& node) {
    return inner_nodes_defined_as_mrcas_of_tips ? tree.at(node).t_mrca() : tree.at(node).t();
  };
  
  auto ss = std::ostringstream{};
  for (const auto& [node, children_so_far] : traversal(tree)) {
    if (children_so_far == 0) {
      // Entering `node`
      if (tree.at(node).is_inner_node()) {
        ss << "(";
      }
    }

    if (0 < children_so_far && children_so_far < std::ssize(tree.at(node).children)) {
      // In between two children
      ss << ",";
    }

    if (children_so_far == std::ssize(tree.at(node).children)) {
      // Exiting `node`
      if (tree.at(node).is_inner_node()) {
        ss << ")";
      }
      if (tree.at(node).is_tip()) {
        const auto& base_tree = *tree.base_trees().front();
        ss << newick_label(base_tree.at(node).name);
      } else {
        ss << absl::StreamFormat("NODE_%07d", node);
      }
      auto branch_length_in_years = (node == tree.root ? 0.0 : t_for(node) - t_for(tree.at(node).parent)) / 365.0;
      ss << ":" << absl::StreamFormat("%f", branch_length_in_years);
    }
  }
  ss << ";";
  return std::move(ss).str();  // Idiom to move-construct result instead of copying
}

}  // namespace delphy
