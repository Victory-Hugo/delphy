#include "node_hmc.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <typeinfo>

#include "absl/log/check.h"

#include "coalescent_grid.h"

namespace delphy {

namespace {

auto sigmoid(double x) -> double {
  if (x >= 0.0) { return 1.0 / (1.0 + std::exp(-x)); }
  auto e = std::exp(x);
  return e / (1.0 + e);
}

// log r + log(1 - r) for r = sigmoid(x)
auto log_r_one_minus_r(double x) -> double {
  return -std::abs(x) - 2.0 * std::log1p(std::exp(-std::abs(x)));
}

// dS/dg of `Exp_coalescent_stats`: -sum_j c_j int (t - t0) exp(-g (t - t0)) dt over each interval
auto exp_coalescent_intensity_sum_dg(const Exp_coalescent_stats& stats, double g) -> double {
  auto result = 0.0;
  for (auto j = size_t{0}; j != stats.lo.size(); ++j) {
    auto x1 = stats.lo[j] - stats.t0;
    auto len = stats.len[j];
    auto z = g * len;
    auto e0 = 0.0, e1 = 0.0;  // int_0^len exp(-g s) ds, int_0^len s exp(-g s) ds
    if (std::abs(z) < 1e-4) {
      e0 = len * (1.0 - z / 2.0 + z * z / 6.0 - z * z * z / 24.0);
      e1 = len * len * (0.5 - z / 3.0 + z * z / 8.0 - z * z * z / 30.0);
    } else {
      e0 = -std::expm1(-z) / g;
      e1 = (e0 - len * std::exp(-z)) / g;
    }
    result -= stats.c[j] * std::exp(-g * x1) * (x1 * e0 + e1);
  }
  return result;
}

}  // namespace

Node_hmc::Node_hmc(const Phylo_tree& tree, const Global_evo_model& evo, const Node_vector<double>& lambda_i,
                   Node_hmc_params params, double eta_mass)
    : tree_{&tree}, params_{std::move(params)} {
  const Pop_model& pop = *params_.pop_model;
  if (typeid(pop) == typeid(Exp_pop_model)) {
    pop_kind_ = Pop_kind::exponential;
  } else if (typeid(pop) == typeid(Const_pop_model)) {
    pop_kind_ = Pop_kind::constant;
  } else if (typeid(pop) == typeid(Skygrid_pop_model)) {
    pop_kind_ = Pop_kind::skygrid;
  } else {
    throw std::invalid_argument("The node-age HMC supports the exponential, constant and Skygrid population models");
  }

  auto n = std::ssize(tree);
  t_ref_ = -std::numeric_limits<double>::infinity();
  for (Node_index v = 0; v != n; ++v) {
    if (tree.at(v).is_tip()) { t_ref_ = std::max(t_ref_, tree.at(v).t); ++n_tips_; }
  }
  CHECK_GE(n_tips_, 2);

  pos_.assign(n, -1);
  auto stack = std::vector<Node_index>{tree.root};
  while (not stack.empty()) {
    auto v = stack.back();
    stack.pop_back();
    if (tree.at(v).is_tip()) { tip_ages_.push_back(t_ref_ - tree.at(v).t); continue; }
    pos_[v] = static_cast<int>(inner_.size());
    inner_.push_back(v);
    parent_pos_.push_back(v == tree.root ? -1 : pos_[tree.at(v).parent]);
    for (auto c : tree.at(v).children) { stack.push_back(c); }
  }
  auto num_inner = static_cast<int>(inner_.size());
  inner_children_.assign(num_inner, {});
  for (auto i = 1; i < num_inner; ++i) { inner_children_[parent_pos_[i]].push_back(i); }

  anchor_.assign(num_inner, -std::numeric_limits<double>::infinity());
  for (auto i = num_inner - 1; i >= 0; --i) {
    for (auto c : tree.at(inner_[i]).children) {
      auto a = tree.at(c).is_tip() ? t_ref_ - tree.at(c).t : anchor_[pos_[c]];
      anchor_[i] = std::max(anchor_[i], a);
    }
  }

  // Relative mutation positions, for the ordering condition
  mutation_begin_.assign(n + 1, 0);
  for (Node_index c = 0; c != n; ++c) {
    mutation_begin_[c] = std::ssize(mutation_fraction_);
    if (c == tree.root) { continue; }
    const auto& node = tree.at(c);
    auto t_p = tree.at(node.parent).t;
    auto prev = t_p;
    for (const auto& m : node.mutations) {
      mutation_fraction_.push_back((m.t - t_p) / (node.t - t_p));
      mutation_strictly_after_previous_.push_back(m.t > prev ? 1 : 0);
      prev = m.t;
    }
  }
  mutation_begin_[n] = std::ssize(mutation_fraction_);

  // R_b and M_b (doc section 2)
  branch_rate_.assign(n, 0.0);
  branch_mutations_.assign(n, 0);
  for (Node_index c = 0; c != n; ++c) {
    if (c == tree.root) { continue; }
    const auto& node = tree.at(c);
    auto t_p = tree.at(node.parent).t;
    auto length = node.t - t_p;
    CHECK_GT(length, 0.0);
    auto rate = lambda_i[c];
    for (const auto& m : node.mutations) {
      auto l = m.site;
      rate += evo.mu_l(l) * evo.nu_l[l] * (evo.q_l_a(l, m.from) - evo.q_l_a(l, m.to)) * ((m.t - t_p) / length);
    }
    branch_rate_[c] = rate / params_.mu;
    branch_mutations_[c] = static_cast<int>(std::ssize(node.mutations));
    total_mutations_ += std::ssize(node.mutations);
  }

  if (params_.calibrations != nullptr) {
    CHECK_EQ(std::ssize(params_.calibrations->calibrations), std::ssize(params_.calibration_nodes));
    for (auto node : params_.calibration_nodes) {
      CHECK_GE(pos_[node], 0) << "A calibrated node is a sample";
      calibration_pos_.push_back(pos_[node]);
    }
  }

  // Initial coordinates
  auto age = [&](int i) { return t_ref_ - tree.at(inner_[i]).t; };
  auto eta = std::log(age(0) - anchor_[0]);
  q0_.push_back(eta);
  for (auto i = 1; i < num_inner; ++i) {
    q0_.push_back(std::log(age(i) - anchor_[i]) - std::log(age(parent_pos_[i]) - age(i)));
  }
  if (params_.sample_mu) { i_psi_ = static_cast<int>(q0_.size()); q0_.push_back(std::log(params_.mu) + eta); }
  if (pop_kind_ == Pop_kind::exponential) {
    const auto& e = static_cast<const Exp_pop_model&>(pop);
    if (params_.sample_n0) { i_phi1_ = static_cast<int>(q0_.size()); q0_.push_back(std::log(e.pop_at_t0()) - eta); }
    if (params_.sample_g) { i_phi2_ = static_cast<int>(q0_.size()); q0_.push_back(e.growth_rate() * std::exp(eta)); }
  } else if (pop_kind_ == Pop_kind::skygrid) {
    const auto& s = static_cast<const Skygrid_pop_model&>(pop);
    auto level = 0.0;
    for (auto g : s.gamma()) { level += g; }
    level /= static_cast<double>(s.gamma().size());
    for (auto g : s.gamma()) { skygrid_shape_.push_back(g - level); }
    if (params_.sample_skygrid_level) { i_phi0_ = static_cast<int>(q0_.size()); q0_.push_back(level - eta); }
  }

  // Masses (doc section 3)
  auto mutations_below = std::vector<double>(num_inner, 0.0);
  auto inner_below = std::vector<double>(num_inner, 0.0);
  for (auto i = num_inner - 1; i >= 0; --i) {
    for (auto c : tree.at(inner_[i]).children) {
      mutations_below[i] += branch_mutations_[c];
      if (pos_[c] >= 0) {
        mutations_below[i] += mutations_below[pos_[c]];
        inner_below[i] += 1.0 + inner_below[pos_[c]];
      }
    }
  }
  masses_.push_back(eta_mass);
  for (auto i = 1; i < num_inner; ++i) {
    masses_.push_back(1.0 + 0.25 * (branch_mutations_[inner_[i]] + mutations_below[i] + inner_below[i]));
  }
  if (i_psi_ >= 0) { masses_.push_back(std::max(1.0, static_cast<double>(total_mutations_))); }
  if (i_phi1_ >= 0) { masses_.push_back(n_tips_ - 1.0); }
  if (i_phi2_ >= 0) { masses_.push_back(n_tips_ - 1.0); }
  if (i_phi0_ >= 0) { masses_.push_back(n_tips_ - 1.0); }
  CHECK_EQ(masses_.size(), q0_.size());
}

auto Node_hmc::ages_of(const std::vector<double>& q, std::vector<double>& ages, std::vector<double>& r) const -> void {
  auto num_inner = std::ssize(inner_);
  ages.resize(num_inner);
  r.resize(num_inner);
  ages[0] = anchor_[0] + std::exp(q[0]);
  r[0] = 0.0;
  for (auto i = 1; i < num_inner; ++i) {
    r[i] = sigmoid(q[i]);
    ages[i] = anchor_[i] + r[i] * (ages[parent_pos_[i]] - anchor_[i]);
  }
}

// The same conditions as `Subrun::ratio_move_with`, in time coordinates: every node strictly older than its children,
// every mutation strictly inside its branch, and mutations that were strictly ordered stay strictly ordered.  Mutation
// times are computed exactly as `apply` writes them.
auto Node_hmc::times_strictly_ordered(const std::vector<double>& ages) const -> bool {
  auto t_of = [&](Node_index v) { return pos_[v] >= 0 ? t_ref_ - ages[pos_[v]] : tree_->at(v).t; };
  for (Node_index c = 0; c != std::ssize(*tree_); ++c) {
    if (c == tree_->root) { continue; }
    auto t_p2 = t_of(tree_->at(c).parent), t_c2 = t_of(c);
    if (not (t_p2 < t_c2)) { return false; }
    auto prev = t_p2;
    for (auto k = mutation_begin_[c]; k != mutation_begin_[c + 1]; ++k) {
      auto t = t_p2 + mutation_fraction_[k] * (t_c2 - t_p2);
      if (not (t > t_p2 && t < t_c2)) { return false; }
      if (mutation_strictly_after_previous_[k] && not (t > prev)) { return false; }
      prev = t;
    }
  }
  return true;
}

auto Node_hmc::mu_of(const std::vector<double>& q) const -> double {
  return i_psi_ >= 0 ? std::exp(q[i_psi_] - q[0]) : params_.mu;
}

auto Node_hmc::pop_model_of(const std::vector<double>& q) const -> std::shared_ptr<const Pop_model> {
  const Pop_model& pop = *params_.pop_model;
  if (pop_kind_ == Pop_kind::exponential) {
    const auto& e = static_cast<const Exp_pop_model&>(pop);
    auto n0 = i_phi1_ >= 0 ? std::exp(q[i_phi1_] + q[0]) : e.pop_at_t0();
    auto g = i_phi2_ >= 0 ? q[i_phi2_] * std::exp(-q[0]) : e.growth_rate();
    return std::make_shared<Exp_pop_model>(e.t0(), n0, g, e.min_pop());
  }
  if (pop_kind_ == Pop_kind::skygrid && i_phi0_ >= 0) {
    const auto& s = static_cast<const Skygrid_pop_model&>(pop);
    auto level = q[i_phi0_] + q[0];
    auto gamma = skygrid_shape_;
    for (auto& g : gamma) { g += level; }
    return std::make_shared<Skygrid_pop_model>(s.x(), std::move(gamma), s.type());
  }
  return params_.pop_model;
}

auto Node_hmc::log_extra(const std::vector<double>& q) const -> double {
  auto ages = std::vector<double>{}, r = std::vector<double>{};
  ages_of(q, ages, r);
  auto age_of_node = [&](Node_index v) { return pos_[v] >= 0 ? ages[pos_[v]] : t_ref_ - tree_->at(v).t; };
  auto result = q[0];
  for (auto i = 1; i < std::ssize(inner_); ++i) {
    result += std::log(ages[parent_pos_[i]] - anchor_[i]) + log_r_one_minus_r(q[i]);
  }
  if (i_psi_ >= 0) { result += q[i_psi_] - q[0]; }
  if (i_phi1_ >= 0) { result += q[i_phi1_] + q[0]; }
  if (i_phi2_ >= 0) { result -= q[0]; }
  for (Node_index c = 0; c != std::ssize(*tree_); ++c) {
    if (c == tree_->root || branch_mutations_[c] == 0) { continue; }
    result += branch_mutations_[c] * std::log(age_of_node(tree_->at(c).parent) - age_of_node(c));
  }
  return result;
}

auto Node_hmc::log_density(const std::vector<double>& q, std::vector<double>* gradient, Node_hmc_outside* why) const
    -> std::optional<double> {
  auto outside = [&](Node_hmc_outside reason) -> std::optional<double> {
    if (why != nullptr) { *why = reason; }
    return std::nullopt;
  };
  if (why != nullptr) { *why = Node_hmc_outside::none; }
  for (auto x : q) { if (not std::isfinite(x)) { return outside(Node_hmc_outside::not_finite); } }

  auto num_inner = static_cast<int>(inner_.size());
  auto ages = std::vector<double>{}, r = std::vector<double>{};
  ages_of(q, ages, r);
  if (not (ages[0] <= params_.max_root_age)) { return outside(Node_hmc_outside::root_beyond_grid); }
  auto age_of_node = [&](Node_index v) { return pos_[v] >= 0 ? ages[pos_[v]] : t_ref_ - tree_->at(v).t; };

  // A diverging trajectory can underflow or overflow the exponentials of the parameter coordinates; such points are
  // outside the support and must be caught before a population model is built from them
  auto positive_finite = [](double x) { return x > 0.0 && std::isfinite(x); };
  if (not positive_finite(mu_of(q))) { return outside(Node_hmc_outside::not_finite); }
  if (pop_kind_ == Pop_kind::exponential) {
    if (i_phi1_ >= 0 && not positive_finite(std::exp(q[i_phi1_] + q[0]))) { return outside(Node_hmc_outside::not_finite); }
    if (i_phi2_ >= 0 && not std::isfinite(q[i_phi2_] * std::exp(-q[0]))) { return outside(Node_hmc_outside::not_finite); }
  } else if (pop_kind_ == Pop_kind::skygrid && i_phi0_ >= 0 && not std::isfinite(q[i_phi0_] + q[0])) {
    return outside(Node_hmc_outside::not_finite);
  }

  if (not times_strictly_ordered(ages)) { return outside(Node_hmc_outside::not_finite); }

  auto mu = mu_of(q);
  auto pop = pop_model_of(q);
  const auto eta = q[0];
  auto n0 = 0.0, g = 0.0;
  if (pop_kind_ == Pop_kind::exponential) {
    const auto& e = static_cast<const Exp_pop_model&>(*pop);
    n0 = e.pop_at_t0();
    g = e.growth_rate();
    if (i_phi2_ >= 0 && (g < params_.g_min || g > params_.g_max)) { return outside(Node_hmc_outside::growth_rate_bound); }
  } else if (pop_kind_ == Pop_kind::skygrid) {
    for (auto value : static_cast<const Skygrid_pop_model&>(*pop).gamma()) {
      if (not (std::abs(value) <= params_.max_abs_gamma)) { return outside(Node_hmc_outside::skygrid_range); }
    }
  }

  // Sequence part
  auto value = static_cast<double>(total_mutations_) * std::log(mu);
  auto sum_rate_length = 0.0;
  for (Node_index c = 0; c != std::ssize(*tree_); ++c) {
    if (c == tree_->root) { continue; }
    auto length = age_of_node(tree_->at(c).parent) - age_of_node(c);
    if (not (length > 0.0 && std::isfinite(length))) { return outside(Node_hmc_outside::not_finite); }
    sum_rate_length += branch_rate_[c] * length;
    if (branch_mutations_[c] > 0) { value += branch_mutations_[c] * std::log(length); }
  }
  value -= mu * sum_rate_length;

  // Exact Kingman density
  auto events = Coalescent_event_times{};
  for (auto a : tip_ages_) { events.tip_times.push_back(t_ref_ - a); }
  for (auto a : ages) { events.coalescence_times.push_back(t_ref_ - a); }
  auto exp_stats = std::optional<Exp_coalescent_stats>{};
  if (pop_kind_ == Pop_kind::exponential) {
    const auto& e = static_cast<const Exp_pop_model&>(*pop);
    exp_stats = calc_exp_coalescent_stats(events, e.t0());
    if (e.min_pop() > 0.0 && not exp_coalescent_floor_inactive(*exp_stats, n0, g, e.min_pop())) {
      return outside(Node_hmc_outside::population_floor);
    }
  }
  auto log_kingman = calc_exact_coalescent_log_prior(events, *pop);
  if (not std::isfinite(log_kingman)) { return outside(Node_hmc_outside::not_finite); }
  value += log_kingman;

  // Calibrations
  if (params_.calibrations != nullptr) {
    for (auto k = 0; k != std::ssize(calibration_pos_); ++k) {
      const auto& cal = params_.calibrations->calibrations[k];
      auto log_f = cal.log_density_at(t_ref_ - ages[calibration_pos_[k]]);
      if (not std::isfinite(log_f)) { return outside(Node_hmc_outside::calibration_bound); }
      value += log_f;
    }
  }

  // Priors of the moving parameters
  if (i_psi_ >= 0) { value += (params_.mu_prior_alpha - 1.0) * std::log(mu) - params_.mu_prior_beta * mu; }
  if (i_phi1_ >= 0) { value += -(params_.inv_n0_prior_alpha + 1.0) * std::log(n0) - params_.inv_n0_prior_beta / n0; }
  if (i_phi2_ >= 0) { value += -std::abs(g - params_.g_prior_mu) / params_.g_prior_scale; }
  auto gamma_bar = 0.0;
  if (i_phi0_ >= 0) {
    const auto& gamma = static_cast<const Skygrid_pop_model&>(*pop).gamma();
    for (auto x : gamma) { gamma_bar += x; }
    gamma_bar /= static_cast<double>(gamma.size());
    value += -params_.skygrid_inv_nbar_prior_alpha * gamma_bar - params_.skygrid_inv_nbar_prior_beta * std::exp(-gamma_bar);
    if (params_.skygrid_barrier_enabled) {
      for (auto x : gamma) {
        if (x < params_.skygrid_barrier_loc) { value -= std::pow((params_.skygrid_barrier_loc - x) / params_.skygrid_barrier_scale, 2); }
      }
    }
  }

  // Jacobian
  value += eta;
  for (auto i = 1; i < num_inner; ++i) { value += std::log(ages[parent_pos_[i]] - anchor_[i]) + log_r_one_minus_r(q[i]); }
  if (i_psi_ >= 0) { value += std::log(mu); }
  if (i_phi1_ >= 0) { value += std::log(n0); }
  if (i_phi2_ >= 0) { value -= eta; }

  if (gradient == nullptr) { return value; }

  // Gradient (doc section 3).  dF/da for every inner node:
  auto g_a = std::vector<double>(num_inner, 0.0);
  for (Node_index c = 0; c != std::ssize(*tree_); ++c) {
    if (c == tree_->root) { continue; }
    auto p = tree_->at(c).parent;
    auto length = age_of_node(p) - age_of_node(c);
    auto d = branch_mutations_[c] / length - mu * branch_rate_[c];
    g_a[pos_[p]] += d;
    if (pos_[c] >= 0) { g_a[pos_[c]] -= d; }
  }
  for (auto i = 1; i < num_inner; ++i) { g_a[parent_pos_[i]] += 1.0 / (ages[parent_pos_[i]] - anchor_[i]); }

  // Kingman: walking back in age, K lineages just below each coalescence
  auto d_log_N_d_age = [&](double a) -> double {
    switch (pop_kind_) {
      case Pop_kind::exponential: return -g;
      case Pop_kind::constant: return 0.0;
      case Pop_kind::skygrid: {
        const auto& s = static_cast<const Skygrid_pop_model&>(*pop);
        if (s.type() != Skygrid_pop_model::Type::k_log_linear) { return 0.0; }
        auto k = s.interval_containing_t(t_ref_ - a);
        if (k <= 0 || k > s.M()) { return 0.0; }
        return -(s.gamma(k) - s.gamma(k - 1)) / (s.x(k) - s.x(k - 1));
      }
    }
    return 0.0;
  };
  auto order = std::vector<std::pair<double, int>>{};  // (age, inner position or -1 for a tip)
  order.reserve(tip_ages_.size() + ages.size());
  for (auto a : tip_ages_) { order.emplace_back(a, -1); }
  for (auto i = 0; i != num_inner; ++i) { order.emplace_back(ages[i], i); }
  std::ranges::sort(order);
  auto K = 0;
  auto sum_log_N_coal = 0.0;
  for (const auto& [a, i] : order) {
    if (i < 0) { ++K; continue; }
    auto N = pop->pop_at_time(t_ref_ - a);
    sum_log_N_coal += std::log(N);
    g_a[i] += -(K - 1) / N - d_log_N_d_age(a);
    --K;
  }

  if (params_.calibrations != nullptr) {
    for (auto k = 0; k != std::ssize(calibration_pos_); ++k) {
      const auto& cal = params_.calibrations->calibrations[k];
      auto i = calibration_pos_[k];
      g_a[i] -= cal.d_log_density_at(t_ref_ - ages[i]);  // a = t_ref - t
    }
  }

  // Post-order: derivative with every ratio below held fixed
  auto G = g_a;
  for (auto i = num_inner - 1; i >= 0; --i) {
    for (auto j : inner_children_[i]) { G[i] += r[j] * G[j]; }
  }

  auto& grad = *gradient;
  grad.assign(q.size(), 0.0);
  for (auto i = 1; i < num_inner; ++i) {
    grad[i] = G[i] * (ages[parent_pos_[i]] - anchor_[i]) * r[i] * (1.0 - r[i]) + (1.0 - 2.0 * r[i]);
  }
  grad[0] = G[0] * std::exp(eta) + 1.0;
  if (i_psi_ >= 0) {
    auto dF = static_cast<double>(total_mutations_) - mu * sum_rate_length + (params_.mu_prior_alpha - 1.0)
        - params_.mu_prior_beta * mu + 1.0;
    grad[i_psi_] = dF;
    grad[0] -= dF;
  }
  if (pop_kind_ == Pop_kind::exponential && (i_phi1_ >= 0 || i_phi2_ >= 0)) {
    auto S = exp_coalescent_intensity_sum(*exp_stats, g);
    if (i_phi1_ >= 0) {
      auto dF = S / n0 - exp_stats->n_coal - (params_.inv_n0_prior_alpha + 1.0) + params_.inv_n0_prior_beta / n0 + 1.0;
      grad[i_phi1_] = dF;
      grad[0] += dF;
    }
    if (i_phi2_ >= 0) {
      auto dF_dg = -exp_stats->sum_coal_dt - exp_coalescent_intensity_sum_dg(*exp_stats, g) / n0
          - (g > params_.g_prior_mu ? 1.0 : g < params_.g_prior_mu ? -1.0 : 0.0) / params_.g_prior_scale;
      grad[i_phi2_] = std::exp(-eta) * dF_dg;
      grad[0] += -g * dF_dg - 1.0;
    }
  }
  if (i_phi0_ >= 0) {
    // d log P / d level = -n_coal + I, I = sum_j c_j int 1/N = -log P - sum_i log N(t_i)
    auto intensity = -log_kingman - sum_log_N_coal;
    auto dF = -static_cast<double>(num_inner) + intensity
        - params_.skygrid_inv_nbar_prior_alpha + params_.skygrid_inv_nbar_prior_beta * std::exp(-gamma_bar);
    if (params_.skygrid_barrier_enabled) {
      for (auto x : static_cast<const Skygrid_pop_model&>(*pop).gamma()) {
        if (x < params_.skygrid_barrier_loc) {
          dF += 2.0 * (params_.skygrid_barrier_loc - x) / (params_.skygrid_barrier_scale * params_.skygrid_barrier_scale);
        }
      }
    }
    grad[i_phi0_] = dF;
    grad[0] += dF;
  }
  return value;
}

auto Node_hmc::apply(const std::vector<double>& q, Phylo_tree& tree) const -> std::optional<Values> {
  auto ages = std::vector<double>{}, r = std::vector<double>{};
  ages_of(q, ages, r);
  auto new_t = [&](Node_index v) { return pos_[v] >= 0 ? t_ref_ - ages[pos_[v]] : tree.at(v).t; };
  // Mutations first, while `tree` still holds the old times
  for (Node_index c = 0; c != std::ssize(tree); ++c) {
    if (c == tree.root) { continue; }
    auto& node = tree.at(c);
    auto t_p = tree.at(node.parent).t, t_c = node.t;
    auto t_p2 = new_t(node.parent), t_c2 = new_t(c);
    if (not (t_p2 < t_c2)) { return std::nullopt; }
    auto prev_old = t_p, prev_new = t_p2;
    for (auto& m : node.mutations) {
      auto f = (m.t - t_p) / (t_c - t_p);
      auto t = t_p2 + f * (t_c2 - t_p2);
      if (not (t > t_p2 && t < t_c2)) { return std::nullopt; }
      if (m.t > prev_old && not (t > prev_new)) { return std::nullopt; }
      prev_old = m.t;
      prev_new = t;
      m.t = t;
    }
  }
  for (auto i = 0; i != std::ssize(inner_); ++i) { tree.at(inner_[i]).t = t_ref_ - ages[i]; }
  return Values{.mu = mu_of(q), .pop_model = pop_model_of(q)};
}

}  // namespace delphy
