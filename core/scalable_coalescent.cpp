#include "scalable_coalescent.h"

#include <cmath>

namespace delphy {

Scalable_coalescent_prior::Scalable_coalescent_prior(
    std::shared_ptr<const Pop_model> pop_model,
    Node_index num_nodes,
    double t_ref,
    double t_step)
    : pop_model_{std::move(pop_model)},
      node_infos_(num_nodes, {.t = t_ref, .is_tip = false}),
      k_bars_{},
      popsize_bars_{},
      t_ref_{t_ref},
      t_step_{t_step} {
  cells_before_t_ref_ = 0;

  // Conceptually, all tips and coalescences start out at t_ref
}

auto Scalable_coalescent_prior::reset(double t_step) -> void {
  // Send all tips and coalescences back to t_ref and clear all accumulated values
  t_step_ = t_step;
  for (auto& node_info : node_infos_) {
    node_info.t = t_ref_;
  }
  k_bars_.clear();
  popsize_bars_.clear();
  cells_before_t_ref_ = 0;
}

auto Scalable_coalescent_prior::reset(double t_step, double cell_growth) -> void {
  CHECK(cell_growth >= 1.0 && std::isfinite(cell_growth));
  cell_growth_ = cell_growth;
  reset(t_step);
}

auto Scalable_coalescent_prior::cell_for(double t) const -> int {
  if (cell_growth_ != 1.0) {
    // Cell offset f covers [geometric_t(f), geometric_t(f+1)), i.e., ages in (A(-f-1), A(-f)]
    auto age = t_ref_ - t;
    auto j = geometric_cell_of_age(age, t_step_, cell_growth_);
    auto f = (age == geometric_cell_age_bound(j, t_step_, cell_growth_)) ? -j : -j - 1;
    return f + cells_before_t_ref_;
  }
  return static_cast<int>(std::floor((t - t_ref_) / t_step_)) + cells_before_t_ref_;
}

auto Scalable_coalescent_prior::prepend_cells(int num_cells) -> void {
  cells_before_t_ref_ += num_cells;
  for (auto cell = num_cells - 1; cell >= 0; --cell) {
    k_bars_.push_front(1.0);   // The ancestors of the root node can go on forever
    auto popsize_bar = pop_model_->pop_integral(cell_lbound(cell), cell_ubound(cell)) / cell_width(cell);
    if (popsize_bar == 0.0) {
      popsize_bar = 1e-100;  // Stopgap
    }
    popsize_bars_.push_front(popsize_bar);
  }
}

auto Scalable_coalescent_prior::append_cells(int num_cells) -> void {
  auto first = static_cast<int>(std::ssize(k_bars_));
  for (auto cell = first; cell != first + num_cells; ++cell) {
    k_bars_.push_back(0.0);
    auto popsize_bar = pop_model_->pop_integral(cell_lbound(cell), cell_ubound(cell)) / cell_width(cell);
    if (popsize_bar == 0.0) {
      popsize_bar = 1e-100;  // Stopgap
    }
    popsize_bars_.push_back(popsize_bar);
  }
}

auto Scalable_coalescent_prior::assert_space(double t) -> void {
  if (estd::is_debug_enabled) {
    auto cell = cell_for(t);
    auto tot_cells = std::ssize(k_bars_);
    
    CHECK_GE(cell, 0);
    CHECK_LT(cell, tot_cells);
  }
}

auto Scalable_coalescent_prior::ensure_space(double t) -> void {
  auto cell = cell_for(t);
  auto tot_cells = std::ssize(k_bars_);

  if (cell_growth_ != 1.0) {
    if (cell < 0) {
      prepend_cells(-cell);
    } else if (cell >= tot_cells) {
      append_cells(static_cast<int>(cell - tot_cells + 1));
    }
  } else if (cell < 0) {
    auto num_cells_to_prepend = -cell;
    auto t_max_new = cell_lbound(0);
    for (auto i = 0; i != num_cells_to_prepend; ++i) {
      k_bars_.push_front(1.0);   // The ancestors of the root node can go on forever

      auto t_min_new = t_max_new - t_step_;
      auto popsize_bar = pop_model_->pop_integral(t_min_new, t_max_new) / t_step_;
      if (popsize_bar == 0.0) {
        popsize_bar = 1e-100;  // Stopgap
      }
      popsize_bars_.push_front(popsize_bar);

      t_max_new = t_min_new;
    }
    cells_before_t_ref_ += num_cells_to_prepend;

  } else if (cell >= tot_cells) {
    auto num_cells_to_append = cell - tot_cells + 1;
    auto t_min_new = cell_ubound(tot_cells - 1);
    for (auto i = 0; i != num_cells_to_append; ++i) {
      k_bars_.push_back(0.0);

      auto t_max_new = t_min_new + t_step_;
      auto popsize_bar = pop_model_->pop_integral(t_min_new, t_max_new) / t_step_;
      if (popsize_bar == 0.0) {
        popsize_bar = 1e-100;  // Stopgap
      }
      popsize_bars_.push_back(popsize_bar);
      t_min_new = t_max_new;
    }
  }

  assert_space(t);
}

auto Scalable_coalescent_prior::add_interval(double t_start, double t_end, double delta_k) -> void {
  if (t_start > t_end) {
    std::swap(t_start, t_end);
  }

  ensure_space(t_start);
  ensure_space(t_end);

  auto cell_start = cell_for(t_start);
  auto cell_end = cell_for(t_end);

  if (cell_start == cell_end) {
    k_bars_[cell_start] += delta_k * (t_end - t_start) / cell_width(cell_start);
  } else {
    // Handle partial overlaps with first and last cell
    auto iter = k_bars_.begin() + cell_start;
    *iter += delta_k * (cell_ubound(cell_start) - t_start) / cell_width(cell_start);
    ++iter;

    auto end = k_bars_.begin() + cell_end;
    *end += delta_k * (t_end - cell_lbound(cell_end)) / cell_width(cell_end);

    // The middle is easy
    while (iter != end) {
      *iter += delta_k;
      ++iter;
    }
  }
}

auto Scalable_coalescent_prior::displace_tip(Node_index node, double new_t) -> void {
  DCHECK(node_infos_.at(node).is_tip);
  auto old_t = node_infos_[node].t;
  if (old_t <= new_t) {
    add_interval(old_t, new_t, +1.0);
  } else {
    add_interval(new_t, old_t, -1.0);
  }
  node_infos_[node].t = new_t;
}

auto Scalable_coalescent_prior::displace_coalescence(Node_index node, double new_t) -> void {
  DCHECK(not node_infos_.at(node).is_tip);
  auto old_t = node_infos_[node].t;
  if (old_t <= new_t) {
    add_interval(old_t, new_t, -1.0);
  } else {
    add_interval(new_t, old_t, +1.0);
  }
  node_infos_[node].t = new_t;
}

auto Scalable_coalescent_prior::pop_model_changed(std::shared_ptr<const Pop_model> new_pop_model) -> void {
  pop_model_ = std::move(new_pop_model);
  
  auto tot_cells = std::ssize(k_bars_);
  auto t_min = cell_lbound(0);

  auto iter_popsize_bar = popsize_bars_.begin();
  for (auto cell = 0; cell != tot_cells; ++cell) {
    auto t_max = cell_growth_ != 1.0 ? cell_ubound(cell) : t_min + t_step_;

    auto popsize_bar = pop_model_->pop_integral(t_min, t_max) / cell_width(cell);
    CHECK(not std::isnan(popsize_bar));
    if (popsize_bar == 0.0) {
      popsize_bar = 1e-100;  // Stopgap
    }
    
    *iter_popsize_bar = popsize_bar;

    t_min = t_max;
    ++iter_popsize_bar;
  }
}

auto Scalable_coalescent_prior::calc_log_prior() const -> double {
  // -[int dt kbar(tree) * (kbar(tree) - 1) / (2 * Nbar(tree))] - sum_i log(N(t_i))
  auto result = 0.0;

  auto tot_cells = std::ssize(k_bars_);
  auto iter_k_bar = k_bars_.begin();
  auto iter_popsize_bar = popsize_bars_.begin();
  for (auto cell = 0; cell != tot_cells; ++cell) {
    auto kbar = *iter_k_bar;
    auto popsize_bar = *iter_popsize_bar;
    
    result -= cell_width(cell) * kbar * (kbar - 1) / (2.0 * popsize_bar);

    ++iter_k_bar;
    ++iter_popsize_bar;
  }

  for (const auto& node_info : node_infos_) {
    if (not node_info.is_tip) {
      result -= std::log(pop_model_->pop_at_time(node_info.t));
    }
  }

  return result;
}

auto Scalable_coalescent_prior::calc_delta_log_prior_after_displace_coalescence(int i, double new_t) -> double {
  // Gist: recap the loop from calc_log_prior, but only run from min(old_t, new_t) to max(old_t, new_t)
  auto delta_log_prior = 0.0;

  assert(not node_infos_.at(i).is_tip);
  auto old_t = node_infos_.at(i).t;

  if (old_t == new_t) { return 0.0; }
  auto adding_lineages = new_t < old_t;

  auto min_t = std::min(old_t, new_t);
  auto max_t = std::max(old_t, new_t);

  ensure_space(old_t);
  ensure_space(new_t);

  auto cell_start = cell_for(min_t);
  auto cell_end = cell_for(max_t);

  if (cell_start == cell_end) {
    auto kbar = k_bars_[cell_start];
    auto popsize_bar = popsize_bars_[cell_start];
    auto width = cell_width(cell_start);
    auto delta_kbar = (adding_lineages ? +1.0 : -1.0) * (max_t - min_t) / width;
    delta_log_prior -=
        width * ((kbar + delta_kbar) * (kbar + delta_kbar - 1) - kbar * (kbar - 1)) / (2 * popsize_bar);

  } else {
    // Handle ends specially
    auto iter_k_bar = k_bars_.begin() + cell_start;
    auto iter_popsize_bar = popsize_bars_.begin() + cell_start;
    auto kbar = *iter_k_bar;
    auto popsize_bar = *iter_popsize_bar;
    auto width = cell_width(cell_start);
    auto delta_kbar = (adding_lineages ? +1.0 : -1.0) * (cell_ubound(cell_start) - min_t) / width;

    delta_log_prior -=
        width * ((kbar + delta_kbar) * (kbar + delta_kbar - 1) - kbar * (kbar - 1)) / (2 * popsize_bar);

    ++iter_k_bar;
    ++iter_popsize_bar;

    for (auto cell = cell_start + 1; cell < cell_end; ++cell) {
      kbar = *iter_k_bar;
      popsize_bar = *iter_popsize_bar;
      delta_kbar = (adding_lineages ? +1.0 : -1.0);
      width = cell_width(cell);
      delta_log_prior -=
          width * ((kbar + delta_kbar) * (kbar + delta_kbar - 1) - kbar * (kbar - 1)) / (2 * popsize_bar);
      ++iter_k_bar;
      ++iter_popsize_bar;
    }

    kbar = *iter_k_bar;
    popsize_bar = *iter_popsize_bar;
    width = cell_width(cell_end);
    delta_kbar = (adding_lineages ? +1.0 : -1.0) * (max_t - cell_lbound(cell_end)) / width;

    delta_log_prior -=
        width * ((kbar + delta_kbar) * (kbar + delta_kbar - 1) - kbar * (kbar - 1)) / (2 * popsize_bar);
  }

  // Add factor from 1/N(tree)
  delta_log_prior -= std::log(pop_model_->pop_at_time(new_t) / pop_model_->pop_at_time(old_t));

  return delta_log_prior;
}

}  // namespace delphy
