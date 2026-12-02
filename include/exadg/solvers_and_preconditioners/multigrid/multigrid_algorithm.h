/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program. If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_MULTIGRID_ALGORITHM_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_MULTIGRID_ALGORITHM_H_

// deal.II
#include <deal.II/base/function_lib.h>
#include <deal.II/base/timer.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/multigrid/mg_matrix.h>
#include <deal.II/multigrid/mg_smoother.h>
#include <deal.II/multigrid/mg_tools.h>
#include <deal.II/multigrid/multigrid.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/split_phase_coarse_solver.h>
#include <exadg/solvers_and_preconditioners/multigrid/transfer_base.h>
#include <exadg/utilities/timer_tree.h>

/*
 * Per-level timings of the V-cycle. Off by default; activate by compiling ExaDG with
 * -DEXADG_MULTIGRID_TIMING=1 (e.g. in CMAKE_CXX_FLAGS). The TimerTree prints the MPI average of
 * the wall times, which include the time spent waiting in the communication of each level.
 */
#ifndef EXADG_MULTIGRID_TIMING
#  define EXADG_MULTIGRID_TIMING 0
#endif

namespace ExaDG
{
/*
 * Re-implementation of multigrid preconditioner (V-cycle) in order to have more direct control over
 * its individual components and avoid inner products and other expensive stuff.
 */
template<typename VectorType, typename MatrixType, typename SmootherType>
class MultigridAlgorithm
{
public:
  MultigridAlgorithm(dealii::MGLevelObject<std::shared_ptr<MatrixType>> const &   matrix,
                     dealii::MGCoarseGridBase<VectorType> const &                 coarse,
                     MultigridTransferBase<VectorType> const &                    transfer,
                     dealii::MGLevelObject<std::shared_ptr<SmootherType>> const & smoother,
                     MPI_Comm const &                                             comm,
                     unsigned int const                                           n_cycles = 1,
                     unsigned int const additive_levels      = 0,
                     bool const         overlap_coarse_solve = false,
                     bool const         additive_hybrid      = false)
    : minlevel(matrix.min_level()),
      maxlevel(matrix.max_level()),
      defect(minlevel, maxlevel),
      solution(minlevel, maxlevel),
      t(minlevel, maxlevel),
      matrix(&matrix, typeid(*this).name()),
      coarse(&coarse, typeid(*this).name()),
      transfer(transfer),
      smoother(&smoother, typeid(*this).name()),
      mpi_comm(comm),
      n_cycles(n_cycles),
      additive_top_level(std::min(minlevel + additive_levels, maxlevel)),
      split_phase_coarse(nullptr),
      additive_hybrid(additive_hybrid)
  {
    AssertThrow(n_cycles == 1, dealii::ExcNotImplemented());

    if(additive_levels > 0 and overlap_coarse_solve)
    {
      split_phase_coarse = dynamic_cast<SplitPhaseCoarseSolver<VectorType> const *>(&coarse);
      AssertThrow(split_phase_coarse != nullptr,
                  dealii::ExcMessage("Overlapping the coarse solve requires a coarse-grid solver "
                                     "with split-phase communication (ReplicatedDirect)."));
    }

    for(unsigned int level = minlevel; level <= maxlevel; ++level)
    {
      matrix[level]->initialize_dof_vector(solution[level]);
      defect[level] = solution[level];
      t[level]      = solution[level];
    }

    timer_tree = std::make_shared<TimerTree>();

    level_names.resize(maxlevel + 1);
    for(unsigned int level = minlevel; level <= maxlevel; ++level)
      level_names[level] = "level " + std::to_string(level) + " (" +
                           std::to_string(solution[level].size()) + " DoFs)";
  }

  /**
   * Replace the label of a level in the timer output, e.g. by one that contains the h-level and
   * the polynomial degree.
   */
  void
  set_level_name(unsigned int const level, std::string const & name)
  {
    AssertIndexRange(level, level_names.size());
    level_names[level] = name;
  }

  template<class OtherVectorType>
  void
  vmult(OtherVectorType & dst, OtherVectorType const & src) const
  {
#if EXADG_MULTIGRID_TIMING
    dealii::Timer timer;
#endif

    for(unsigned int i = minlevel; i < maxlevel; i++)
    {
      defect[i] = 0.0;
    }
    defect[maxlevel].copy_locally_owned_data_from(src);

    v_cycle(maxlevel, false);

    dst.copy_locally_owned_data_from(solution[maxlevel]);

#if EXADG_MULTIGRID_TIMING
    timer_tree->insert({"Multigrid"}, timer.wall_time());
#endif
  }

  template<class OtherVectorType>
  unsigned int
  solve(OtherVectorType & dst, OtherVectorType const & src) const
  {
    defect[maxlevel].copy_locally_owned_data_from(src);

    solution[maxlevel].copy_locally_owned_data_from(dst);

    VectorType residual;
    (*matrix)[maxlevel]->initialize_dof_vector(residual);

    // calculate residual and check convergence
    double const norm_r_0 = calculate_residual(residual);
    double       norm_r   = norm_r_0;

    int const    max_iter = 1000;
    double const abstol   = 1.e-12;
    double const reltol   = 1.e-6;

    int  n_iter    = 0;
    bool converged = norm_r_0 < abstol;
    while(not converged)
    {
      for(unsigned int i = minlevel; i < maxlevel; i++)
      {
        defect[i] = 0.0;
      }

      v_cycle(maxlevel, true);

      // calculate residual and check convergence
      norm_r = calculate_residual(residual);
      std::cout << "Norm of residual = " << norm_r << std::endl;
      converged = (norm_r < abstol or norm_r / norm_r_0 < reltol or n_iter >= max_iter);

      ++n_iter;
    }

    dst.copy_locally_owned_data_from(solution[maxlevel]);

    return n_iter;
  }

  template<class OtherVectorType>
  double
  calculate_residual(OtherVectorType & residual) const
  {
    (*matrix)[maxlevel]->vmult(residual, solution[maxlevel]);
    residual.sadd(-1.0, 1.0, defect[maxlevel]);
    return residual.l2_norm();
  }

  std::shared_ptr<TimerTree>
  get_timings() const
  {
    return timer_tree;
  }

private:
  /**
   * Implements the V-cycle
   */
  void
  v_cycle(unsigned int const level, bool const multigrid_is_a_solver) const
  {
#if EXADG_MULTIGRID_TIMING
    dealii::Timer      timer;
    std::string const & name = level_names[level];
    auto const          lap  = [&](char const * phase) {
      double const t = timer.wall_time();
      timer_tree->insert({"Multigrid", name, phase}, t);
      timer_tree->insert({"Multigrid", name}, t);
      timer.restart();
    };
#  define EXADG_MG_LAP(phase) lap(phase)
#else
#  define EXADG_MG_LAP(phase) \
    do                        \
    {                         \
    } while(false)
#endif

    // additive treatment of the levels minlevel, ..., additive_top_level
    if(additive_top_level > minlevel and level == additive_top_level)
    {
      AssertThrow(not multigrid_is_a_solver,
                  dealii::ExcMessage("The additive cycle is only implemented as preconditioner."));
      additive_cycle(level);
    }
    // call coarse grid solver
    else if(level == minlevel)
    {
      (*coarse)(level, solution[level], defect[level]);
      EXADG_MG_LAP("Coarse-grid solver");
    }
    else
    {
      // pre-smoothing
      if(multigrid_is_a_solver)
      {
        // One has to take into account the initial guess of the solution when used as a solver
        // and, therefore, call the function step().
        (*smoother)[level]->step(solution[level], defect[level]);
      }
      else
      {
        // We can assume that solution[level] = 0 when used as a preconditioner
        // and, therefore, call the function vmult(), which makes use of this assumption
        // in order to apply optimizations (e.g., one does not need to evaluate the residual in
        // the first iteration of the smoother).
        (*smoother)[level]->vmult(solution[level], defect[level]);
      }
      EXADG_MG_LAP("Pre-smoothing");

      // residual
      (*matrix)[level]->vmult_interface_down(t[level], solution[level]);
      t[level].sadd(-1.0, 1.0, defect[level]);
      EXADG_MG_LAP("Residual");

      // restriction
      transfer.restrict_and_add(level, defect[level - 1], t[level]);
      EXADG_MG_LAP("Restriction");

      // coarse grid correction
      v_cycle(level - 1, false);
#if EXADG_MULTIGRID_TIMING
      timer.restart();
#endif

      // prolongation
      transfer.prolongate_and_add(level, solution[level], solution[level - 1]);
      EXADG_MG_LAP("Prolongation");

      // post-smoothing
      (*smoother)[level]->step(solution[level], defect[level]);
      EXADG_MG_LAP("Post-smoothing");
    }

#undef EXADG_MG_LAP
  }

  /**
   * Additive (BPX-type) treatment of the levels minlevel, ..., top: the defect of level top is
   * restricted to all coarser levels at once, every level l > minlevel computes its correction
   * with the symmetrized smoother (pre- and post-smoothing, i.e., S + S - S A S), the coarsest
   * level with the coarse-grid solver, and the corrections are prolongated and summed. The
   * corrections of the different levels are independent of each other, and the result is
   * symmetric (restriction = transpose of prolongation), so CG can be used as outer solver. With a
   * split-phase coarse solver, the communication of the coarse solve overlaps with the smoothing.
   */
  void
  additive_cycle(unsigned int const top) const
  {
#if EXADG_MULTIGRID_TIMING
    dealii::Timer       timer;
    std::string const & name = level_names[top];
    auto const          lap  = [&](char const * phase) {
      double const t = timer.wall_time();
      timer_tree->insert({"Multigrid", name, phase}, t);
      timer_tree->insert({"Multigrid", name}, t);
      timer.restart();
    };
#  define EXADG_MG_LAP(phase) lap(phase)
#else
#  define EXADG_MG_LAP(phase) \
    do                        \
    {                         \
    } while(false)
#endif

    // restriction of the defect to all coarser levels of the additive block
    for(unsigned int l = top; l > minlevel; --l)
      transfer.restrict_and_add(l, defect[l - 1], defect[l]);
    EXADG_MG_LAP("Additive: restriction");

    if(split_phase_coarse)
    {
      split_phase_coarse->start(defect[minlevel]);
      EXADG_MG_LAP("Additive: coarse start");
    }
    else
    {
      (*coarse)(minlevel, solution[minlevel], defect[minlevel]);
      EXADG_MG_LAP("Coarse-grid solver");
    }

    // independent smoothing corrections, finest level first (overlaps with the coarse solve). In
    // the hybrid variant, only the pre-smoothing is done here.
    for(unsigned int l = top; l > minlevel; --l)
    {
      (*smoother)[l]->vmult(solution[l], defect[l]);
      if(not additive_hybrid)
        (*smoother)[l]->step(solution[l], defect[l]);
    }
    EXADG_MG_LAP("Additive: smoothing");

    if(split_phase_coarse)
    {
      split_phase_coarse->finish(solution[minlevel]);
      EXADG_MG_LAP("Additive: coarse finish");
    }

    // sum up the corrections. Hybrid variant: post-smoothing on each level after the correction
    // of the coarser levels has been added (as in the V-cycle; only the coarse right-hand sides
    // are computed from the unsmoothed defect). Not symmetric -> use a flexible outer solver.
    for(unsigned int l = minlevel + 1; l <= top; ++l)
    {
      transfer.prolongate_and_add(l, solution[l], solution[l - 1]);
      if(additive_hybrid)
        (*smoother)[l]->step(solution[l], defect[l]);
    }
    EXADG_MG_LAP("Additive: prolongation (+ post-smoothing)");

#undef EXADG_MG_LAP
  }

  /**
   * Coarsest level.
   */
  unsigned int minlevel;

  /**
   * Finest level.
   */
  unsigned int maxlevel;

  /**
   * Input vector for the cycle. Contains the defect of the outer method
   * projected to the multilevel vectors.
   */
  mutable dealii::MGLevelObject<VectorType> defect;

  /**
   * The solution update after the multigrid step.
   */
  mutable dealii::MGLevelObject<VectorType> solution;

  /**
   * Auxiliary vector.
   */
  mutable dealii::MGLevelObject<VectorType> t;

  /**
   * The matrix for each level.
   */
  dealii::ObserverPointer<dealii::MGLevelObject<std::shared_ptr<MatrixType>> const> matrix;

  /**
   * The matrix for each level.
   */
  dealii::ObserverPointer<dealii::MGCoarseGridBase<VectorType> const> coarse;

  /**
   * Object for grid transfer.
   */
  MultigridTransferBase<VectorType> const & transfer;

  /**
   * The smoothing object.
   */
  dealii::ObserverPointer<dealii::MGLevelObject<std::shared_ptr<SmootherType>> const> smoother;

  MPI_Comm const mpi_comm;

  unsigned int const n_cycles;

  /**
   * The levels minlevel, ..., additive_top_level are treated additively (no additive treatment
   * if additive_top_level == minlevel).
   */
  unsigned int const additive_top_level;

  /**
   * Non-null if the coarse solve is split into start() and finish() in the additive cycle.
   */
  SplitPhaseCoarseSolver<VectorType> const * split_phase_coarse;

  /**
   * Hybrid additive cycle: post-smoothing on the top level of the additive block after summing up
   * the corrections of the coarser levels.
   */
  bool const additive_hybrid;

  std::shared_ptr<TimerTree> timer_tree;

  /**
   * Labels of the levels in the timer output.
   */
  std::vector<std::string> level_names;
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_MULTIGRID_ALGORITHM_H_ */
