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
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_REPLICATED_DIRECT_COARSE_SOLVER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_REPLICATED_DIRECT_COARSE_SOLVER_H_

// C++
#include <algorithm>
#include <cstdlib>
#include <string>

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/sparsity_pattern.h>
#include <deal.II/lac/vector.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/coarse_grid_solvers.h>
#include <exadg/solvers_and_preconditioners/multigrid/split_phase_coarse_solver.h>

namespace ExaDG
{
/**
 * Communication-avoiding coarse-grid solver: the (small) coarse matrix is assembled once and
 * LU-factorized redundantly on every MPI rank. Each application gathers the coarse right-hand side
 * on all ranks with a single MPI_Allgatherv, solves locally, and every rank keeps its locally owned
 * part of the solution. Hence, there is exactly one collective per coarse solve and no scatter.
 * The coarse solve is exact.
 *
 * The coarse matrix is computed by applying the (matrix-free) operator to unit vectors, i.e., the
 * setup costs n operator applications and n^2 memory per rank. It is therefore intended for small
 * coarse problems (n of a few thousand at most). The operator has to be non-singular, e.g., by
 * a constrained DoF in case of a pure Neumann/periodic problem (as done for continuous elements).
 */
template<typename Operator>
class MGCoarseReplicatedDirect
  : public CoarseGridSolverBase<Operator>,
    public SplitPhaseCoarseSolver<
      dealii::LinearAlgebra::distributed::Vector<typename Operator::value_type>>
{
public:
  typedef typename Operator::value_type                               MultigridNumber;
  typedef dealii::LinearAlgebra::distributed::Vector<MultigridNumber> VectorType;

  MGCoarseReplicatedDirect(Operator const & coarse_operator_in,
                           bool const       initialize,
                           MPI_Comm const & comm_in,
                           unsigned int     max_size = 5000)
    : coarse_operator(coarse_operator_in), comm(comm_in), max_size(max_size)
  {
    // communication of the split-phase (overlapped) variant: allreduce (default) or allgatherv
    char const * env      = std::getenv("EXADG_SPLIT_PHASE_COLLECTIVE");
    split_phase_allreduce = not(env != nullptr and std::string(env) == "allgatherv");

    if(initialize)
      update();
  }

  void
  update() final
  {
    VectorType src, dst;
    coarse_operator.initialize_dof_vector(src);
    coarse_operator.initialize_dof_vector(dst);

    n = src.size();
    AssertThrow(n <= max_size,
                dealii::ExcMessage("MGCoarseReplicatedDirect: coarse problem with " +
                                   std::to_string(n) + " DoFs is too large (limit " +
                                   std::to_string(max_size) + ")."));

    dealii::IndexSet const & owned = src.get_partitioner()->locally_owned_range();
    AssertThrow(owned.is_contiguous() or owned.n_elements() == 0,
                dealii::ExcMessage("MGCoarseReplicatedDirect: non-contiguous ownership."));

    unsigned int const n_procs = dealii::Utilities::MPI::n_mpi_processes(comm);
    int const          n_local = static_cast<int>(owned.n_elements());

    // ownership layout (contiguous ranges in rank order)
    counts.resize(n_procs);
    displacements.resize(n_procs);
    MPI_Allgather(&n_local, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
    displacements[0] = 0;
    for(unsigned int p = 1; p < n_procs; ++p)
      displacements[p] = displacements[p - 1] + counts[p - 1];
    AssertThrow(static_cast<dealii::types::global_dof_index>(displacements[n_procs - 1] +
                                                             counts[n_procs - 1]) == n,
                dealii::ExcInternalError());
    AssertThrow(n_local == 0 or
                  static_cast<int>(owned.nth_index_in_set(0)) ==
                    displacements[dealii::Utilities::MPI::this_mpi_process(comm)],
                dealii::ExcMessage("MGCoarseReplicatedDirect: unexpected ownership order."));

    // compute the locally owned rows of all columns: A(:, j) = A e_j
    std::vector<double> local_columns(static_cast<std::size_t>(n_local) * n);
    for(dealii::types::global_dof_index j = 0; j < n; ++j)
    {
      src = 0.;
      if(owned.is_element(j))
        src(j) = 1.;
      coarse_operator.vmult(dst, src);
      for(int i = 0; i < n_local; ++i)
        local_columns[static_cast<std::size_t>(j) * n_local + i] = dst.local_element(i);
    }

    // gather the full matrix on all ranks (column blocks in rank order)
    std::vector<int> counts_matrix(n_procs), displacements_matrix(n_procs);
    for(unsigned int p = 0; p < n_procs; ++p)
    {
      counts_matrix[p]        = counts[p] * static_cast<int>(n);
      displacements_matrix[p] = displacements[p] * static_cast<int>(n);
    }
    std::vector<double> all_columns(static_cast<std::size_t>(n) * n);
    MPI_Allgatherv(local_columns.data(),
                   n_local * static_cast<int>(n),
                   MPI_DOUBLE,
                   all_columns.data(),
                   counts_matrix.data(),
                   displacements_matrix.data(),
                   MPI_DOUBLE,
                   comm);

    auto const entry = [&](unsigned int const p, dealii::types::global_dof_index const j, int const i) {
      return all_columns[static_cast<std::size_t>(displacements_matrix[p]) +
                         static_cast<std::size_t>(j) * counts[p] + i];
    };

    std::string method;
    use_dense_inverse = (n <= dense_inverse_limit);
    if(use_dense_inverse)
    {
      // small problem: explicit inverse, applied as a dense matrix-vector product in single
      // precision (row-major, contiguous)
      dealii::LAPACKFullMatrix<double> matrix(n, n);
      for(unsigned int p = 0; p < n_procs; ++p)
        for(dealii::types::global_dof_index j = 0; j < n; ++j)
          for(int i = 0; i < counts[p]; ++i)
            matrix(displacements[p] + i, j) = entry(p, j, i);
      matrix.invert();
      // each rank only keeps its locally owned rows of the inverse
      unsigned int const offset = displacements[dealii::Utilities::MPI::this_mpi_process(comm)];
      inverse.resize(static_cast<std::size_t>(n_local) * n);
      for(int i = 0; i < n_local; ++i)
        for(dealii::types::global_dof_index j = 0; j < n; ++j)
          inverse[static_cast<std::size_t>(i) * n + j] = static_cast<float>(matrix(offset + i, j));
      rhs_float.resize(n);
      method = "dense inverse (float, locally owned rows)";
    }
    else
    {
#ifdef DEAL_II_WITH_UMFPACK
      // larger problem: sparse LU factorization
      dealii::DynamicSparsityPattern dsp(n, n);
      for(unsigned int p = 0; p < n_procs; ++p)
        for(dealii::types::global_dof_index j = 0; j < n; ++j)
          for(int i = 0; i < counts[p]; ++i)
            if(entry(p, j, i) != 0.)
              dsp.add(displacements[p] + i, j);
      sparsity_pattern.copy_from(dsp);
      sparse_matrix.reinit(sparsity_pattern);
      for(unsigned int p = 0; p < n_procs; ++p)
        for(dealii::types::global_dof_index j = 0; j < n; ++j)
          for(int i = 0; i < counts[p]; ++i)
            if(entry(p, j, i) != 0.)
              sparse_matrix.set(displacements[p] + i, j, entry(p, j, i));
      sparse_lu.initialize(sparse_matrix);
      method = "sparse LU (UMFPACK), nnz = " + std::to_string(sparse_matrix.n_nonzero_elements());
#else
      AssertThrow(false, dealii::ExcMessage("MGCoarseReplicatedDirect: needs UMFPACK."));
#endif
    }

    rhs_local.resize(n_local);
    rhs_full.resize(n);
    solution.reinit(n);

    if(dealii::Utilities::MPI::this_mpi_process(comm) == 0)
      std::cout << "  Replicated direct coarse solver: " << n << " DoFs, " << method
                << ", on each of " << n_procs << " ranks (split-phase collective: "
                << (split_phase_allreduce ? "Iallreduce" : "Iallgatherv") << ")" << std::endl;
  }

  void
  operator()(unsigned int const level, VectorType & dst, VectorType const & src) const final
  {
    AssertThrow(level == 0, dealii::ExcNotImplemented());

    unsigned int const n_local = src.locally_owned_size();
    for(unsigned int i = 0; i < n_local; ++i)
      rhs_local[i] = src.local_element(i);

    double const t0 = MPI_Wtime();
    MPI_Allgatherv(rhs_local.data(),
                   static_cast<int>(n_local),
                   MPI_DOUBLE,
                   rhs_full.data(),
                   counts.data(),
                   displacements.data(),
                   MPI_DOUBLE,
                   comm);
    time_gather += MPI_Wtime() - t0;

    local_solve(dst);
  }

  /**
   * Starts the non-blocking gather of the coarse right-hand side (MPI_Iallgatherv).
   */
  void
  start(VectorType const & src) const final
  {
    AssertThrow(request == MPI_REQUEST_NULL,
                dealii::ExcMessage("MGCoarseReplicatedDirect: start() called twice."));

    unsigned int const n_local = src.locally_owned_size();

    if(split_phase_allreduce)
    {
      // Non-blocking allgatherv implementations often use a ring algorithm (p-1 steps) that only
      // progresses inside MPI calls. An allreduce (sum) of the zero-padded vector gives the same
      // result and typically uses recursive doubling (log p steps) for small messages.
      std::fill(rhs_full.begin(), rhs_full.end(), 0.);
      unsigned int const offset = displacements[dealii::Utilities::MPI::this_mpi_process(comm)];
      for(unsigned int i = 0; i < n_local; ++i)
        rhs_full[offset + i] = src.local_element(i);

      MPI_Iallreduce(
        MPI_IN_PLACE, rhs_full.data(), static_cast<int>(n), MPI_DOUBLE, MPI_SUM, comm, &request);
    }
    else
    {
      for(unsigned int i = 0; i < n_local; ++i)
        rhs_local[i] = src.local_element(i);

      MPI_Iallgatherv(rhs_local.data(),
                      static_cast<int>(n_local),
                      MPI_DOUBLE,
                      rhs_full.data(),
                      counts.data(),
                      displacements.data(),
                      MPI_DOUBLE,
                      comm,
                      &request);
    }
  }

  /**
   * Waits for the gather and computes the locally owned part of the coarse solution. The measured
   * gather time is the time spent waiting, i.e., the part of the communication not hidden behind
   * other work between start() and finish().
   */
  void
  finish(VectorType & dst) const final
  {
    double const t0 = MPI_Wtime();
    MPI_Wait(&request, MPI_STATUS_IGNORE);
    time_gather += MPI_Wtime() - t0;

    local_solve(dst);
  }

private:
  // computes the locally owned part of the coarse solution from the gathered right-hand side
  void
  local_solve(VectorType & dst) const
  {
    double const t1 = MPI_Wtime();

    unsigned int const n_local = dst.locally_owned_size();
    unsigned int const offset =
      displacements[dealii::Utilities::MPI::this_mpi_process(comm)];
    if(use_dense_inverse)
    {
      // only the locally owned rows of the inverse are needed
      for(dealii::types::global_dof_index i = 0; i < n; ++i)
        rhs_float[i] = static_cast<float>(rhs_full[i]);
      for(unsigned int i = 0; i < n_local; ++i)
      {
        float const * row = inverse.data() + static_cast<std::size_t>(i) * n;
        float         sum = 0.f;
        for(dealii::types::global_dof_index j = 0; j < n; ++j)
          sum += row[j] * rhs_float[j];
        dst.local_element(i) = static_cast<MultigridNumber>(sum);
      }
    }
    else
    {
#ifdef DEAL_II_WITH_UMFPACK
      for(dealii::types::global_dof_index i = 0; i < n; ++i)
        solution(i) = rhs_full[i];
      sparse_lu.solve(solution);
      for(unsigned int i = 0; i < n_local; ++i)
        dst.local_element(i) = static_cast<MultigridNumber>(solution(offset + i));
#endif
    }
    (void)offset;
    time_solve += MPI_Wtime() - t1;
    ++n_solves;
  }

public:
  ~MGCoarseReplicatedDirect()
  {
    int finalized = 0;
    MPI_Finalized(&finalized);
    if(not finalized and n_solves > 0 and dealii::Utilities::MPI::this_mpi_process(comm) == 0)
      std::cout << "Replicated direct coarse solver (rank 0): " << n_solves << " solves, "
                << "allgather (wait) " << 1e6 * time_gather / n_solves << " us, local solve "
                << 1e6 * time_solve / n_solves << " us per solve" << std::endl;
  }

private:
  Operator const & coarse_operator;
  MPI_Comm const   comm;
  unsigned int     max_size;

  dealii::types::global_dof_index n = 0;
  std::vector<int>                counts, displacements;
  static constexpr unsigned int dense_inverse_limit = 2000;
  bool                          use_dense_inverse  = true;
  std::vector<float>            inverse;
  mutable std::vector<float>    rhs_float;
#ifdef DEAL_II_WITH_UMFPACK
  dealii::SparsityPattern             sparsity_pattern;
  dealii::SparseMatrix<double>        sparse_matrix;
  mutable dealii::SparseDirectUMFPACK sparse_lu;
#endif

  mutable std::vector<double>    rhs_local, rhs_full;
  mutable MPI_Request            request = MPI_REQUEST_NULL;
  bool                           split_phase_allreduce = true;
  mutable double                 time_gather = 0., time_solve = 0.;
  mutable unsigned long          n_solves    = 0;
  mutable dealii::Vector<double> solution;
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_REPLICATED_DIRECT_COARSE_SOLVER_H_ */
