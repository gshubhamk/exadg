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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_STALE_GHOST_OPERATOR_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_STALE_GHOST_OPERATOR_H_

// ExaDG
#include <exadg/operators/multigrid_operator_base.h>

namespace ExaDG
{
/**
 * Communication-avoiding wrapper of a multigrid level operator, used by the smoother.
 *
 * Within one smoother application, the ghost (halo) values of the source vector are only
 * exchanged in every `exchange_period`-th matrix-vector product. The other products reuse the
 * ghost values of the last exchange, i.e., the locally owned values are always current, while the
 * values of the neighbors are up to `exchange_period - 1` products old. The first product of each
 * smoother application always exchanges. This removes the ghost update (`update_ghost_values()`)
 * of the source vector in the skipped products. For continuous elements, the accumulation of the
 * destination vector (`compress()`) inside MatrixFree is still done in every product.
 *
 * The wrapper is exact during the first smoother application (where deal.II's Chebyshev smoother
 * estimates the eigenvalues) and after reset().
 */
template<int dim, typename Number>
class StaleGhostOperator : public MultigridOperatorBase<dim, Number>
{
public:
  typedef MultigridOperatorBase<dim, Number> Base;
  typedef typename Base::VectorType          VectorType;

  StaleGhostOperator(Base const & op, unsigned int const exchange_period)
    : op(op),
      exchange_period(std::max(1u, exchange_period)),
      n_smoother_calls(0),
      counter(0),
      n_exchanges(0),
      n_skipped(0)
  {
    op.initialize_dof_vector(src_ghosted);
  }

  ~StaleGhostOperator()
  {
    // report on rank 0 how many ghost exchanges were skipped (if MPI is still alive)
    int finalized = 0;
    MPI_Finalized(&finalized);
    if(not finalized and dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      std::cout << "Stale-ghost smoother (" << src_ghosted.size() << " DoFs): " << n_exchanges
                << " ghost exchanges, " << n_skipped << " skipped" << std::endl;
  }

  /**
   * Called by the smoother at the beginning of each application.
   */
  void
  begin_smoothing() const
  {
    ++n_smoother_calls;
    counter = 0;
  }

  /**
   * Makes the operator exact again for the next smoother application (e.g. after an update of
   * the smoother, which re-estimates the eigenvalues).
   */
  void
  reset() const
  {
    n_smoother_calls = 0;
    counter          = 0;
  }

  unsigned long
  get_n_exchanges() const
  {
    return n_exchanges;
  }

  unsigned long
  get_n_skipped_exchanges() const
  {
    return n_skipped;
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    src_ghosted.copy_locally_owned_data_from(src);

    bool const exact = (n_smoother_calls < 2) or (counter % exchange_period == 0);
    if(exact)
    {
      src_ghosted.update_ghost_values();
      ++n_exchanges;
    }
    else
    {
      // keep the ghost values of the last exchange; MatrixFree skips its own exchange
      src_ghosted.set_ghost_state(true);
      ++n_skipped;
    }
    ++counter;

    op.vmult(dst, src_ghosted);
  }

  // everything else is forwarded unchanged
  dealii::AffineConstraints<Number> const &
  get_affine_constraints() const final
  {
    return op.get_affine_constraints();
  }

  dealii::MatrixFree<dim, Number> const &
  get_matrix_free() const final
  {
    return op.get_matrix_free();
  }

  unsigned int
  get_dof_index() const final
  {
    return op.get_dof_index();
  }

  dealii::types::global_dof_index
  m() const final
  {
    return op.m();
  }

  dealii::types::global_dof_index
  n() const final
  {
    return op.n();
  }

  Number
  el(unsigned int const i, unsigned int const j) const final
  {
    return op.el(i, j);
  }

  void
  initialize_dof_vector(VectorType & vector) const final
  {
    op.initialize_dof_vector(vector);
  }

  void
  vmult_add(VectorType & dst, VectorType const & src) const final
  {
    op.vmult_add(dst, src);
  }

  void
  vmult_interface_down(VectorType & dst, VectorType const & src) const final
  {
    op.vmult_interface_down(dst, src);
  }

  void
  vmult_add_interface_up(VectorType & dst, VectorType const & src) const final
  {
    op.vmult_add_interface_up(dst, src);
  }

  void
  calculate_inverse_diagonal(VectorType & inverse_diagonal_entries) const final
  {
    op.calculate_inverse_diagonal(inverse_diagonal_entries);
  }

  void
  initialize_block_diagonal_preconditioner(bool const initialize) const final
  {
    op.initialize_block_diagonal_preconditioner(initialize);
  }

  void
  update_block_diagonal_preconditioner() const final
  {
    op.update_block_diagonal_preconditioner();
  }

  void
  apply_inverse_block_diagonal(VectorType & dst, VectorType const & src) const final
  {
    op.apply_inverse_block_diagonal(dst, src);
  }

  void
  apply_inverse_additive_schwarz_matrices(VectorType & dst, VectorType const & src) const final
  {
    op.apply_inverse_additive_schwarz_matrices(dst, src);
  }

  void
  compute_factorized_additive_schwarz_matrices() const final
  {
    op.compute_factorized_additive_schwarz_matrices();
  }

#ifdef DEAL_II_WITH_TRILINOS
  void
  init_system_matrix(dealii::TrilinosWrappers::SparseMatrix & system_matrix,
                     MPI_Comm const &                         mpi_comm) const final
  {
    op.init_system_matrix(system_matrix, mpi_comm);
  }

  void
  calculate_system_matrix(dealii::TrilinosWrappers::SparseMatrix & system_matrix) const final
  {
    op.calculate_system_matrix(system_matrix);
  }
#endif

#ifdef DEAL_II_WITH_PETSC
  void
  init_system_matrix(dealii::PETScWrappers::MPI::SparseMatrix & system_matrix,
                     MPI_Comm const &                           mpi_comm) const final
  {
    op.init_system_matrix(system_matrix, mpi_comm);
  }

  void
  calculate_system_matrix(dealii::PETScWrappers::MPI::SparseMatrix & system_matrix) const final
  {
    op.calculate_system_matrix(system_matrix);
  }
#endif

  void
  get_constant_modes(std::vector<std::vector<bool>> &   constant_modes,
                     std::vector<std::vector<double>> & constant_modes_values) const final
  {
    op.get_constant_modes(constant_modes, constant_modes_values);
  }

private:
  Base const &       op;
  unsigned int const exchange_period;

  mutable VectorType src_ghosted;

  mutable unsigned int  n_smoother_calls;
  mutable unsigned int  counter;
  mutable unsigned long n_exchanges;
  mutable unsigned long n_skipped;
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_STALE_GHOST_OPERATOR_H_ */
