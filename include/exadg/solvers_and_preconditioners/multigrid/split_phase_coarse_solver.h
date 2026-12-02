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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_SPLIT_PHASE_COARSE_SOLVER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_SPLIT_PHASE_COARSE_SOLVER_H_

namespace ExaDG
{
/**
 * Interface of a coarse-grid solver whose communication can be split into a non-blocking start
 * and a completion, so that other work (e.g. smoothing on finer levels in an additive cycle) can
 * be done while the communication is in flight. start() and finish() have to be called in pairs.
 */
template<typename VectorType>
class SplitPhaseCoarseSolver
{
public:
  virtual ~SplitPhaseCoarseSolver() = default;

  // starts the (non-blocking) communication of the coarse right-hand side
  virtual void
  start(VectorType const & src) const = 0;

  // completes the communication and computes the coarse solution
  virtual void
  finish(VectorType & dst) const = 0;
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_SPLIT_PHASE_COARSE_SOLVER_H_ */
