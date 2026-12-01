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

#ifndef EXADG_GRID_BALANCED_GRANULARITY_PARTITION_POLICY_H_
#define EXADG_GRID_BALANCED_GRANULARITY_PARTITION_POLICY_H_

// deal.II
#include <deal.II/distributed/fully_distributed_tria.h>

namespace ExaDG
{
/**
 * A class to use for the deal.II coarsening functionality, where we try to
 * balance the mesh coarsening with a minimum granularity and the number of
 * partitions on coarser levels.
 */
template<int dim, int spacedim = dim>
class BalancedGranularityPartitionPolicy
  : public dealii::RepartitioningPolicyTools::Base<dim, spacedim>
{
public:
  BalancedGranularityPartitionPolicy(unsigned int const n_mpi_processes,
                                     unsigned int const grain_size = 200,
                                     unsigned int const max_growth = 8)
    : n_mpi_processes_per_level{n_mpi_processes}, grain_size(grain_size), max_growth(max_growth)
  {
  }

  virtual ~BalancedGranularityPartitionPolicy(){};

  virtual dealii::LinearAlgebra::distributed::Vector<double>
  partition(dealii::Triangulation<dim, spacedim> const & tria_coarse_in) const override
  {
    dealii::types::global_cell_index const n_cells = tria_coarse_in.n_global_active_cells();

    // TODO: We hard-code a grain-size limit of 200 cells per processor
    // (assuming linear finite elements and typical behavior of
    // supercomputers). In case we have fewer cells on the fine level, we do
    // not immediately go to 200 cells per rank, but limit the growth by a
    // factor of 8, which limits makes sure that we do not create too many
    // messages for individual MPI processes.
    unsigned int const grain_size_limit = static_cast<unsigned int>(
      std::min<dealii::types::global_cell_index>(grain_size,
                                                 static_cast<dealii::types::global_cell_index>(
                                                   max_growth) *
                                                     n_cells / n_mpi_processes_per_level.back() +
                                                   1));

    dealii::RepartitioningPolicyTools::MinimalGranularityPolicy<dim, spacedim> partitioning_policy(
      grain_size_limit);
    dealii::LinearAlgebra::distributed::Vector<double> const partitions =
      partitioning_policy.partition(tria_coarse_in);

    // The vector 'partitions' contains the partition numbers. To get the
    // number of partitions, we take the infinity norm.
    n_mpi_processes_per_level.push_back(static_cast<unsigned int>(partitions.linfty_norm()) + 1);

    if(dealii::Utilities::MPI::this_mpi_process(tria_coarse_in.get_mpi_communicator()) == 0)
      std::cout << "  Coarse triangulation: " << n_cells << " cells on "
                << n_mpi_processes_per_level.back() << " MPI ranks" << std::endl;

    return partitions;
  }

private:
  mutable std::vector<unsigned int> n_mpi_processes_per_level;

  unsigned int const grain_size;
  unsigned int const max_growth;
};
} // namespace ExaDG

#endif /* EXADG_GRID_BALANCED_GRANULARITY_PARTITION_POLICY_H_ */
