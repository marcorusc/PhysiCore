#include "pressure_solver.h"

#include <algorithm>

#include <micromechanics/cell_type.h>
#include <micromechanics/domain_wall.h>
#include <micromechanics/element_size.h>
#include <micromechanics/pair_potential.h>

#include "parallel_threshold.h"

namespace physicore::mechanics::micromechanics::kernels::openmp_solver {

namespace {
// Everything needed for the contribution of one pair of sub-agents to the virial
struct outside_forces
{
	const real_t* positions;
	const real_t* cell_positions;
	index_t dims;
	element_pairs pairs;

	// (x_i - X_c) . F_ij for sub-agent i of cell c and a sub-agent j that is not in that cell
	real_t virial(index_t i, index_t j) const
	{
		const index_t c = pairs.cell_indices[i];

		real_t squared_distance = 0.0;
		real_t projection = 0.0;
		for (index_t d = 0; d < dims; ++d)
		{
			const real_t difference = positions[i * dims + d] - positions[j * dims + d];
			squared_distance += difference * difference;
			projection += (positions[i * dims + d] - cell_positions[c * dims + d]) * difference;
		}

		// the force on i is force_coefficient * (x_i - x_j)
		return force_coefficient(pairs.interaction(i, j), squared_distance) * projection;
	}
};
} // namespace

void pressure_solver::update(environment& e)
{
	const agent_data& agents = generic_agent_solver<agent>::retrieve_agent_data(*e.agents);
	const cell_data& cells = generic_agent_solver<cell>::retrieve_agent_data(*e.cells);

	const index_t agents_count = agents.agents_count;
	const index_t dims = agents.base_data.dims;

	const interaction_table table(e.cell_types, e.params);
	const std::vector<real_t> equilibrium_distances = equilibrium_distances_of(e.cell_types);
	sizes_.update(agents, e.params);
	const outside_forces pairs { .positions = agents.base_data.positions.data(),
								 .cell_positions = cells.positions.data(),
								 .dims = dims,
								 .pairs = make_element_pairs(agents, cells, table, sizes_, equilibrium_distances,
															 e.params) };

	grid_.build(pairs.positions, agents_count, dims, table.largest_cutoff() * sizes_.largest_scale());

	virials_.resize(agents_count);
	real_t* virials = virials_.data();
	const neighbor_grid& grid = grid_;
	const index_t cells_count = cells.cells_count;

#pragma omp parallel for if (agents_count >= parallel_threshold)
	for (index_t i = 0; i < agents_count; ++i)
	{
		real_t virial = 0.0;

		if (pairs.pairs.cell_indices[i] < cells_count)
		{
			grid.visit_candidates(pairs.positions + i * dims, [&pairs, &virial, i](index_t j) {
				if (pairs.pairs.cell_indices[i] != pairs.pairs.cell_indices[j])
				{
					virial += pairs.virial(i, j);
				}
			});
		}

		virials[i] = virial;
	}

	add_walls(e);
	accumulate(e);
}

void pressure_solver::update_brute_force(environment& e)
{
	const agent_data& agents = generic_agent_solver<agent>::retrieve_agent_data(*e.agents);
	const cell_data& cells = generic_agent_solver<cell>::retrieve_agent_data(*e.cells);

	const index_t agents_count = agents.agents_count;

	const interaction_table table(e.cell_types, e.params);
	const std::vector<real_t> equilibrium_distances = equilibrium_distances_of(e.cell_types);
	sizes_.update(agents, e.params);
	const outside_forces pairs { .positions = agents.base_data.positions.data(),
								 .cell_positions = cells.positions.data(),
								 .dims = agents.base_data.dims,
								 .pairs = make_element_pairs(agents, cells, table, sizes_, equilibrium_distances,
															 e.params) };

	virials_.assign(agents_count, 0.0);

	for (index_t i = 0; i < agents_count; ++i)
	{
		if (pairs.pairs.cell_indices[i] >= cells.cells_count)
		{
			continue;
		}
		for (index_t j = 0; j < agents_count; ++j)
		{
			if (pairs.pairs.cell_indices[i] != pairs.pairs.cell_indices[j])
			{
				virials_[i] += pairs.virial(i, j);
			}
		}
	}

	add_walls(e);
	accumulate(e);
}

void pressure_solver::add_walls(environment& e)
{
	if (!e.params.domain_walls)
	{
		return;
	}

	const agent_data& agents = generic_agent_solver<agent>::retrieve_agent_data(*e.agents);
	const cell_data& cells = generic_agent_solver<cell>::retrieve_agent_data(*e.cells);

	const index_t dims = agents.base_data.dims;
	const cartesian_mesh& mesh = e.mesh;

	for (index_t i = 0; i < agents.agents_count; ++i)
	{
		const index_t c = agents.cell_indices[i];
		if (c >= cells.cells_count)
		{
			continue;
		}
		const pair_potential of_type = wall_potential(e.cell_types[cells.type_indices[c]], e.params);
		const pair_potential wall =
			agents.size_increments[i] == 0
				? of_type
				: sized_wall(of_type, sizes_.sizes()[i], sizes_.scales()[i], e.params.cutoff_factor);
		for (index_t d = 0; d < dims; ++d)
		{
			const real_t position = agents.base_data.positions[i * dims + d];
			virials_[i] += (position - cells.positions[c * dims + d])
						   * wall_force(wall, position, static_cast<real_t>(mesh.bounding_box_mins.at(d)),
										static_cast<real_t>(mesh.bounding_box_maxs.at(d)));
		}
	}
}

void pressure_solver::accumulate(environment& e)
{
	const agent_data& agents = generic_agent_solver<agent>::retrieve_agent_data(*e.agents);
	cell_data& cells = generic_agent_solver<cell>::retrieve_agent_data(*e.cells);

	const index_t dims = agents.base_data.dims;
	const index_t cells_count = cells.cells_count;

	std::ranges::fill(cells.pressures, 0.0);

	// Summed by one thread in sub-agent order, so the result does not depend on the number of threads.
	// The number of sub-agents of every cell is counted here and not taken from the cell, so the
	// pressure is right even if the stored count is out of date.
	std::vector<index_t> counts(cells_count, 0);
	for (index_t i = 0; i < agents.agents_count; ++i)
	{
		const index_t c = agents.cell_indices[i];
		if (c < cells_count)
		{
			cells.pressures[c] += virials_[i];
			++counts[c];
		}
	}

	for (index_t c = 0; c < cells_count; ++c)
	{
		if (counts[c] == 0)
		{
			continue;
		}
		const real_t volume = static_cast<real_t>(counts[c])
							  * element_volume(dims, e.cell_types[cells.type_indices[c]].equilibrium_distance);
		cells.pressures[c] = -cells.pressures[c] / (static_cast<real_t>(dims) * volume);
	}
}

} // namespace physicore::mechanics::micromechanics::kernels::openmp_solver
