#include "force_solver.h"

#include <array>
#include <vector>

#include <micromechanics/cell_type.h>
#include <micromechanics/domain_wall.h>
#include <micromechanics/element_size.h>
#include <micromechanics/pair_potential.h>

#include "element_types.h"
#include "parallel_threshold.h"

namespace physicore::mechanics::micromechanics::kernels::openmp_solver {

namespace {
// Everything needed to evaluate the force between two sub-agents
struct pair_forces
{
	const real_t* positions;
	index_t dims;
	element_pairs pairs;

	// Adds the force on sub-agent i due to sub-agent j to net_force
	void add(index_t i, index_t j, std::array<real_t, 3>& net_force) const
	{
		std::array<real_t, 3> difference {};
		real_t squared_distance = 0.0;
		for (index_t d = 0; d < dims; ++d)
		{
			difference[d] = positions[i * dims + d] - positions[j * dims + d];
			squared_distance += difference[d] * difference[d];
		}

		const real_t coefficient = force_coefficient(pairs.interaction(i, j), squared_distance);

		for (index_t d = 0; d < dims; ++d)
		{
			net_force[d] += coefficient * difference[d];
		}
	}
};
} // namespace

void force_solver::compute(environment& e)
{
	const agent_data& data = generic_agent_solver<agent>::retrieve_agent_data(*e.agents);
	const cell_data& cells = generic_agent_solver<cell>::retrieve_agent_data(*e.cells);
	const interaction_table table(e.cell_types, e.params);
	const std::vector<real_t> equilibrium_distances = equilibrium_distances_of(e.cell_types);
	sizes_.update(data, e.params);
	const pair_forces pairs { .positions = data.base_data.positions.data(),
							  .dims = data.base_data.dims,
							  .pairs =
								  make_element_pairs(data, cells, table, sizes_, equilibrium_distances, e.params) };

	const index_t agents_count = data.agents_count;
	const index_t dims = pairs.dims;

	// bins as wide as the longest reach of any pair of cell types, for the largest element there is
	grid_.build(pairs.positions, agents_count, dims, table.largest_cutoff() * sizes_.largest_scale());

	forces_.resize(agents_count * dims);
	real_t* forces = forces_.data();
	const neighbor_grid& grid = grid_;

#pragma omp parallel for if (agents_count >= parallel_threshold)
	for (index_t i = 0; i < agents_count; ++i)
	{
		std::array<real_t, 3> net_force {};

		grid.visit_candidates(pairs.positions + i * dims, [&pairs, &net_force, i](index_t j) {
			if (i != j)
			{
				pairs.add(i, j, net_force);
			}
		});

		for (index_t d = 0; d < dims; ++d)
		{
			forces[i * dims + d] = net_force[d];
		}
	}

	add_wall_forces(e);
}

void force_solver::add_wall_forces(environment& e)
{
	if (!e.params.domain_walls)
	{
		return;
	}

	const agent_data& data = generic_agent_solver<agent>::retrieve_agent_data(*e.agents);
	const cell_data& cells = generic_agent_solver<cell>::retrieve_agent_data(*e.cells);
	const index_t agents_count = data.agents_count;
	const index_t dims = data.base_data.dims;
	const cartesian_mesh& mesh = e.mesh;

	// a wall is as hard as another cell of the element's own type
	std::vector<pair_potential> walls;
	walls.reserve(e.cell_types.size());
	for (const cell_type& type : e.cell_types)
	{
		walls.push_back(wall_potential(type, e.params));
	}

	const real_t* positions = data.base_data.positions.data();
	const index_t* cell_indices = data.cell_indices.data();
	const index_t* type_indices = cells.type_indices.data();
	const index_t* increments = data.size_increments.data();
	const real_t* sizes = sizes_.sizes();
	const real_t* scales = sizes_.scales();
	const real_t cutoff_factor = e.params.cutoff_factor;
	const index_t cells_count = cells.cells_count;
	const pair_potential* wall_of_type = walls.data();
	real_t* forces = forces_.data();

#pragma omp parallel for if (agents_count >= parallel_threshold)
	for (index_t i = 0; i < agents_count; ++i)
	{
		const pair_potential& of_type = wall_of_type[type_of_element(cell_indices[i], type_indices, cells_count)];
		const pair_potential wall =
			increments[i] == 0 ? of_type : sized_wall(of_type, sizes[i], scales[i], cutoff_factor);
		for (index_t d = 0; d < dims; ++d)
		{
			forces[i * dims + d] +=
				wall_force(wall, positions[i * dims + d], static_cast<real_t>(mesh.bounding_box_mins.at(d)),
						   static_cast<real_t>(mesh.bounding_box_maxs.at(d)));
		}
	}
}

void force_solver::compute_brute_force(environment& e)
{
	const agent_data& data = generic_agent_solver<agent>::retrieve_agent_data(*e.agents);
	const cell_data& cells = generic_agent_solver<cell>::retrieve_agent_data(*e.cells);
	const interaction_table table(e.cell_types, e.params);
	const std::vector<real_t> equilibrium_distances = equilibrium_distances_of(e.cell_types);
	sizes_.update(data, e.params);
	const pair_forces pairs { .positions = data.base_data.positions.data(),
							  .dims = data.base_data.dims,
							  .pairs =
								  make_element_pairs(data, cells, table, sizes_, equilibrium_distances, e.params) };

	const index_t agents_count = data.agents_count;
	const index_t dims = pairs.dims;

	forces_.resize(agents_count * dims);
	real_t* forces = forces_.data();

#pragma omp parallel for if (agents_count >= parallel_threshold)
	for (index_t i = 0; i < agents_count; ++i)
	{
		std::array<real_t, 3> net_force {};

		for (index_t j = 0; j < agents_count; ++j)
		{
			if (i != j)
			{
				pairs.add(i, j, net_force);
			}
		}

		for (index_t d = 0; d < dims; ++d)
		{
			forces[i * dims + d] = net_force[d];
		}
	}

	add_wall_forces(e);
}

} // namespace physicore::mechanics::micromechanics::kernels::openmp_solver
