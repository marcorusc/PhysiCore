#pragma once

#include <algorithm>
#include <vector>

#include <common/types.h>
#include <micromechanics/agent_data.h>
#include <micromechanics/agent_interface.h>
#include <micromechanics/cell_data.h>
#include <micromechanics/cell_type.h>
#include <micromechanics/element_size.h>
#include <micromechanics/simulation_parameters.h>

#include "element_types.h"

namespace physicore::mechanics::micromechanics::kernels::openmp_solver {

/**
 * @brief Size and linear size of every element (element_size.h), worked out from its increments.
 *
 * The linear size needs a root, so it is computed once per update and not for every pair.
 */
class element_sizes
{
	std::vector<real_t> sizes_;
	std::vector<real_t> scales_;
	real_t largest_scale_ = 1.0;

public:
	void update(const agent_data& data, const simulation_parameters& params)
	{
		const index_t agents_count = data.agents_count;
		const index_t dims = data.base_data.dims;

		sizes_.resize(agents_count);
		scales_.resize(agents_count);
		largest_scale_ = 1.0;
		for (index_t i = 0; i < agents_count; ++i)
		{
			sizes_[i] = element_size(data.size_increments[i], params.growth_granularity);
			scales_[i] = data.size_increments[i] == 0 ? 1.0 : linear_scale(sizes_[i], dims);
			largest_scale_ = std::max(largest_scale_, scales_[i]);
		}
	}

	const real_t* sizes() const { return sizes_.data(); }
	const real_t* scales() const { return scales_.data(); }

	// largest linear size of any element; exactly 1 if every element has the size 1
	real_t largest_scale() const { return largest_scale_; }
};

/**
 * @brief Which interaction acts between two elements.
 *
 * Elements of one cell interact through the intra-cellular well of its type, elements of different cells
 * through the inter-cellular one of their two types (interaction_table). If either element is larger than
 * its type's v0, the interaction is resized (sized_interaction in element_size.h); two elements of size 1
 * get the entry of the table as it is. The two daughters of a recent split interact through the ramped
 * bond (ramped_interaction in element_size.h), whether they are still in one cell or not.
 */
struct element_pairs
{
	const index_t* cell_indices;
	const index_t* type_indices;
	index_t cells_count;
	const interaction_table* table;

	const index_t* increments;
	const real_t* sizes;
	const real_t* scales;
	const real_t* equilibrium_distances; // of every type
	real_t cutoff_factor;

	const index_t* split_partners;
	const real_t* split_ramp_times;
	const real_t* ramp_durations; // of every type
	index_t dims;

	index_t type_of(index_t i) const { return type_of_element(cell_indices[i], type_indices, cells_count); }

	bool same_cell(index_t i, index_t j) const
	{
		return cell_indices[i] == cell_indices[j] && cell_indices[i] != no_cell;
	}

	pair_interaction interaction(index_t i, index_t j) const
	{
		const index_t type_i = type_of(i);
		const bool same = same_cell(i, j);
		const index_t type_j = same ? type_i : type_of(j);

		const pair_interaction& of_types = same ? table->intra(type_i) : table->inter(type_i, type_j);
		const pair_interaction sized =
			increments[i] == 0 && increments[j] == 0
				? of_types
				: sized_interaction(of_types, equilibrium_distances[type_i], equilibrium_distances[type_j], sizes[i],
									sizes[j], scales[i], scales[j], cutoff_factor);
		if (split_partners[i] != j)
		{
			return sized;
		}
		const real_t fraction = split_ramp_fraction(split_ramp_times[i], ramp_durations[type_i], dims);
		return ramped_interaction(sized, fraction, cutoff_factor);
	}
};

// Values of every cell type that the interactions need, in the order of the types
struct type_values
{
	std::vector<real_t> equilibrium_distances;
	std::vector<real_t> ramp_durations;

	type_values(const std::vector<cell_type>& types, const simulation_parameters& params)
	{
		for (const cell_type& type : types)
		{
			equilibrium_distances.push_back(type.equilibrium_distance);
			ramp_durations.push_back(split_ramp_duration(type, params));
		}
	}
};

// The pairs of the given elements and cells
inline element_pairs make_element_pairs(const agent_data& data, const cell_data& cells, const interaction_table& table,
										const element_sizes& sizes, const type_values& types,
										const simulation_parameters& params)
{
	return { .cell_indices = data.cell_indices.data(),
			 .type_indices = cells.type_indices.data(),
			 .cells_count = cells.cells_count,
			 .table = &table,
			 .increments = data.size_increments.data(),
			 .sizes = sizes.sizes(),
			 .scales = sizes.scales(),
			 .equilibrium_distances = types.equilibrium_distances.data(),
			 .cutoff_factor = params.cutoff_factor,
			 .split_partners = data.split_partners.data(),
			 .split_ramp_times = data.split_ramp_times.data(),
			 .ramp_durations = types.ramp_durations.data(),
			 .dims = data.base_data.dims };
}

} // namespace physicore::mechanics::micromechanics::kernels::openmp_solver
