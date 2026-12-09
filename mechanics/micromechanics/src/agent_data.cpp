#include "micromechanics/agent_data.h"

#include <cassert>

#include "micromechanics/agent_interface.h"

namespace physicore::mechanics::micromechanics {

agent_data::agent_data(physicore::base_agent_data& base_data) : base_data(base_data) {}

void agent_data::add()
{
	agents_count = base_data.agents_count;
	const index_t dims = base_data.dims;

	cell_indices.resize(agents_count, no_cell);
	velocities.resize(agents_count * dims, 0.0);
	size_increments.resize(agents_count, 0);
	split_partners.resize(agents_count, no_agent);
	split_ramp_times.resize(agents_count, 0.0);
}

void agent_data::end_split_ramp(index_t element)
{
	const index_t partner = split_partners[element];
	if (partner == no_agent)
		return;

	split_partners[partner] = no_agent;
	split_ramp_times[partner] = 0.0;
	split_partners[element] = no_agent;
	split_ramp_times[element] = 0.0;
}

void agent_data::remove_at(index_t position)
{
	assert(position < agents_count);
	if (position >= agents_count)
		return;

	const index_t dims = base_data.dims;
	const index_t last = agents_count - 1;

	// the partner of a removed element becomes an ordinary element
	end_split_ramp(position);

	if (position != last)
	{
		physicore::base_agent_data::move_scalar(&cell_indices[position], &cell_indices[last]);
		physicore::base_agent_data::move_vector(&velocities[position * dims], &velocities[last * dims], dims);
		physicore::base_agent_data::move_scalar(&size_increments[position], &size_increments[last]);
		physicore::base_agent_data::move_scalar(&split_partners[position], &split_partners[last]);
		physicore::base_agent_data::move_scalar(&split_ramp_times[position], &split_ramp_times[last]);

		// the partner of the moved element follows it to its new index
		if (split_partners[position] != no_agent)
		{
			split_partners[split_partners[position]] = position;
		}
	}

	agents_count = last;

	cell_indices.resize(agents_count);
	velocities.resize(agents_count * dims);
	size_increments.resize(agents_count);
	split_partners.resize(agents_count);
	split_ramp_times.resize(agents_count);
}

} // namespace physicore::mechanics::micromechanics
