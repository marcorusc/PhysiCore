#pragma once

#include <vector>

#include <common/base_agent_data.h>
#include <common/types.h>
#include <micromechanics/micromechanics_export.h>

namespace physicore::mechanics::micromechanics {

/**
 * @brief Structure-of-arrays storage for mechanical sub-agents.
 *
 * Positions are owned by the shared base_agent_data; this struct only refers to it.
 * The owning container calls add()/remove_at() on the base data first, so both stay in sync.
 */
struct MICROMECHANICS_EXPORT agent_data
{
	physicore::base_agent_data& base_data;

	index_t agents_count = 0;

	std::vector<index_t> cell_indices;

	std::vector<real_t> velocities; // agents_count * dims

	// Volume of every element beyond that of its type, in increments of v0 / growth_granularity; see
	// element_size.h. A new element has none.
	std::vector<index_t> size_increments;

	// After a split the bond between the two daughters is ramped up over a while (environment::grow_cell):
	// the other daughter of every element in such a ramp, or no_agent, and the time left of the ramp. The
	// two entries of a pair always refer to each other; removing or moving an element keeps them so.
	std::vector<index_t> split_partners;
	std::vector<real_t> split_ramp_times;

	explicit agent_data(physicore::base_agent_data& base_data);

	void add();
	void remove_at(index_t position);

	// Ends the ramp the element is in, if any, for it and its partner
	void end_split_ramp(index_t element);
};

} // namespace physicore::mechanics::micromechanics
