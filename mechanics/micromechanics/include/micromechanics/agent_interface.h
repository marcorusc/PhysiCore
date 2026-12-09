#pragma once

#include <limits>
#include <span>

#include <common/base_agent_interface.h>
#include <common/types.h>
#include <micromechanics/micromechanics_export.h>

namespace physicore::mechanics::micromechanics {

/// Value of agent_interface::cell_index() for a sub-agent that is not assigned to any cell.
inline constexpr index_t no_cell = std::numeric_limits<index_t>::max();

/// Value of agent_interface::split_partner() for a sub-agent whose bond to no other one is being ramped.
inline constexpr index_t no_agent = std::numeric_limits<index_t>::max();

/**
 * @brief A mechanical sub-agent: one element of a sub-cellular element model cell.
 *
 * Several sub-agents together represent one biological cell. Properties shared by all
 * sub-agents of a cell (motility, ...) live on the cell, see cell_interface.
 */
class MICROMECHANICS_EXPORT agent_interface : public virtual base_agent_interface
{
public:
	/// Index of the owning cell in the cell container, or no_cell.
	virtual index_t& cell_index() = 0;

	virtual std::span<real_t> velocity() = 0;

	/// Volume of the element beyond that of its type, in increments of v0 / growth_granularity: its size
	/// is 1 + size_increments() / growth_granularity, see element_size.h
	virtual index_t& size_increments() = 0;

	/// The other daughter of the split this sub-agent came from, as long as the bond between the two is
	/// being ramped up (see environment::grow_cell), or no_agent
	virtual index_t split_partner() const = 0;

	/// Time left of that ramp; 0 without one
	virtual real_t split_ramp_time() const = 0;
};

} // namespace physicore::mechanics::micromechanics
