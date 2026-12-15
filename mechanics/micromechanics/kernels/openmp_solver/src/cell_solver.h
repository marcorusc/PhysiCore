#pragma once

#include <common/generic_agent_solver.h>
#include <micromechanics/environment.h>

namespace physicore::mechanics::micromechanics::kernels::openmp_solver {

/**
 * @brief Derives the cell-level quantities from the sub-agents.
 *
 * For every cell: the number of sub-agents, the position (the centre of mass, the mean sub-agent position
 * weighted by the size of each sub-agent, see element_size.h) and the velocity (the velocity of that
 * centre, the mean sub-agent velocity with the same weights). With sub-agents of one size these are the
 * plain means. A cell without sub-agents keeps its position and velocity.
 */
class cell_solver : private generic_agent_solver<agent>, private generic_agent_solver<cell>
{
public:
	void update(environment& e);
};

} // namespace physicore::mechanics::micromechanics::kernels::openmp_solver
