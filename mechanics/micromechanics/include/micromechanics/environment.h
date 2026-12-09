#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include <common/generic_agent_solver.h>
#include <common/mesh.h>
#include <common/timestep_executor.h>
#include <common/types.h>
#include <micromechanics/micromechanics_export.h>

#include "agent_container.h"
#include "cell_container.h"
#include "cell_type.h"
#include "serializer.h"
#include "simulation_parameters.h"
#include "solver.h"

namespace physicore::mechanics::micromechanics {

/**
 * @brief Sub-cellular element model environment: cells, their sub-agents and the solver acting on them.
 *
 * Every sub-agent refers to its cell by the cell's index in the cell container. Containers remove
 * elements by moving the last one into the freed slot, so cells and sub-agents must be created and
 * removed through this class, which keeps the agent -> cell indices and the per-cell agent counts valid.
 */
class MICROMECHANICS_EXPORT environment : public timestep_executor,
										  private physicore::generic_agent_solver<agent>,
										  private physicore::generic_agent_solver<cell>
{
public:
	environment(const cartesian_mesh& mesh, real_t timestep);

	void run_single_timestep() override;

	void serialize_state(real_t current_time) override;

	/**
	 * @brief Creates an environment from a PhysiCell settings file, ready to run.
	 *
	 * Reads the domain, the timestep, the cell types and, if the file names one, the positions of the
	 * cells (one per line: x, y, z, type, the type being the ID or the name of a cell type). See
	 * docs/Parameters.md of this module for the fields that are read. The solver is attached and
	 * initialised.
	 *
	 * @throws std::runtime_error if the file cannot be read or what it describes cannot work
	 */
	static std::unique_ptr<environment> create_from_config(const std::filesystem::path& config_file);

	// Adds a cell type and returns its index. There is always the type 0, which starts with the
	// default values of cell_type and can be changed in place (cell_types[0]).
	index_t add_cell_type(cell_type type);

	// Creates a cell of the given type without sub-agents; its index is cells->size() - 1 until a
	// cell is removed. The cell takes the motility of its type.
	// @throws std::out_of_range if there is no such type
	cell_interface* create_cell(index_t type_index = 0);

	// Creates a cell of type 0 of elements_count sub-agents packed around centre without overlaps,
	// one equilibrium distance of the type apart (see packed_ball_positions). centre holds one value
	// per dimension.
	cell_interface* create_cell(std::span<const real_t> centre, index_t elements_count);

	// The same for a cell of the given type, with the number of sub-agents of that type
	// (cell_type::elements_per_cell)
	cell_interface* create_cell_of_type(index_t type_index, std::span<const real_t> centre);

	// The same with a number of sub-agents of one's own choosing
	cell_interface* create_cell_of_type(index_t type_index, std::span<const real_t> centre, index_t elements_count);

	/**
	 * @brief Grows the cell at cell_index by one sub-agent.
	 *
	 * Candidate positions are tried, each one equilibrium distance (of the cell's type) from a randomly chosen
	 * sub-agent of the cell in a random direction, until one has almost a full equilibrium distance of room around it;
	 * failing that, the one with the most room is used. The new sub-agent therefore never starts on top of another one.
	 * The random choices depend only on params.random_seed and on the number of growth events so far.
	 *
	 * Element parameters are not changed: a cell with twice the sub-agents has twice the volume.
	 */
	agent_interface* grow_cell(index_t cell_index);

	/**
	 * @brief Adds volume to the cell at cell_index, in units of the element volume v0 of its type.
	 *
	 * The volume is handed out to the sub-agents of the cell in increments of v0 / params.growth_granularity,
	 * each to a sub-agent chosen at random, which grows by it (element_size.h). A remainder smaller than one
	 * increment is kept for the next call. A sub-agent that reaches twice v0 splits at once into two of v0:
	 *
	 * - The axis of the split is, of 64 random directions, the one on which the more crowded daughter has the
	 *   most room at the final distance r_eq of the two (room: the distance to the nearest other sub-agent of
	 *   any cell, over the equilibrium distance of that pair).
	 * - The daughters start p0 r_eq apart, centred on the old position, and the bond between them is ramped
	 *   up to its full length over params.split_duration relaxation times (see element_size.h).
	 * - A daughter does not split again during its ramp: one increment short of splitting, it waits, and the
	 *   increments drawn for it go to the other sub-agents of the cell (if all wait, the volume stays pending).
	 *   Ending the ramp early would put the pair at its full equilibrium distance while it is still much
	 *   closer, and at a large steepness one step would then push it out of the cell.
	 * - In a domain with walls, a daughter beyond a wall is put on it.
	 *
	 * Later increments of the same call can go to either daughter. A cell without sub-agents gets its first
	 * one, of size 1, at the cell's position once it has been given v0.
	 *
	 * How fast a cell grows is up to the caller: the volume is per call, so a growth rate is applied by passing
	 * rate * timestep. The random choices depend only on params.random_seed and on the number of increments
	 * handed out so far in this environment, so the same calls give the same cells.
	 *
	 * @returns the number of sub-agents created
	 * @throws std::out_of_range if there is no such cell
	 * @throws std::invalid_argument if volume is negative or not finite, or the growth granularity is 0
	 */
	index_t grow_cell(index_t cell_index, real_t volume);

	/**
	 * @brief Divides the cell at cell_index in two; no sub-agent moves.
	 *
	 * A plane perpendicular to normal splits the sub-agents. Those furthest along normal, holding as nearly
	 * as possible the daughter_fraction of the cell's volume (on a tie, the larger part), become a new cell,
	 * which is returned; the rest stays in the original cell. 0.5 divides symmetrically; 0.3 gives daughters
	 * holding about 30% and 70% of the volume. When all sub-agents have size 1 this is the same fraction of
	 * the sub-agents. Each daughter keeps at least one sub-agent. The new cell copies the properties of the
	 * original.
	 *
	 * @throws std::invalid_argument if normal has the wrong size or is zero, daughter_fraction is not
	 *         between 0 and 1, or the cell has fewer than two sub-agents
	 */
	cell_interface* divide_cell(index_t cell_index, std::span<const real_t> normal, real_t daughter_fraction = 0.5);

	/**
	 * @brief Unit vector along which the cell at cell_index is most stretched.
	 *
	 * This is the principal axis of the sub-agent positions, each weighted by its volume (element_size.h),
	 * about the centre of mass. An axis has no direction of its own; the vector is returned with its largest component
	 * positive. For a cell with fewer than two sub-agents, or one that is not stretched at all, the result is a valid
	 * unit vector without further meaning.
	 */
	std::vector<real_t> longest_axis(index_t cell_index);

	// Creates a sub-agent that belongs to the cell at cell_index
	agent_interface* create_agent(index_t cell_index);

	// Removes a single sub-agent; the last sub-agent takes over its index
	void remove_agent(index_t agent_index);

	// Removes a cell together with all its sub-agents; the last cell takes over its index
	void remove_cell(index_t cell_index);

	cell_container_ptr cells;
	agent_container_ptr agents;
	solver_ptr solver;
	serializer_ptr serializer;

	real_t mechanics_timestep;
	cartesian_mesh mesh;
	simulation_parameters params;

	// The kinds of cells; a cell refers to one by its index (cell_interface::type_index)
	std::vector<cell_type> cell_types = { cell_type {} };

private:
	// number of grow_cell() calls so far; with the seed it identifies the random choices of a call
	index_t growth_events = 0;

	// number of growth increments handed out so far; with the seed it identifies the random choices made for
	// an increment
	std::uint64_t growth_increments = 0;

	// Splits the sub-agent at element, which has reached twice v0, in two and returns the index of the new
	// one; seed and increment identify the random numbers to use
	index_t split_element(index_t element, std::uint64_t seed, std::uint64_t increment);

	// Adds sizes (in units of v0) to the stored volume of the cell at cell_index, if there is such a cell
	void add_volume(index_t cell_index, real_t sizes);

	// Axis of the split of the sub-agent at element: of growth_candidates random directions, the one on which
	// the more crowded daughter has the most room
	std::array<real_t, 3> split_axis(index_t element, std::uint64_t seed, std::uint64_t increment);
};

} // namespace physicore::mechanics::micromechanics
