#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <common/mesh.h>
#include <common/types.h>
#include <micromechanics/micromechanics_export.h>

#include "cell_type.h"
#include "environment.h"
#include "simulation_parameters.h"

namespace physicore::mechanics::micromechanics {

/**
 * @brief Spacing at which a close packing of elements is at rest, in units of the equilibrium distance.
 *
 * Each element attracts every other out to the cutoff, so a packing settles where the repulsion of the
 * nearest neighbours balances the attraction of all the others: closer than the equilibrium distance.
 * The spacing minimises the energy per element of the close packing of the dimension (the chain, the
 * hexagonal packing, the face-centred cubic packing), summed over all sites within the cutoff. It
 * depends only on the steepness, the cutoff factor and the dimension: 0.998, 0.982 and 0.917 in 1, 2
 * and 3 dimensions with the default parameters, approaching 1 as the steepness grows.
 *
 * @throws std::invalid_argument if the packing has no stable spacing. Below a steepness of about 1.1,
 *         1.4 and 1.7 in 1, 2 and 3 dimensions (with the default cutoff factor) the attraction of the
 *         distant elements wins and the packing collapses; relaxed cells collapse there too.
 */
MICROMECHANICS_EXPORT real_t close_packing_spacing(const simulation_parameters& params, index_t dims);

/**
 * @brief Largest timestep at which forward Euler is safely stable for elements of this type.
 *
 * Elements held by bonds of stiffness kappa relax with rates up to lambda / drag_coefficient, where
 * lambda is the largest eigenvalue of the stiffness matrix of the packing. Forward Euler is stable for
 * timestep * lambda / drag_coefficient < 2. For a close packing with bonds between nearest neighbours
 * lambda is 4 kappa on a line, 6 kappa in the hexagonal packing and 8 kappa in the face-centred cubic
 * packing.
 *
 * kappa is V'' of the deeper of the two wells of the type at close_packing_spacing(), not at the
 * equilibrium distance, where it would be 8 * well_depth * steepness^2 / equilibrium_distance^2
 * (Sandersius and Newman 2008, Eq. 5). With the default steepness of 2 a packing in space is pulled in
 * to 0.917 of the equilibrium distance, where a bond is 1.9 times stiffer.
 *
 * This estimate matches the largest rate of bulk packings to within 10%, but a finite cell can hold a
 * few bonds tighter than the bulk: in relaxed cells of 64 to 512 elements the largest rate was up to
 * 1.24 times the estimate. The limit returned is therefore 3/4 of the estimate, a margin that was
 * measured, not derived:
 *
 *     timestep < 3/4 * drag_coefficient / (2 kappa), / (3 kappa), / (4 kappa)    in 1, 2, 3 dimensions
 *
 * Not far beyond the limit the fastest mode of a cell flips sign every step and grows until the
 * nonlinearity of the potential caps it: the elements never come to rest but jitter by a good part of
 * their size in every step, and a cell in the plane spreads out. Stay well below the limit, because thermal noise,
 * growth and neighbouring cells compress a cell further: the examples use a fifth of it or less.
 *
 * @throws std::invalid_argument if the packing has no stable spacing (see close_packing_spacing())
 */
MICROMECHANICS_EXPORT real_t largest_stable_timestep(const cell_type& type, const simulation_parameters& params,
													 index_t dims);

/**
 * @brief Puts an environment together step by step and checks it before it is used.
 *
 * build() returns an environment with its cell types, parameters and solver in place and the solver
 * initialised. It refuses values that cannot work: no domain, a cell type with a value that makes no
 * sense, or a timestep beyond largest_stable_timestep() of any cell type.
 */
class MICROMECHANICS_EXPORT environment_builder
{
	real_t timestep = 0.0;
	std::optional<cartesian_mesh> mesh;
	simulation_parameters params;
	std::vector<cell_type> cell_types;
	std::string solver_name = "openmp_solver";
	std::string vtk_output;

public:
	void set_time_step(real_t time_step);

	// the domain: its bounding box, and the voxel size of the mesh shared with other modules
	void resize(index_t dims, std::array<sindex_t, 3> bounding_box_mins, std::array<sindex_t, 3> bounding_box_maxs,
				std::array<index_t, 3> voxel_shape);

	void set_parameters(const simulation_parameters& parameters);
	void set_domain_walls(bool value);

	// Adds a cell type and returns its index. Without any, the environment has the default type.
	index_t add_cell_type(cell_type type);

	void set_solver(std::string name);

	// Writes the sub-agents as VTK files into this folder whenever the state is serialized
	void set_vtk_output(std::string output_dir);

	/// @throws std::invalid_argument if the domain or the timestep is missing, a cell type is invalid,
	///         the timestep is not stable or the solver is not registered
	std::unique_ptr<environment> build();
};

} // namespace physicore::mechanics::micromechanics
