#pragma once

#include <algorithm>
#include <cmath>
#include <numbers>

#include <common/types.h>

#include "cell_type.h"

namespace physicore::mechanics::micromechanics {

/**
 * Size of an element, for growth by volume.
 *
 * An element has the volume s * v0, with v0 the element volume of its cell type and the size s between 1
 * and 2. A cell grows by giving its elements more volume; an element that reaches twice v0 splits into two
 * of v0. The material of a cell stays the same while it grows: an element of size s has
 *
 *     equilibrium distance   r_eq * s^(1/d)        its linear size
 *     drag coefficient       eta * s               drag per volume is fixed
 *     well depth             u * s                 adhesion energy per volume is fixed
 *
 * in d dimensions, with r_eq, eta and u those of its type. The bond stiffness 8 rho^2 u / r_eq^2 then
 * scales as s^(1 - 2/d), which keeps the elastic modulus of a block of elements of any one size the same.
 *
 * Two elements of the sizes s_i and s_j interact with the equilibrium distance (r_i s_i^(1/d) +
 * r_j s_j^(1/d)) / 2, the contact of two spheres, and the well depth of their pair of types times
 * sqrt(s_i s_j), the geometric mean that is used between cell types as well. The cutoff stays
 * cutoff_factor times the equilibrium distance. Steepness and cutoff factor describe the shape of the
 * potential and do not depend on size.
 *
 * Sizes are stored as whole increments k of v0 / growth_granularity, s = 1 + k / growth_granularity, so
 * they are exact and do not drift. An element of size 1 (k = 0) behaves exactly as an element did before
 * sizes existed.
 */

/// Size s of an element with the given number of increments
inline real_t element_size(index_t increments, index_t granularity)
{
	return 1.0 + static_cast<real_t>(increments) / static_cast<real_t>(granularity);
}

/// Linear size s^(1/dims) of an element of size s: the factor of its equilibrium distance
inline real_t linear_scale(real_t size, index_t dims)
{
	switch (dims)
	{
		case 1:
			return size;
		case 2:
			return std::sqrt(size);
		default:
			return std::cbrt(size);
	}
}

/// Volume v0 that an element of size 1 takes in a close packing at its equilibrium distance: r_eq^3 /
/// sqrt(2) in three dimensions, sqrt(3) / 2 * r_eq^2 in two and r_eq in one
inline real_t element_volume(index_t dims, real_t equilibrium_distance)
{
	switch (dims)
	{
		case 1:
			return equilibrium_distance;
		case 2:
			return 0.5 * std::numbers::sqrt3 * equilibrium_distance * equilibrium_distance;
		default:
			return equilibrium_distance * equilibrium_distance * equilibrium_distance / std::numbers::sqrt2;
	}
}

/**
 * @brief The interaction of two elements that are not both of size 1.
 *
 * interaction is that of their two types (interaction_table), equilibrium_distance_i and _j are those of
 * the types, size_i and _j the sizes and scale_i and _j the linear sizes of the two elements.
 */
inline pair_interaction sized_interaction(pair_interaction interaction, real_t equilibrium_distance_i,
										  real_t equilibrium_distance_j, real_t size_i, real_t size_j, real_t scale_i,
										  real_t scale_j, real_t cutoff_factor)
{
	pair_potential& potential = interaction.potential;
	potential.equilibrium_distance = 0.5 * (equilibrium_distance_i * scale_i + equilibrium_distance_j * scale_j);
	potential.cutoff_distance = cutoff_factor * potential.equilibrium_distance;
	potential.well_depth *= std::sqrt(size_i * size_j);
	return interaction;
}

/// The wall potential (wall_potential()) of an element of the given size and linear size: a wall is as
/// hard as the mirror image of the element, which has its size
inline pair_potential sized_wall(pair_potential wall, real_t size, real_t scale, real_t cutoff_factor)
{
	wall.equilibrium_distance *= scale;
	wall.cutoff_distance = cutoff_factor * wall.equilibrium_distance;
	wall.well_depth *= size;
	return wall;
}

/**
 * The split of an element (environment::grow_cell).
 *
 * An element that reaches size 2 becomes two elements of size 1. Two elements of v0 side by side span
 * 2 r_eq along their axis, the parent they replace only 2^(1/d) r_eq. Placed at their final distance r_eq
 * at once, the daughters would push into the neighbours on that axis by up to (2 - 2^(1/d)) / 2 r_eq each,
 * which at a large steepness is a force that one step turns into a jump out of the cell. So the daughters
 * start p0 r_eq apart, with p0 = 2^(1/d) - 1: both then lie within the parent, and a neighbour that rested
 * against the parent rests against the nearer daughter. Over the ramp duration the bond between the two
 * has the equilibrium distance p r_eq and the well depth p^2 u, with p rising linearly from p0 to 1, so the
 * daughters push apart like a growing rod and move their neighbours aside at that pace. The stiffness
 * 8 rho^2 u / r_eq^2 of the bond does not depend on p, so the ramp does not lower the stable timestep.
 * A daughter does not split again before its ramp is over.
 *
 * In one dimension p0 = 1: two daughters of length r_eq fill their parent of 2 r_eq exactly and there is
 * nothing to ramp.
 */

/// p0 = 2^(1/dims) - 1: the distance at which the daughters of a split start, in units of r_eq
inline real_t split_start_fraction(index_t dims) { return std::pow(2.0, 1.0 / static_cast<real_t>(dims)) - 1.0; }

/// Duration of the ramp after a split in a cell of the given type: split_duration relaxation times of a bond
inline real_t split_ramp_duration(const cell_type& type, const simulation_parameters& params)
{
	const real_t stiffness = 8.0 * params.steepness * params.steepness * type.intra_well_depth
							 / (type.equilibrium_distance * type.equilibrium_distance);
	return params.split_duration * type.drag_coefficient / stiffness;
}

/// p of a ramp of the given duration with time_left to go: from p0 at the start to 1 at the end
inline real_t split_ramp_fraction(real_t time_left, real_t duration, index_t dims)
{
	const real_t start = split_start_fraction(dims);
	return 1.0 - (1.0 - start) * std::min(time_left / duration, 1.0);
}

/// The interaction of two daughters at the fraction p of their ramp: equilibrium distance and cutoff
/// times p, well depth times p^2
inline pair_interaction ramped_interaction(pair_interaction interaction, real_t fraction, real_t cutoff_factor)
{
	pair_potential& potential = interaction.potential;
	potential.equilibrium_distance *= fraction;
	potential.cutoff_distance = cutoff_factor * potential.equilibrium_distance;
	potential.well_depth *= fraction * fraction;
	return interaction;
}

} // namespace physicore::mechanics::micromechanics
