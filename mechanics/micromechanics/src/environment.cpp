#include "micromechanics/environment.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include <common/base_agent_data.h>

#include "micromechanics/cell_placement.h"
#include "micromechanics/counter_random.h"
#include "micromechanics/element_size.h"

namespace physicore::mechanics::micromechanics {

environment::environment(const cartesian_mesh& mesh, real_t timestep) : mechanics_timestep(timestep), mesh(mesh)
{
	cells = std::make_shared<cell_container>(std::make_unique<cell_data>(mesh.dims));

	auto base_data = std::make_unique<physicore::base_agent_data>(mesh.dims);
	auto data = std::make_unique<agent_data>(*base_data);
	agents = std::make_shared<agent_container>(std::move(base_data), std::move(data));
}

void environment::run_single_timestep()
{
	if (!solver)
	{
		throw std::runtime_error("Micromechanics solver is not set");
	}

	solver->solve(*this, 1);
}

void environment::serialize_state(real_t current_time)
{
	if (serializer)
	{
		serializer->serialize(*this, current_time);
	}
}

index_t environment::add_cell_type(cell_type type)
{
	cell_types.push_back(std::move(type));
	return cell_types.size() - 1;
}

cell_interface* environment::create_cell(index_t type_index)
{
	if (type_index >= cell_types.size())
	{
		throw std::out_of_range("Invalid cell type index");
	}
	const cell_type& type = cell_types[type_index];

	auto* new_cell = cells->create();
	new_cell->type_index() = type_index;
	new_cell->is_motile() = type.is_motile ? 1 : 0;
	new_cell->migration_speed() = type.migration_speed;
	new_cell->persistence_time() = type.persistence_time;
	new_cell->migration_bias() = type.migration_bias;
	return new_cell;
}

cell_interface* environment::create_cell(std::span<const real_t> centre, index_t elements_count)
{
	return create_cell_of_type(0, centre, elements_count);
}

cell_interface* environment::create_cell_of_type(index_t type_index, std::span<const real_t> centre)
{
	if (type_index >= cell_types.size())
	{
		throw std::out_of_range("Invalid cell type index");
	}
	return create_cell_of_type(type_index, centre, cell_types[type_index].elements_per_cell);
}

cell_interface* environment::create_cell_of_type(index_t type_index, std::span<const real_t> centre,
												 index_t elements_count)
{
	if (type_index >= cell_types.size())
	{
		throw std::out_of_range("Invalid cell type index");
	}

	const index_t dims = mesh.dims;
	if (centre.size() != dims)
	{
		throw std::invalid_argument("The centre of a cell needs one value per dimension");
	}

	const std::vector<real_t> offsets =
		packed_ball_positions(dims, elements_count, cell_types[type_index].equilibrium_distance);

	auto* new_cell = create_cell(type_index);
	const index_t cell_index = cells->size() - 1;

	// the cell sits at the centre of mass of its sub-agents
	std::ranges::copy(centre, new_cell->position().begin());
	for (index_t i = 0; i < elements_count; ++i)
	{
		auto position = create_agent(cell_index)->position();
		for (index_t d = 0; d < dims; ++d)
		{
			position[d] = centre[d] + offsets[i * dims + d];
			new_cell->position()[d] += offsets[i * dims + d] / static_cast<real_t>(elements_count);
		}
	}

	return new_cell;
}

namespace {
// Indices of the sub-agents of one cell, in container order
std::vector<index_t> members_of(const agent_data& agents, index_t cell_index)
{
	std::vector<index_t> members;
	for (index_t i = 0; i < agents.agents_count; ++i)
	{
		if (agents.cell_indices[i] == cell_index)
		{
			members.push_back(i);
		}
	}
	return members;
}

// Centre of mass of the given sub-agents: their mean position, each weighted by its size
std::array<real_t, 3> centre_of(const agent_data& agents, const std::vector<index_t>& members, index_t granularity)
{
	const index_t dims = agents.base_data.dims;

	real_t total_size = 0.0;
	for (const index_t i : members)
	{
		total_size += element_size(agents.size_increments[i], granularity);
	}

	std::array<real_t, 3> centre {};
	for (const index_t i : members)
	{
		const real_t size = element_size(agents.size_increments[i], granularity);
		for (index_t d = 0; d < dims; ++d)
		{
			centre.at(d) += size * agents.base_data.positions[i * dims + d] / total_size;
		}
	}
	return centre;
}

// Growth uses its own stream of random numbers, unrelated to the one of the thermal noise
constexpr std::uint64_t growth_stream = 0x67726F7774680000ULL;

// Candidate positions tried at most for a new sub-agent
constexpr index_t growth_candidates = 64;

// A candidate with at least this much room, in equilibrium distances, is taken without looking further
constexpr real_t enough_room = 0.95;
} // namespace

agent_interface* environment::grow_cell(index_t cell_index)
{
	if (cell_index >= cells->size())
	{
		throw std::out_of_range("Invalid cell index");
	}

	const index_t dims = mesh.dims;
	// the spacing of the elements of this cell's type
	const real_t equilibrium_distance =
		cell_types.at(cells->get_agent_at(cell_index)->type_index()).equilibrium_distance;
	const std::uint64_t seed = mix(params.random_seed ^ growth_stream);
	const index_t growth_step = growth_events++;

	std::array<real_t, 3> best_position {};
	{
		const agent_data& agent_values = generic_agent_solver<agent>::retrieve_agent_data(*agents);
		const std::vector<index_t> members = members_of(agent_values, cell_index);
		const std::vector<real_t>& positions = agent_values.base_data.positions;

		if (members.empty())
		{
			// the first sub-agent of a cell goes where the cell is
			std::ranges::copy(cells->get_agent_at(cell_index)->position(), best_position.begin());
		}

		real_t best_room = -1.0;
		const real_t squared_enough_room = std::pow(enough_room * equilibrium_distance, 2);
		for (index_t trial = 0; trial < growth_candidates && !members.empty() && best_room < squared_enough_room;
			 ++trial)
		{
			// one equilibrium distance from a random sub-agent of the cell, in a random direction
			const index_t anchor = members[random_bits(seed, growth_step, trial, dims, 0) % members.size()];

			std::array<real_t, 3> direction {};
			real_t squared_length = 0.0;
			for (index_t d = 0; d < dims; ++d)
			{
				direction.at(d) = standard_normal(seed, growth_step, trial, d);
				squared_length += direction.at(d) * direction.at(d);
			}
			if (squared_length == 0.0)
			{
				direction[0] = 1.0;
				squared_length = 1.0;
			}

			std::array<real_t, 3> position {};
			for (index_t d = 0; d < dims; ++d)
			{
				position.at(d) =
					positions[anchor * dims + d] + equilibrium_distance * direction.at(d) / std::sqrt(squared_length);
			}

			// in a domain with walls a candidate beyond a wall is moved onto it; how much room it has
			// there is judged like for any other candidate
			for (index_t d = 0; d < dims && params.domain_walls; ++d)
			{
				position.at(d) = std::clamp(position.at(d), static_cast<real_t>(mesh.bounding_box_mins.at(d)),
											static_cast<real_t>(mesh.bounding_box_maxs.at(d)));
			}

			// room: squared distance to the nearest sub-agent of any cell
			real_t room = std::numeric_limits<real_t>::max();
			for (index_t i = 0; i < agent_values.agents_count; ++i)
			{
				real_t squared_distance = 0.0;
				for (index_t d = 0; d < dims; ++d)
				{
					squared_distance +=
						(positions[i * dims + d] - position.at(d)) * (positions[i * dims + d] - position.at(d));
				}
				room = std::min(room, squared_distance);
			}

			if (room > best_room)
			{
				best_room = room;
				best_position = position;
			}
		}
	}

	auto* new_agent = create_agent(cell_index);
	std::ranges::copy_n(best_position.begin(), static_cast<std::ptrdiff_t>(dims), new_agent->position().begin());

	return new_agent;
}

index_t environment::grow_cell(index_t cell_index, real_t volume)
{
	if (cell_index >= cells->size())
	{
		throw std::out_of_range("Invalid cell index");
	}
	if (!std::isfinite(volume) || volume < 0.0)
	{
		throw std::invalid_argument("The volume a cell grows by must be a finite number that is not negative");
	}
	const index_t granularity = params.growth_granularity;
	if (granularity == 0)
	{
		throw std::invalid_argument("The growth granularity must be at least 1");
	}

	std::vector<real_t>& pending = generic_agent_solver<cell>::retrieve_agent_data(*cells).pending_growth;
	pending[cell_index] += volume * static_cast<real_t>(granularity);

	std::vector<index_t> members = members_of(generic_agent_solver<agent>::retrieve_agent_data(*agents), cell_index);
	index_t created = 0;

	if (members.empty())
	{
		// the first sub-agent of a cell takes a whole v0 and goes where the cell is
		if (pending[cell_index] < static_cast<real_t>(granularity))
		{
			return created;
		}
		pending[cell_index] -= static_cast<real_t>(granularity);

		auto* first = create_agent(cell_index);
		std::ranges::copy(cells->get_agent_at(cell_index)->position(), first->position().begin());
		members.push_back(agents->size() - 1);
		++created;
	}

	// A sub-agent still in the ramp of its last split would split again with one more increment. It waits
	// instead: the ramp of the earlier split would end at once, and its partner, still well inside the
	// equilibrium distance, would be pushed out in a single step.
	const auto may_take_increment = [this, granularity](index_t element) {
		const agent_data& agent_values = generic_agent_solver<agent>::retrieve_agent_data(*agents);
		return agent_values.split_partners[element] == no_agent
			   || agent_values.size_increments[element] + 1 < granularity;
	};

	const std::uint64_t seed = mix(params.random_seed ^ growth_stream);
	while (pending[cell_index] >= 1.0)
	{
		// Each increment goes to a sub-agent drawn from all members. If that one waits, it is drawn again
		// from the others that may take it, which leaves every one of them equally likely.
		const std::uint64_t increment = growth_increments;
		index_t chosen = members[random_bits(seed, increment, 0, 0, 0) % members.size()];
		if (!may_take_increment(chosen))
		{
			std::vector<index_t> takers;
			std::ranges::copy_if(members, std::back_inserter(takers), may_take_increment);
			if (takers.empty())
			{
				// every sub-agent waits; the volume stays pending until a ramp ends
				break;
			}
			chosen = takers[random_bits(seed, increment, 1, 0, 0) % takers.size()];
		}
		pending[cell_index] -= 1.0;
		++growth_increments;

		add_volume(cell_index, 1.0 / static_cast<real_t>(granularity));
		index_t& increments = generic_agent_solver<agent>::retrieve_agent_data(*agents).size_increments[chosen];
		++increments;
		if (increments >= granularity)
		{
			members.push_back(split_element(chosen, seed, increment));
			++created;
		}
	}

	return created;
}

namespace {
// In a domain with walls, moves a position beyond a wall onto it
void put_inside(std::array<real_t, 3>& position, const cartesian_mesh& mesh, bool domain_walls)
{
	for (index_t d = 0; d < mesh.dims && domain_walls; ++d)
	{
		position.at(d) = std::clamp(position.at(d), static_cast<real_t>(mesh.bounding_box_mins.at(d)),
									static_cast<real_t>(mesh.bounding_box_maxs.at(d)));
	}
}

// Random unit vector, identified by seed, increment and trial
std::array<real_t, 3> random_direction(std::uint64_t seed, std::uint64_t increment, index_t trial, index_t dims)
{
	std::array<real_t, 3> direction {};
	real_t squared_length = 0.0;
	for (index_t d = 0; d < dims; ++d)
	{
		direction.at(d) = standard_normal(seed, increment, trial, d);
		squared_length += direction.at(d) * direction.at(d);
	}
	if (squared_length == 0.0)
	{
		return { 1.0, 0.0, 0.0 };
	}
	for (real_t& component : direction)
	{
		component /= std::sqrt(squared_length);
	}
	return direction;
}

// Squared room of a position: the smallest squared distance to a sub-agent other than skipped, each over the
// squared equilibrium distance of that sub-agent with a daughter
real_t squared_room(std::span<const real_t, 3> position, const agent_data& agent_values,
					const std::vector<real_t>& squared_contacts, index_t skipped, index_t dims)
{
	const std::vector<real_t>& positions = agent_values.base_data.positions;
	real_t room = std::numeric_limits<real_t>::max();
	for (index_t j = 0; j < agent_values.agents_count; ++j)
	{
		if (j == skipped)
			continue;
		real_t squared_distance = 0.0;
		for (index_t d = 0; d < dims; ++d)
		{
			squared_distance += std::pow(positions[j * dims + d] - position[d], 2);
		}
		room = std::min(room, squared_distance / squared_contacts[j]);
	}
	return room;
}
} // namespace

std::array<real_t, 3> environment::split_axis(index_t element, std::uint64_t seed, std::uint64_t increment)
{
	const index_t dims = mesh.dims;
	const agent_data& agent_values = generic_agent_solver<agent>::retrieve_agent_data(*agents);
	const cell_data& cell_values = generic_agent_solver<cell>::retrieve_agent_data(*cells);
	const real_t equilibrium_distance =
		cell_types.at(cell_values.type_indices[agent_values.cell_indices[element]]).equilibrium_distance;

	// Equilibrium distance between a daughter, of size 1, and every other sub-agent. Room is measured in these,
	// so a large neighbour needs more room than a small one.
	std::vector<real_t> squared_contacts(agent_values.agents_count, 0.0);
	for (index_t j = 0; j < agent_values.agents_count; ++j)
	{
		const index_t cell_j = agent_values.cell_indices[j];
		const real_t distance_j =
			cell_types.at(cell_j < cell_values.cells_count ? cell_values.type_indices[cell_j] : 0).equilibrium_distance
			* linear_scale(element_size(agent_values.size_increments[j], params.growth_granularity), dims);
		squared_contacts[j] = std::pow(0.5 * (equilibrium_distance + distance_j), 2);
	}

	std::array<real_t, 3> centre {};
	std::copy_n(&agent_values.base_data.positions[element * dims], dims, centre.begin());

	std::array<real_t, 3> axis = { 1.0, 0.0, 0.0 };
	real_t best_room = -1.0;
	for (index_t trial = 0; trial < growth_candidates && best_room < enough_room * enough_room; ++trial)
	{
		const std::array<real_t, 3> direction = random_direction(seed, increment, trial + 1, dims);

		// the room of the more crowded daughter at the final distance
		real_t room = std::numeric_limits<real_t>::max();
		for (const real_t side : { -0.5, 0.5 })
		{
			std::array<real_t, 3> daughter {};
			for (index_t d = 0; d < dims; ++d)
			{
				daughter.at(d) = centre.at(d) + side * equilibrium_distance * direction.at(d);
			}
			put_inside(daughter, mesh, params.domain_walls);
			room = std::min(room, squared_room(daughter, agent_values, squared_contacts, element, dims));
		}

		if (room > best_room)
		{
			best_room = room;
			axis = direction;
		}
	}
	return axis;
}

index_t environment::split_element(index_t element, std::uint64_t seed, std::uint64_t increment)
{
	const index_t dims = mesh.dims;
	const index_t cell_index = generic_agent_solver<agent>::retrieve_agent_data(*agents).cell_indices[element];
	const cell_type& type = cell_types.at(cells->get_agent_at(cell_index)->type_index());
	const real_t equilibrium_distance = type.equilibrium_distance;

	std::array<real_t, 3> centre {};
	std::ranges::copy(agents->get_agent_at(element)->position(), centre.begin());
	const std::array<real_t, 3> axis = split_axis(element, seed, increment);

	// grow_cell() never splits a sub-agent during its ramp; one whose increments were set by hand ends it here
	generic_agent_solver<agent>::retrieve_agent_data(*agents).end_split_ramp(element);

	const real_t ramp_duration = split_ramp_duration(type, params);
	const real_t start = ramp_duration > 0.0 ? split_start_fraction(dims) : 1.0;

	auto* daughter = create_agent(cell_index);
	const index_t daughter_index = agents->size() - 1;
	auto* parent = agents->get_agent_at(element);

	for (const auto& [target, side] : { std::pair { parent, -0.5 }, std::pair { daughter, 0.5 } })
	{
		std::array<real_t, 3> position {};
		for (index_t d = 0; d < dims; ++d)
		{
			position.at(d) = centre.at(d) + side * start * equilibrium_distance * axis.at(d);
		}
		put_inside(position, mesh, params.domain_walls);
		std::ranges::copy_n(position.begin(), static_cast<std::ptrdiff_t>(dims), target->position().begin());
	}
	std::ranges::copy(parent->velocity(), daughter->velocity().begin());

	agent_data& agent_values = generic_agent_solver<agent>::retrieve_agent_data(*agents);
	agent_values.size_increments[element] = 0;
	// create_agent() added the daughter's v0; the parent gives it up, so the volume of the cell is unchanged
	add_volume(cell_index, -1.0);
	if (start < 1.0)
	{
		agent_values.split_partners[element] = daughter_index;
		agent_values.split_partners[daughter_index] = element;
		agent_values.split_ramp_times[element] = ramp_duration;
		agent_values.split_ramp_times[daughter_index] = ramp_duration;
	}

	return daughter_index;
}

cell_interface* environment::divide_cell(index_t cell_index, std::span<const real_t> normal, real_t daughter_fraction)
{
	if (cell_index >= cells->size())
	{
		throw std::out_of_range("Invalid cell index");
	}

	const index_t dims = mesh.dims;
	if (normal.size() != dims)
	{
		throw std::invalid_argument("The normal of the division plane needs one value per dimension");
	}
	if (std::ranges::all_of(normal, [](real_t x) { return x == 0.0; }))
	{
		throw std::invalid_argument("The normal of the division plane must not be zero");
	}
	// written as a positive condition so that a NaN fraction is rejected as well
	const bool valid_fraction = daughter_fraction > 0.0 && daughter_fraction < 1.0;
	if (!valid_fraction)
	{
		throw std::invalid_argument("The daughter fraction must be between 0 and 1");
	}

	std::vector<index_t> members = members_of(generic_agent_solver<agent>::retrieve_agent_data(*agents), cell_index);
	if (members.size() < 2)
	{
		throw std::invalid_argument("A cell needs at least two sub-agents to divide");
	}

	// order the sub-agents along the normal; equal projections keep their container order
	{
		const std::vector<real_t>& positions =
			generic_agent_solver<agent>::retrieve_agent_data(*agents).base_data.positions;
		const auto projection = [&](index_t i) {
			real_t sum = 0.0;
			for (index_t d = 0; d < dims; ++d)
			{
				sum += positions[i * dims + d] * normal[d];
			}
			return sum;
		};
		std::ranges::stable_sort(members, [&](index_t a, index_t b) { return projection(a) < projection(b); });
	}

	// The daughter takes the sub-agents furthest along the normal, as many as bring its volume nearest to the
	// fraction (on a tie the larger number); both cells keep at least one. Sizes are multiples of 1 / m and
	// sum exactly, so with all sizes 1 this rounds fraction * count like std::llround.
	const index_t daughter_count = [&] {
		const agent_data& agent_values = generic_agent_solver<agent>::retrieve_agent_data(*agents);
		real_t total = 0.0;
		for (const index_t i : members)
		{
			total += element_size(agent_values.size_increments[i], params.growth_granularity);
		}
		const real_t target = daughter_fraction * total;

		index_t best = 1;
		real_t best_miss = std::numeric_limits<real_t>::max();
		real_t taken = 0.0;
		for (index_t count = 1; count < members.size(); ++count)
		{
			taken +=
				element_size(agent_values.size_increments[members[members.size() - count]], params.growth_granularity);
			if (std::abs(taken - target) <= best_miss)
			{
				best = count;
				best_miss = std::abs(taken - target);
			}
		}
		return best;
	}();
	const index_t parent_count = members.size() - daughter_count;

	auto* daughter = create_cell(cells->get_agent_at(cell_index)->type_index());
	const index_t daughter_index = cells->size() - 1;
	auto* parent = cells->get_agent_at(cell_index);

	daughter->is_movable() = parent->is_movable();
	daughter->is_motile() = parent->is_motile();
	daughter->migration_speed() = parent->migration_speed();
	daughter->migration_bias() = parent->migration_bias();
	daughter->persistence_time() = parent->persistence_time();
	std::ranges::copy(parent->migration_bias_direction(), daughter->migration_bias_direction().begin());
	std::ranges::copy(parent->motility_direction(), daughter->motility_direction().begin());
	std::ranges::copy(parent->velocity(), daughter->velocity().begin());

	agent_data& agent_values = generic_agent_solver<agent>::retrieve_agent_data(*agents);
	cell_data& cell_values = generic_agent_solver<cell>::retrieve_agent_data(*cells);

	const std::vector<index_t> staying(members.begin(), members.begin() + static_cast<std::ptrdiff_t>(parent_count));
	const std::vector<index_t> leaving(members.begin() + static_cast<std::ptrdiff_t>(parent_count), members.end());

	for (const index_t i : leaving)
	{
		agent_values.cell_indices[i] = daughter_index;
	}
	cell_values.agent_counts[cell_index] = parent_count;
	cell_values.agent_counts[daughter_index] = daughter_count;
	cell_values.volumes[cell_index] = 0.0;
	cell_values.volumes[daughter_index] = 0.0;
	for (const index_t i : members)
	{
		add_volume(agent_values.cell_indices[i],
				   element_size(agent_values.size_increments[i], params.growth_granularity));
	}

	// both cells sit at the centres of mass of their sub-agents
	const std::array<real_t, 3> parent_centre = centre_of(agent_values, staying, params.growth_granularity);
	const std::array<real_t, 3> daughter_centre = centre_of(agent_values, leaving, params.growth_granularity);
	std::ranges::copy_n(parent_centre.begin(), static_cast<std::ptrdiff_t>(dims), parent->position().begin());
	std::ranges::copy_n(daughter_centre.begin(), static_cast<std::ptrdiff_t>(dims), daughter->position().begin());

	return daughter;
}

std::vector<real_t> environment::longest_axis(index_t cell_index)
{
	if (cell_index >= cells->size())
	{
		throw std::out_of_range("Invalid cell index");
	}

	const index_t dims = mesh.dims;
	const agent_data& agent_values = generic_agent_solver<agent>::retrieve_agent_data(*agents);
	const std::vector<index_t> members = members_of(agent_values, cell_index);

	std::vector<real_t> axis(dims, 0.0);
	axis[0] = 1.0;
	if (members.size() < 2)
	{
		return axis;
	}

	// covariance of the sub-agent positions, each weighted by its size like the centre of mass
	const std::array<real_t, 3> centre = centre_of(agent_values, members, params.growth_granularity);
	std::array<std::array<real_t, 3>, 3> covariance {};
	for (const index_t i : members)
	{
		const real_t size = element_size(agent_values.size_increments[i], params.growth_granularity);
		for (index_t a = 0; a < dims; ++a)
		{
			for (index_t b = 0; b < dims; ++b)
			{
				covariance.at(a).at(b) += size * (agent_values.base_data.positions[i * dims + a] - centre.at(a))
										  * (agent_values.base_data.positions[i * dims + b] - centre.at(b));
			}
		}
	}

	// Its eigenvector with the largest eigenvalue, by power iteration. The start is the coordinate
	// axis with the largest spread, which cannot be perpendicular to that eigenvector.
	index_t widest = 0;
	for (index_t d = 1; d < dims; ++d)
	{
		if (covariance.at(d).at(d) > covariance.at(widest).at(widest))
		{
			widest = d;
		}
	}
	if (covariance.at(widest).at(widest) == 0.0)
	{
		return axis;
	}
	std::ranges::fill(axis, 0.0);
	axis[widest] = 1.0;

	for (int iteration = 0; iteration < 200; ++iteration)
	{
		std::array<real_t, 3> next {};
		real_t squared_length = 0.0;
		for (index_t a = 0; a < dims; ++a)
		{
			for (index_t b = 0; b < dims; ++b)
			{
				next.at(a) += covariance.at(a).at(b) * axis[b];
			}
			squared_length += next.at(a) * next.at(a);
		}
		for (index_t d = 0; d < dims; ++d)
		{
			axis[d] = next.at(d) / std::sqrt(squared_length);
		}
	}

	// an axis has no sign: by convention its largest component is positive
	const auto largest = std::ranges::max_element(axis, {}, [](real_t x) { return std::abs(x); });
	if (*largest < 0.0)
	{
		for (real_t& x : axis)
		{
			x = -x;
		}
	}

	return axis;
}

agent_interface* environment::create_agent(index_t cell_index)
{
	if (cell_index >= cells->size())
	{
		throw std::out_of_range("Invalid cell index");
	}

	auto* new_agent = agents->create();
	new_agent->cell_index() = cell_index;

	++generic_agent_solver<cell>::retrieve_agent_data(*cells).agent_counts[cell_index];
	add_volume(cell_index, 1.0);

	return new_agent;
}

void environment::add_volume(index_t cell_index, real_t sizes)
{
	if (cell_index >= cells->size())
	{
		return;
	}
	cell_data& cell_values = generic_agent_solver<cell>::retrieve_agent_data(*cells);
	cell_values.volumes[cell_index] +=
		sizes * element_volume(mesh.dims, cell_types.at(cell_values.type_indices[cell_index]).equilibrium_distance);
}

void environment::remove_agent(index_t agent_index)
{
	if (agent_index >= agents->size())
	{
		throw std::out_of_range("Invalid agent index");
	}

	const agent_data& agent_values = generic_agent_solver<agent>::retrieve_agent_data(*agents);
	const index_t cell_index = agent_values.cell_indices[agent_index];
	if (cell_index != no_cell)
	{
		--generic_agent_solver<cell>::retrieve_agent_data(*cells).agent_counts[cell_index];
		add_volume(cell_index, -element_size(agent_values.size_increments[agent_index], params.growth_granularity));
	}

	agents->remove_at(agent_index);
}

void environment::remove_cell(index_t cell_index)
{
	if (cell_index >= cells->size())
	{
		throw std::out_of_range("Invalid cell index");
	}

	auto& cell_indices = generic_agent_solver<agent>::retrieve_agent_data(*agents).cell_indices;

	// Going backwards, the sub-agent moved into a freed slot has already been checked.
	for (index_t i = agents->size(); i-- > 0;)
	{
		if (cell_indices[i] == cell_index)
		{
			agents->remove_at(i);
		}
	}

	// The last cell is about to take over the freed index.
	const index_t last_cell_index = cells->size() - 1;
	if (cell_index != last_cell_index)
	{
		std::ranges::replace(cell_indices, last_cell_index, cell_index);
	}

	cells->remove_at(cell_index);
}

} // namespace physicore::mechanics::micromechanics
