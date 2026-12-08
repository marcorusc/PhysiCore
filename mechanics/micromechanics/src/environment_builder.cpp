#include "micromechanics/environment_builder.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "config_reader.h"
#include "micromechanics/pair_potential.h"
#include "micromechanics/solver_registry.h"
#include "micromechanics/vtk_serializer.h"

namespace physicore::mechanics::micromechanics {

namespace {

// The smallest spacing searched, in units of the equilibrium distance. A packing whose energy keeps
// falling down to it has no stable spacing: it collapses.
constexpr real_t smallest_spacing = 0.5;

// Squared distance from the origin to site (i, j, k) of the close packing of the dimension, in units of
// the spacing, or a negative number if (i, j, k) is not a site
real_t squared_site_distance(index_t dims, sindex_t i, sindex_t j, sindex_t k)
{
	const auto x = static_cast<real_t>(i);
	const auto y = static_cast<real_t>(j);
	const auto z = static_cast<real_t>(k);
	if (dims == 1)
	{
		return x * x;
	}
	if (dims == 2)
	{
		// hexagonal packing: each row shifted by half a spacing against the one below
		const real_t across = x + 0.5 * y;
		const real_t up = 0.5 * std::numbers::sqrt3 * y;
		return across * across + up * up;
	}
	// face-centred cubic packing: the integer points with an even sum, scaled to unit spacing
	return (i + j + k) % 2 == 0 ? 0.5 * (x * x + y * y + z * z) : -1.0;
}

// Distances from one site of the close packing of the dimension to all others closer than radius, in
// units of the spacing and in ascending order: the chain on a line, the hexagonal packing in the plane,
// the face-centred cubic packing in space.
std::vector<real_t> close_packing_distances(index_t dims, real_t radius)
{
	// far enough along every axis for each of the three lattices to cover the radius
	const auto reach = static_cast<sindex_t>(std::ceil(2.0 * radius));
	const sindex_t reach_j = dims >= 2 ? reach : 0;
	const sindex_t reach_k = dims == 3 ? reach : 0;

	std::vector<real_t> distances;
	for (sindex_t i = -reach; i <= reach; ++i)
	{
		for (sindex_t j = -reach_j; j <= reach_j; ++j)
		{
			for (sindex_t k = -reach_k; k <= reach_k; ++k)
			{
				const real_t squared = squared_site_distance(dims, i, j, k);
				if (squared > 0.0 && squared < radius * radius)
				{
					distances.push_back(std::sqrt(squared));
				}
			}
		}
	}
	std::ranges::sort(distances);
	return distances;
}

// Energy per element of the close packing with this spacing, in units of the well depth; the spacing
// and the cutoff in units of the equilibrium distance, the distances in units of the spacing
real_t close_packing_energy(const std::vector<real_t>& distances, real_t spacing, const simulation_parameters& params)
{
	const pair_potential potential { .well_depth = 1.0,
									 .equilibrium_distance = 1.0,
									 .steepness = params.steepness,
									 .cutoff_distance = params.cutoff_factor };
	real_t energy = 0.0;
	for (const real_t distance : distances)
	{
		const real_t r = spacing * distance;
		if (r >= params.cutoff_factor)
		{
			break;
		}
		energy += potential_energy(potential, r * r);
	}
	return 0.5 * energy; // each pair is shared by two elements
}

// Stiffness V'' of a pair at distance r, in units of the well depth and the equilibrium distance. With
// t = exp(steepness (1 - r^2)), V' = -4 steepness r t (t - 1) and dt/dr = -2 steepness r t.
real_t pair_stiffness(real_t r, real_t steepness)
{
	const real_t t = std::exp(steepness * (1.0 - r * r));
	return 4.0 * steepness * t * (steepness * r * r * (4.0 * t - 2.0) - (t - 1.0));
}

} // namespace

real_t close_packing_spacing(const simulation_parameters& params, index_t dims)
{
	if (dims < 1 || dims > 3)
	{
		throw std::invalid_argument("The dimension must be 1, 2 or 3");
	}

	const std::vector<real_t> distances = close_packing_distances(dims, params.cutoff_factor / smallest_spacing);
	const auto energy = [&](real_t spacing) { return close_packing_energy(distances, spacing, params); };

	// Golden-section search between the smallest spacing and the equilibrium distance. Beyond the
	// equilibrium distance every pair attracts, so the energy only rises there.
	const real_t ratio = 0.5 * (std::sqrt(5.0) - 1.0);
	real_t lower = smallest_spacing;
	real_t upper = 1.0;
	real_t left = upper - ratio * (upper - lower);
	real_t right = lower + ratio * (upper - lower);
	real_t energy_left = energy(left);
	real_t energy_right = energy(right);
	while (upper - lower > 1e-10)
	{
		if (energy_left < energy_right)
		{
			upper = right;
			right = left;
			energy_right = energy_left;
			left = upper - ratio * (upper - lower);
			energy_left = energy(left);
		}
		else
		{
			lower = left;
			left = right;
			energy_left = energy_right;
			right = lower + ratio * (upper - lower);
			energy_right = energy(right);
		}
	}
	const real_t spacing = 0.5 * (lower + upper);

	if (spacing < smallest_spacing + 1e-3 || !(pair_stiffness(spacing, params.steepness) > 0.0))
	{
		std::ostringstream message;
		message << "With steepness " << params.steepness << " and cutoff factor " << params.cutoff_factor
				<< " a close packing of elements in " << dims
				<< "D has no stable spacing: the attraction of distant elements collapses it. Use a larger "
				   "steepness or a smaller cutoff factor";
		throw std::invalid_argument(message.str());
	}
	return spacing;
}

real_t largest_stable_timestep(const cell_type& type, const simulation_parameters& params, index_t dims)
{
	// the bond stiffness at the spacing at which a close packing is at rest, not at the equilibrium
	// distance: the attraction of the neighbours beyond the nearest pulls the packing together
	const real_t spacing = close_packing_spacing(params, dims);
	const real_t well_depth = std::max(type.intra_well_depth, type.inter_well_depth);
	const real_t stiffness = well_depth * pair_stiffness(spacing, params.steepness)
							 / (type.equilibrium_distance * type.equilibrium_distance);

	// largest eigenvalue of the stiffness matrix of a close packing, in units of the bond stiffness
	const real_t largest_eigenvalue = 2.0 * (static_cast<real_t>(dims) + 1.0); // 4, 6, 8

	// A finite cell can hold a few bonds tighter than the bulk packing. The largest rate measured in
	// relaxed cells of 64 to 512 elements was 1.24 times the bulk estimate; this margin covers it.
	constexpr real_t margin = 0.75;

	return margin * 2.0 * type.drag_coefficient / (largest_eigenvalue * stiffness);
}

void environment_builder::set_time_step(real_t time_step) { timestep = time_step; }

void environment_builder::resize(index_t dims, std::array<sindex_t, 3> bounding_box_mins,
								 std::array<sindex_t, 3> bounding_box_maxs, std::array<index_t, 3> voxel_shape)
{
	mesh = cartesian_mesh(dims, bounding_box_mins, bounding_box_maxs, voxel_shape);
}

void environment_builder::set_parameters(const simulation_parameters& parameters) { params = parameters; }

void environment_builder::set_domain_walls(bool value) { params.domain_walls = value; }

index_t environment_builder::add_cell_type(cell_type type)
{
	cell_types.push_back(std::move(type));
	return cell_types.size() - 1;
}

void environment_builder::set_solver(std::string name) { solver_name = std::move(name); }

void environment_builder::set_vtk_output(std::string output_dir) { vtk_output = std::move(output_dir); }

std::unique_ptr<environment> environment_builder::build()
{
	if (!mesh)
	{
		throw std::invalid_argument("The domain is not set: call resize() before build()");
	}
	if (!(timestep > 0.0))
	{
		throw std::invalid_argument("The timestep must be positive: call set_time_step() before build()");
	}

	auto env = std::make_unique<environment>(*mesh, timestep);
	env->params = params;
	if (!cell_types.empty())
	{
		env->cell_types = cell_types;
	}

	// checks the values of every type
	const interaction_table table(env->cell_types, env->params);

	for (const cell_type& type : env->cell_types)
	{
		const real_t limit = largest_stable_timestep(type, env->params, mesh->dims);
		if (timestep >= limit)
		{
			std::ostringstream message;
			message << "The timestep " << timestep << " is too large for cell type '" << type.name
					<< "': it must stay below " << limit << ", and well below it to be accurate";
			throw std::invalid_argument(message.str());
		}
	}

	env->solver = solver_registry::instance().get(solver_name);
	if (!env->solver)
	{
		throw std::invalid_argument("The solver '" + solver_name + "' is not registered");
	}
	env->solver->initialize(*env);

	if (!vtk_output.empty())
	{
		env->serializer = make_vtk_agents_serializer(vtk_output);
	}

	return env;
}

// ------------------------------------------------------------------------------- from a settings file

namespace {

// The whole of text as a number. (std::from_chars would do, but not every standard library has it
// for floating-point numbers.)
bool parse_real(const std::string& text, real_t& value)
{
	if (text.empty())
	{
		return false;
	}
	char* end = nullptr;
	value = std::strtod(text.c_str(), &end);
	return end == text.c_str() + text.size();
}

// The whole of text as a count: digits only
bool parse_index(const std::string& text, index_t& value)
{
	if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
	{
		return false;
	}
	value = std::strtoull(text.c_str(), nullptr, 10);
	return true;
}

// One cell per line: x, y, z, type. The type is the ID of a cell type or its name. A first line that
// does not start with a number is taken as a header. Further columns are ignored.
void load_cell_positions(environment& env, const std::filesystem::path& file)
{
	std::ifstream input(file);
	if (!input)
	{
		throw std::runtime_error("Cannot open the cell positions file " + file.string());
	}

	const auto fail = [&file](index_t line_number, const std::string& what) {
		throw std::runtime_error(file.string() + ", line " + std::to_string(line_number) + ": " + what);
	};

	std::string line;
	index_t line_number = 0;
	while (std::getline(input, line))
	{
		++line_number;
		if (!line.empty() && line.back() == '\r')
		{
			line.pop_back();
		}
		if (line.find_first_not_of(" \t") == std::string::npos)
		{
			continue;
		}

		std::vector<std::string> fields;
		std::stringstream stream(line);
		for (std::string field; std::getline(stream, field, ',');)
		{
			const auto first = field.find_first_not_of(" \t");
			const auto last = field.find_last_not_of(" \t");
			fields.push_back(first == std::string::npos ? std::string {} : field.substr(first, last - first + 1));
		}

		std::array<real_t, 3> position {};
		bool numeric = fields.size() >= 4;
		for (std::size_t d = 0; d < 3 && numeric; ++d)
		{
			numeric = parse_real(fields[d], position.at(d));
		}
		if (!numeric)
		{
			if (line_number == 1)
			{
				continue; // the header
			}
			fail(line_number, "expected x, y, z, type");
		}

		// the type: an ID, or else a name
		index_t type_index = env.cell_types.size();
		const std::string& type_field = fields[3];
		if (!parse_index(type_field, type_index))
		{
			const auto found = std::ranges::find(env.cell_types, type_field, &cell_type::name);
			type_index = static_cast<index_t>(found - env.cell_types.begin());
		}
		if (type_index >= env.cell_types.size())
		{
			fail(line_number, "unknown cell type '" + type_field + "'");
		}

		env.create_cell_of_type(type_index, std::span<const real_t>(position.data(), env.mesh.dims));
	}
}

} // namespace

std::unique_ptr<environment> environment::create_from_config(const std::filesystem::path& config_file)
{
	const simulation_config config = parse_simulation_config(config_file);

	environment_builder builder;
	builder.set_time_step(config.timestep);
	builder.resize(config.dims, config.bounding_box_mins, config.bounding_box_maxs, config.voxel_shape);
	builder.set_parameters(config.params);
	for (const cell_type& type : config.cell_types)
	{
		builder.add_cell_type(type);
	}

	std::unique_ptr<environment> env;
	try
	{
		env = builder.build();
		if (config.cell_positions_file)
		{
			load_cell_positions(*env, *config.cell_positions_file);
			// brings the cells in line with their sub-agents and checks that all are inside the domain
			env->solver->initialize(*env);
		}
	}
	catch (const std::invalid_argument& e)
	{
		throw std::runtime_error(config_file.string() + ": " + e.what());
	}

	return env;
}

} // namespace physicore::mechanics::micromechanics
