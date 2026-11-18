#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "micromechanics/environment_builder.h"
#include "micromechanics/pair_potential.h"
#include "micromechanics/solver_registry.h"

// The builder puts an environment together and refuses what cannot work, among it a timestep beyond
// the stability limit of forward Euler. These tests check the limit itself, against the formula and
// against what a cell actually does on either side of it.

namespace physicore::mechanics::micromechanics::tests {

namespace {
environment_builder builder_with_domain(index_t dims = 3)
{
	environment_builder builder;
	builder.resize(dims, { -50, -50, -50 }, { 50, 50, 50 }, { 10, 10, 10 });
	return builder;
}

// Largest distance of a sub-agent of the first cell from the centre of that cell
real_t reach_of_first_cell(environment& env)
{
	const auto centre = env.cells->get_agent_at(0)->position();
	real_t furthest = 0.0;
	for (index_t i = 0; i < env.agents->size(); ++i)
	{
		const auto position = env.agents->get_agent_at(i)->position();
		real_t squared = 0.0;
		for (std::size_t d = 0; d < position.size(); ++d)
		{
			squared += (position[d] - centre[d]) * (position[d] - centre[d]);
		}
		furthest = std::max(furthest, std::sqrt(squared));
	}
	return furthest;
}

// Energy per element of the face-centred cubic packing with this spacing, summed here independently of
// the library: the integer points with an even sum, scaled to unit spacing
real_t fcc_energy(real_t spacing, const simulation_parameters& params)
{
	const pair_potential potential { .well_depth = 1.0,
									 .equilibrium_distance = 1.0,
									 .steepness = params.steepness,
									 .cutoff_distance = params.cutoff_factor };
	real_t energy = 0.0;
	for (int i = -8; i <= 8; ++i)
	{
		for (int j = -8; j <= 8; ++j)
		{
			for (int k = -8; k <= 8; ++k)
			{
				if ((i + j + k) % 2 == 0 && (i != 0 || j != 0 || k != 0))
				{
					energy += potential_energy(potential, spacing * spacing * 0.5 * (i * i + j * j + k * k));
				}
			}
		}
	}
	return 0.5 * energy;
}

struct relaxation
{
	real_t reach_at_start;
	real_t reach_at_end;
	real_t last_step; // largest move of any element in the last step
};

// Places a cell of the default type with this many elements at the centre and runs it for 3000 steps of
// this timestep. Reach and step are infinite if the positions stopped being finite.
relaxation relax_one_cell(index_t dims, index_t elements, real_t timestep)
{
	// by hand and not with the builder, which would refuse the larger steps
	const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
	environment env({ dims, { -50, -50, -50 }, { 50, 50, 50 }, { 10, 10, 10 } }, timestep);
	env.create_cell(std::span<const real_t>(centre.data(), dims), elements);
	env.solver = solver_registry::instance().get("openmp_solver");
	env.solver->initialize(env);
	const real_t at_start = reach_of_first_cell(env);
	constexpr real_t infinity = std::numeric_limits<real_t>::infinity();
	try
	{
		env.solver->solve(env, 2999);
		std::vector<std::vector<real_t>> before;
		for (index_t i = 0; i < env.agents->size(); ++i)
		{
			const auto position = env.agents->get_agent_at(i)->position();
			before.emplace_back(position.begin(), position.end());
		}
		env.solver->solve(env, 1);

		real_t last_step = 0.0;
		for (index_t i = 0; i < env.agents->size(); ++i)
		{
			const auto position = env.agents->get_agent_at(i)->position();
			real_t squared = 0.0;
			for (std::size_t d = 0; d < position.size(); ++d)
			{
				squared += (position[d] - before[i][d]) * (position[d] - before[i][d]);
			}
			last_step = std::max(last_step, std::sqrt(squared));
		}
		return { .reach_at_start = at_start, .reach_at_end = reach_of_first_cell(env), .last_step = last_step };
	}
	catch (const std::runtime_error&)
	{
		// the solver stops when a position is no longer finite
		return { .reach_at_start = at_start, .reach_at_end = infinity, .last_step = infinity };
	}
}

// A relaxed cell is at rest: its elements move by far less than this in a step. Beyond the limit they
// never settle and move by 0.03 to 1 equilibrium distances in every step; below it, by 2e-3 at most.
constexpr real_t at_rest = 0.01;
} // namespace

TEST(ClosePackingSpacingTest, IsWhereTheEnergyOfTheFccPackingIsLowest)
{
	const simulation_parameters params; // steepness 2, cutoff factor 2.5

	// the attraction of the neighbours beyond the nearest pulls the packing in to 0.917
	const real_t spacing = close_packing_spacing(params, 3);
	EXPECT_NEAR(spacing, 0.9166, 1e-4);
	EXPECT_GT(fcc_energy(spacing - 0.01, params), fcc_energy(spacing, params));
	EXPECT_GT(fcc_energy(spacing + 0.01, params), fcc_energy(spacing, params));

	// fewer neighbours pull less: the hexagonal packing and the chain stay closer to the equilibrium distance
	EXPECT_NEAR(close_packing_spacing(params, 2), 0.9819, 1e-4);
	EXPECT_NEAR(close_packing_spacing(params, 1), 0.9975, 1e-4);

	// a steeper potential reaches less far, so the spacing approaches the equilibrium distance
	simulation_parameters steep;
	steep.steepness = 8.0;
	EXPECT_NEAR(close_packing_spacing(steep, 3), 1.0, 1e-4);
	EXPECT_LT(close_packing_spacing(steep, 3), 1.0);
}

TEST(ClosePackingSpacingTest, APackingThatCollapsesIsRefused)
{
	// below a steepness of about 1.7 in space the attraction of the distant elements wins
	simulation_parameters soft;
	soft.steepness = 1.5;
	EXPECT_THROW(close_packing_spacing(soft, 3), std::invalid_argument);
	EXPECT_THROW(largest_stable_timestep(cell_type {}, soft, 3), std::invalid_argument);

	// in the plane, with fewer neighbours, the packing still holds at that steepness
	EXPECT_NO_THROW(close_packing_spacing(soft, 2));

	// a shorter cutoff leaves less to pull: the same steepness holds in space too
	soft.cutoff_factor = 1.5;
	EXPECT_NO_THROW(close_packing_spacing(soft, 3));

	environment_builder builder = builder_with_domain();
	builder.set_time_step(1e-6);
	simulation_parameters collapsing;
	collapsing.steepness = 1.5;
	builder.set_parameters(collapsing);
	EXPECT_THROW(builder.build(), std::invalid_argument);
}

TEST(StableTimestepTest, AtLargeSteepnessIsThreeQuartersOfTheLimitAtTheEquilibriumDistance)
{
	simulation_parameters params;
	params.steepness = 8.0;
	const cell_type type; // well depth 1, equilibrium distance 1, drag 1

	// pair stiffness at the equilibrium distance 8 * 1 * 8^2 / 1^2 = 512
	EXPECT_NEAR(largest_stable_timestep(type, params, 1), 0.75 / (2.0 * 512.0), 0.01 * 0.75 / (2.0 * 512.0));
	EXPECT_NEAR(largest_stable_timestep(type, params, 2), 0.75 / (3.0 * 512.0), 0.01 * 0.75 / (3.0 * 512.0));
	EXPECT_NEAR(largest_stable_timestep(type, params, 3), 0.75 / (4.0 * 512.0), 0.01 * 0.75 / (4.0 * 512.0));
}

TEST(StableTimestepTest, ScalesWithDragOverWellDepthAndTheSquareOfTheSize)
{
	const simulation_parameters params;
	cell_type type;

	// twice the drag allows twice the step; four times the well depth a quarter; twice the size four times
	const real_t reference = largest_stable_timestep(type, params, 3);
	type.drag_coefficient = 2.0;
	EXPECT_DOUBLE_EQ(largest_stable_timestep(type, params, 3), 2.0 * reference);
	type.drag_coefficient = 1.0;
	type.intra_well_depth = 4.0;
	EXPECT_DOUBLE_EQ(largest_stable_timestep(type, params, 3), 0.25 * reference);
	type.intra_well_depth = 1.0;
	type.equilibrium_distance = 2.0;
	EXPECT_DOUBLE_EQ(largest_stable_timestep(type, params, 3), 4.0 * reference);
}

TEST(StableTimestepTest, TheDeeperOfTheTwoWellsCounts)
{
	const simulation_parameters params;
	cell_type type;
	const real_t reference = largest_stable_timestep(type, params, 3);

	type.inter_well_depth = 0.9; // still shallower than the intra-cellular well
	EXPECT_DOUBLE_EQ(largest_stable_timestep(type, params, 3), reference);

	type.inter_well_depth = 2.0;
	EXPECT_DOUBLE_EQ(largest_stable_timestep(type, params, 3), 0.5 * reference);
}

namespace {
class StableTimestepDimsTest : public ::testing::TestWithParam<index_t>
{};
} // namespace

INSTANTIATE_TEST_SUITE_P(Dimensions, StableTimestepDimsTest, ::testing::Values(2, 3));

TEST_P(StableTimestepDimsTest, CellComesToRestBelowTheLimitAndNeverSettlesAboveIt)
{
	const index_t dims = GetParam();
	const real_t limit = largest_stable_timestep(cell_type {}, simulation_parameters {}, dims);
	const index_t elements = dims == 2 ? 61 : 87; // four rings of a disc, five shells of a ball

	// below the limit, up to the limit itself, the cell relaxes a little and comes to rest
	for (const real_t fraction : { 0.5, 1.0 })
	{
		const relaxation stable = relax_one_cell(dims, elements, fraction * limit);
		EXPECT_LT(stable.reach_at_end, 1.1 * stable.reach_at_start) << fraction;
		EXPECT_GT(stable.reach_at_end, 0.7 * stable.reach_at_start) << fraction;
		EXPECT_LT(stable.last_step, at_rest) << fraction;
	}

	// Well above it the fastest mode of the packing flips sign every step and grows until the
	// nonlinearity of the potential caps it: the elements jitter by a good part of their size for good.
	// (In the plane the cell also spreads out; in space it mostly jitters in place.)
	const relaxation unstable = relax_one_cell(dims, elements, 2.0 * limit);
	EXPECT_GT(unstable.last_step, 10.0 * at_rest);
}

TEST(StableTimestepTest, ACellComesToRestAtTheLimitThatTheStiffnessAtTheEquilibriumDistanceWouldHaveExceeded)
{
	// The limit used to take the bond stiffness at the equilibrium distance, 8 * 1 * 2^2 / 1^2 = 32, and
	// gave 1 / (4 * 32) in space. A relaxed ball sits closer than that, where its bonds are stiffer, and
	// never came to rest at that step.
	const real_t limit = largest_stable_timestep(cell_type {}, simulation_parameters {}, 3);
	const real_t limit_at_equilibrium_distance = 1.0 / (4.0 * 32.0);

	EXPECT_LT(relax_one_cell(3, 87, limit).last_step, at_rest);
	EXPECT_GT(relax_one_cell(3, 87, limit_at_equilibrium_distance).last_step, 10.0 * at_rest);
}

TEST(EnvironmentBuilderTest, BuildsAnEnvironmentThatIsReadyToRun)
{
	environment_builder builder = builder_with_domain();
	builder.set_time_step(0.001);
	simulation_parameters params;
	params.thermal_energy = 0.02;
	params.random_seed = 5;
	builder.set_parameters(params);
	builder.set_domain_walls(true);

	cell_type large;
	large.name = "large";
	large.equilibrium_distance = 2.0;
	large.elements_per_cell = 13;
	EXPECT_EQ(builder.add_cell_type(cell_type {}), index_t { 0 });
	EXPECT_EQ(builder.add_cell_type(large), index_t { 1 });

	auto env = builder.build();

	ASSERT_NE(env, nullptr);
	EXPECT_DOUBLE_EQ(env->mechanics_timestep, 0.001);
	EXPECT_EQ(env->mesh.dims, index_t { 3 });
	EXPECT_EQ(env->mesh.bounding_box_maxs[0], 50);
	EXPECT_TRUE(env->params.domain_walls);
	EXPECT_DOUBLE_EQ(env->params.thermal_energy, 0.02);
	ASSERT_EQ(env->cell_types.size(), 2U);
	EXPECT_EQ(env->cell_types[1].name, "large");
	ASSERT_NE(env->solver, nullptr);
	EXPECT_EQ(env->serializer, nullptr);

	const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
	env->create_cell_of_type(1, centre);
	EXPECT_NO_THROW(env->run_single_timestep());
	EXPECT_EQ(env->cells->get_agent_at(0)->agent_count(), index_t { 13 });
}

TEST(EnvironmentBuilderTest, WithoutCellTypesTheEnvironmentHasTheDefaultOne)
{
	environment_builder builder = builder_with_domain();
	builder.set_time_step(0.001);

	auto env = builder.build();

	ASSERT_EQ(env->cell_types.size(), 1U);
	EXPECT_DOUBLE_EQ(env->cell_types[0].equilibrium_distance, 1.0);
}

TEST(EnvironmentBuilderTest, RefusesToBuildWithoutDomainOrTimestep)
{
	environment_builder no_domain;
	no_domain.set_time_step(0.001);
	EXPECT_THROW(no_domain.build(), std::invalid_argument);

	environment_builder no_timestep = builder_with_domain();
	EXPECT_THROW(no_timestep.build(), std::invalid_argument);
}

TEST(EnvironmentBuilderTest, RefusesATimestepBeyondTheStabilityLimitAndSaysWhichTypeAndHowLarge)
{
	// the default type allows 0.0031 in three dimensions
	const simulation_parameters params;
	ASSERT_GT(largest_stable_timestep(cell_type {}, params, 3), 0.003);
	environment_builder fine = builder_with_domain();
	fine.set_time_step(0.003);
	EXPECT_NO_THROW(fine.build());

	environment_builder builder = builder_with_domain();
	builder.set_time_step(0.003);
	builder.add_cell_type(cell_type {});
	cell_type stiff;
	stiff.name = "stiff";
	stiff.intra_well_depth = 4.0; // allows a quarter of that
	builder.add_cell_type(stiff);

	try
	{
		builder.build();
		FAIL() << "the timestep should have been refused";
	}
	catch (const std::invalid_argument& e)
	{
		const std::string message = e.what();
		std::ostringstream limit;
		limit << largest_stable_timestep(stiff, params, 3);
		EXPECT_NE(message.find("stiff"), std::string::npos) << message;
		EXPECT_NE(message.find(limit.str()), std::string::npos) << message;
	}

	// a step refused in space is fine on a line, where an element has two neighbours instead of twelve
	environment_builder space = builder_with_domain(3);
	space.set_time_step(0.008);
	EXPECT_THROW(space.build(), std::invalid_argument);
	environment_builder line = builder_with_domain(1);
	line.set_time_step(0.008);
	EXPECT_NO_THROW(line.build());
}

TEST(EnvironmentBuilderTest, RefusesInvalidCellTypesAndUnknownSolvers)
{
	environment_builder broken = builder_with_domain();
	broken.set_time_step(0.001);
	cell_type no_drag;
	no_drag.drag_coefficient = 0.0;
	broken.add_cell_type(no_drag);
	EXPECT_THROW(broken.build(), std::invalid_argument);

	environment_builder unknown = builder_with_domain();
	unknown.set_time_step(0.001);
	unknown.set_solver("no_such_solver");
	EXPECT_THROW(unknown.build(), std::invalid_argument);
}

TEST(EnvironmentBuilderTest, VtkOutputIsWrittenWhereAsked)
{
	const std::filesystem::path folder = std::filesystem::temp_directory_path() / "physicore_sem_builder_vtk";
	std::filesystem::remove_all(folder);

	environment_builder builder = builder_with_domain();
	builder.set_time_step(0.001);
	builder.set_vtk_output(folder.string());
	auto env = builder.build();
	const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
	env->create_cell(centre, 5);

	ASSERT_NE(env->serializer, nullptr);
	env->serialize_state(0.0);
	EXPECT_TRUE(std::filesystem::exists(folder / "micromechanics_agents.pvd"));

	std::filesystem::remove_all(folder);
}

} // namespace physicore::mechanics::micromechanics::tests
