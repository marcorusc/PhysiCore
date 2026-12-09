#include <array>
#include <cmath>
#include <random>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <micromechanics/element_size.h>

#include "openmp_solver.h"
#include "pressure_solver.h"
#include "test_helpers.h"

// Elements larger than the v0 of their type (element_size.h) in the solver
namespace physicore::mechanics::micromechanics::kernels::openmp_solver::tests {

namespace {
// Gives an element the size 1 + increments / growth_granularity
void set_increments(environment& env, index_t agent, index_t increments)
{
	env.agents->get_agent_at(agent)->size_increments() = increments;
}

// The interaction of two elements as element_size.h describes it, written out independently of the solver
pair_interaction interaction_of(environment& env, index_t i, index_t j)
{
	const interaction_table table(env.cell_types, env.params);
	auto* a = env.agents->get_agent_at(i);
	auto* b = env.agents->get_agent_at(j);
	const index_t type_a = a->cell_index() == no_cell ? 0 : env.cells->get_agent_at(a->cell_index())->type_index();
	const index_t type_b = b->cell_index() == no_cell ? 0 : env.cells->get_agent_at(b->cell_index())->type_index();
	const bool same_cell = a->cell_index() == b->cell_index() && a->cell_index() != no_cell;

	const real_t size_a = element_size(a->size_increments(), env.params.growth_granularity);
	const real_t size_b = element_size(b->size_increments(), env.params.growth_granularity);
	const auto dims = static_cast<real_t>(env.mesh.dims);
	const real_t r_a = env.cell_types[type_a].equilibrium_distance * std::pow(size_a, 1.0 / dims);
	const real_t r_b = env.cell_types[type_b].equilibrium_distance * std::pow(size_b, 1.0 / dims);

	pair_interaction interaction = same_cell ? table.intra(type_a) : table.inter(type_a, type_b);
	interaction.potential.equilibrium_distance = 0.5 * (r_a + r_b);
	interaction.potential.cutoff_distance = env.params.cutoff_factor * interaction.potential.equilibrium_distance;
	interaction.potential.well_depth *= std::sqrt(size_a * size_b);
	return interaction;
}

real_t sized_energy(environment& env)
{
	real_t energy = 0.0;
	for (index_t i = 0; i < env.agents->size(); ++i)
	{
		for (index_t j = i + 1; j < env.agents->size(); ++j)
		{
			energy += potential_energy(interaction_of(env, i, j), squared_distance(env, i, j));
		}
	}
	return energy;
}

// Two cells of two types, 12 elements each with random sizes, scattered so that many pairs interact
void add_mixed_sizes(environment& env, unsigned seed)
{
	cell_type other = large_type();
	other.equilibrium_distance = 1.4;
	other.inter_well_depth = 0.3;
	other.adhesion_affinities = { 0.6 };
	const index_t other_index = env.add_cell_type(other);
	env.create_cell();
	env.create_cell(other_index);

	std::mt19937 generator(seed);
	std::uniform_real_distribution<real_t> coordinate(-1.6, 1.6);
	std::uniform_int_distribution<index_t> increments(0, env.params.growth_granularity);
	for (index_t n = 0; n < 24; ++n)
	{
		add_agent(env, n % 2, { coordinate(generator), coordinate(generator), coordinate(generator) });
		set_increments(env, n, increments(generator));
	}
}
} // namespace

namespace {
class SizedPairInSolverTest : public ::testing::TestWithParam<std::tuple<index_t, index_t, index_t>>
{};
} // namespace

INSTANTIATE_TEST_SUITE_P(DimensionsAndIncrements, SizedPairInSolverTest,
						 ::testing::Combine(::testing::Values(2, 3), ::testing::Values(0, 8, 16),
											::testing::Values(16)));

TEST_P(SizedPairInSolverTest, PairOfSizesRelaxesToTheContactOfTheirSpheres)
{
	const auto [dims, increments_i, increments_j] = GetParam();
	environment env = make_environment(dims, 0.002);
	env.create_cell();
	env.create_agent(0);
	env.create_agent(0)->position()[0] = 1.7;
	set_increments(env, 0, increments_i);
	set_increments(env, 1, increments_j);

	openmp_solver solver;
	solver.initialize(env);
	solver.solve(env, 5000);

	const real_t power = 1.0 / static_cast<real_t>(dims);
	const real_t contact =
		0.5 * (std::pow(element_size(increments_i, 16), power) + std::pow(element_size(increments_j, 16), power));
	EXPECT_NEAR(std::sqrt(squared_distance(env, 0, 1)), contact, 1e-9);
}

TEST(ElementSizeSolverTest, ForceIsMinusTheGradientOfTheEnergyOfTheSizedPairs)
{
	environment env = make_environment(3, 0.001);
	add_mixed_sizes(env, 7);
	const std::vector<real_t> forces = forces_of(env);

	const real_t h = 1e-6;
	for (index_t i = 0; i < env.agents->size(); ++i)
	{
		for (std::size_t d = 0; d < 3; ++d)
		{
			real_t& x = env.agents->get_agent_at(i)->position()[d];
			const real_t start = x;
			x = start + h;
			const real_t above = sized_energy(env);
			x = start - h;
			const real_t below = sized_energy(env);
			x = start;

			const real_t expected = -(above - below) / (2.0 * h);
			EXPECT_NEAR(forces[i * 3 + d], expected, 1e-5 * (1.0 + std::abs(expected))) << i << " " << d;
		}
	}
}

TEST(ElementSizeSolverTest, GridFindsPairsOfLargeElementsBeyondTheReachOfTheTypes)
{
	// Two elements of size 2 reach 2.5 * 2^(1/3) = 3.15, further than the cutoff 2.5 of their type. The
	// grid must be built for that reach, or it misses the pair at 2.8 below: with bins 2.5 wide the two
	// would lie two bins apart.
	environment env = make_environment(3, 0.001);
	env.create_cell();
	add_agent(env, 0, { 0.0, 0.0, 0.0 });
	add_agent(env, 0, { 2.4, 0.0, 0.0 });
	add_agent(env, 0, { 5.2, 0.0, 0.0 });
	add_agent(env, 0, { 30.0, 0.0, 0.0 });
	set_increments(env, 1, 16);
	set_increments(env, 2, 16);

	force_solver grid;
	grid.compute(env);
	force_solver brute;
	brute.compute_brute_force(env);

	ASSERT_LT(brute.forces()[6], 0.0); // x of the third element: the large pair attracts
	for (std::size_t k = 0; k < brute.forces().size(); ++k)
	{
		EXPECT_NEAR(grid.forces()[k], brute.forces()[k], 1e-12) << k;
	}
}

TEST(ElementSizeSolverTest, GridAndBruteForceAgreeOnForcesAndPressuresOfMixedSizes)
{
	environment env = make_environment(3, 0.001);
	add_mixed_sizes(env, 11);
	cell_solver cells;
	cells.update(env);

	force_solver grid;
	grid.compute(env);
	force_solver brute;
	brute.compute_brute_force(env);
	for (std::size_t k = 0; k < brute.forces().size(); ++k)
	{
		EXPECT_NEAR(grid.forces()[k], brute.forces()[k], 1e-10) << k;
	}

	pressure_solver pressures;
	pressures.update(env);
	const real_t first = env.cells->get_agent_at(0)->pressure();
	const real_t second = env.cells->get_agent_at(1)->pressure();
	pressures.update_brute_force(env);
	EXPECT_NE(first, 0.0);
	EXPECT_NEAR(env.cells->get_agent_at(0)->pressure(), first, 1e-10 * std::abs(first));
	EXPECT_NEAR(env.cells->get_agent_at(1)->pressure(), second, 1e-10 * std::abs(second));
}

TEST(ElementSizeSolverTest, WallPushesALargeElementFromFurtherAway)
{
	// 0.6 from the wall: beyond the radius 0.5 of an element of size 1, within the radius 0.63 of one
	// of size 2 in three dimensions
	environment env({ 3, { -10, -10, -10 }, { 10, 10, 10 }, { 1, 1, 1 } }, 0.001);
	env.params.domain_walls = true;
	env.create_cell();
	env.create_cell();
	add_agent(env, 0, { -9.4, 0.0, 0.0 });
	add_agent(env, 1, { -9.4, 5.0, 0.0 });
	set_increments(env, 1, 16);

	const std::vector<real_t> forces = forces_of(env);
	EXPECT_EQ(forces[0], 0.0);
	EXPECT_GT(forces[3], 0.0);
}

// ------------------------------------------------------------------------------------- drag and noise

TEST(ElementSizeSolverTest, ElementIsDraggedInProportionToItsVolume)
{
	environment env = make_environment(3, 0.01);
	env.cell_types[0].drag_coefficient = 2.0;
	env.create_cell();
	auto* small = add_agent(env, 0, { 0.0, 0.0, 0.0 });
	auto* large = add_agent(env, 0, { 0.8, 0.0, 0.0 });
	large->size_increments() = 16;

	const std::vector<real_t> forces = forces_of(env);
	ASSERT_GT(forces[3], 0.0);

	openmp_solver solver;
	solver.initialize(env);
	solver.solve(env, 1);

	// velocity = F / (eta s): the pair forces are equal and opposite, so the large element moves half as fast
	EXPECT_DOUBLE_EQ(small->velocity()[0], forces[0] / 2.0);
	EXPECT_DOUBLE_EQ(large->velocity()[0], forces[3] / (2.0 * 2.0));
	EXPECT_DOUBLE_EQ(large->velocity()[0], -0.5 * small->velocity()[0]);
	EXPECT_DOUBLE_EQ(large->position()[0], 0.8 + 0.01 * forces[3] / 4.0);
}

TEST(ElementSizeSolverTest, ElementDiffusesInverselyToItsVolume)
{
	// Free elements, half of them of size 2: D = kT / (eta s) (Einstein relation), so the mean squared
	// displacement 2 * dims * D * t of the large ones is half that of the small ones.
	const index_t elements = 4000;
	const real_t thermal_energy = 0.16;
	const real_t timestep = 0.01;
	const index_t steps = 100;

	environment env = make_environment(3, timestep);
	env.params.thermal_energy = thermal_energy;
	env.cell_types[0].inter_well_depth = 0.0;
	for (index_t i = 0; i < elements; ++i)
	{
		auto* element = env.agents->create();
		element->position()[0] = 10.0 * static_cast<real_t>(i);
		element->size_increments() = i % 2 == 0 ? 0 : 16;
	}

	openmp_solver solver;
	solver.solve(env, steps);

	// elements of each size
	const real_t per_size = 0.5 * static_cast<real_t>(elements);
	std::array<real_t, 2> mean_squared_displacement {};
	for (index_t i = 0; i < elements; ++i)
	{
		const auto position = env.agents->get_agent_at(i)->position();
		const real_t dx = position[0] - 10.0 * static_cast<real_t>(i);
		mean_squared_displacement.at(i % 2) +=
			(dx * dx + position[1] * position[1] + position[2] * position[2]) / per_size;
	}

	const real_t of_size_one = 2.0 * 3.0 * thermal_energy * timestep * static_cast<real_t>(steps);
	EXPECT_NEAR(mean_squared_displacement[0], of_size_one, 0.1 * of_size_one);
	EXPECT_NEAR(mean_squared_displacement[1], 0.5 * of_size_one, 0.1 * 0.5 * of_size_one);
}

// -------------------------------------------------------------------------------------- cell centre

TEST(ElementSizeSolverTest, CellSitsAtTheCentreOfMassOfItsVolume)
{
	// one element of size 1 at 0 and one of size 2 at 3: the centre is two thirds of the way to the larger
	environment env = make_environment(3, 0.001);
	auto* cell = env.create_cell();
	add_agent(env, 0, { 0.0, 1.0, 0.0 });
	add_agent(env, 0, { 3.0, 1.0, 0.0 })->size_increments() = 16;
	env.agents->get_agent_at(0)->velocity()[0] = 3.0;

	cell_solver cells;
	cells.update(env);

	EXPECT_DOUBLE_EQ(cell->position()[0], 2.0);
	EXPECT_DOUBLE_EQ(cell->position()[1], 1.0);
	// the velocity of that centre
	EXPECT_DOUBLE_EQ(cell->velocity()[0], 1.0);
}

TEST(ElementSizeSolverTest, LongestAxisWeighsElementsByTheirVolume)
{
	// Two elements on the x axis and two a little further out on the y axis. Of equal size, the cell is
	// longest along y; if those on x have twice the volume, it is longest along x.
	for (const index_t increments : { 0, 16 })
	{
		environment env = make_environment(3, 0.001);
		env.create_cell();
		add_agent(env, 0, { -1.0, 0.0, 0.0 })->size_increments() = increments;
		add_agent(env, 0, { 1.0, 0.0, 0.0 })->size_increments() = increments;
		add_agent(env, 0, { 0.0, -1.2, 0.0 });
		add_agent(env, 0, { 0.0, 1.2, 0.0 });

		const std::vector<real_t> axis = env.longest_axis(0);
		EXPECT_NEAR(std::abs(axis[increments == 0 ? 1 : 0]), 1.0, 1e-9) << increments;
	}
}

} // namespace physicore::mechanics::micromechanics::kernels::openmp_solver::tests
