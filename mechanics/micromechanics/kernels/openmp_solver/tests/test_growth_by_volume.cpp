#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <micromechanics/element_size.h>
#include <micromechanics/environment_builder.h>

#ifdef _OPENMP
	#include <omp.h>
#endif

#include "openmp_solver.h"
#include "parallel_threshold.h"
#include "test_helpers.h"

// Growth by volume with the solver: the split and its ramp in motion, and whole cells that double. The
// prototype of this growth (a numpy model of the same potential) found that at the steepness 4 only
// splits whose daughters push apart gradually keep a growing cell in one piece; the cell tests here are
// that result as regression tests.

namespace physicore::mechanics::micromechanics::kernels::openmp_solver::tests {

namespace {
// The given fraction of the largest stable timestep of the default cell type in three dimensions
real_t timestep_at(real_t steepness, real_t fraction)
{
	simulation_parameters params;
	params.steepness = steepness;
	return fraction * largest_stable_timestep(cell_type {}, params, 3);
}

real_t length_of(const std::vector<real_t>& a, const std::vector<real_t>& b, index_t i, index_t dims)
{
	real_t squared = 0.0;
	for (index_t d = 0; d < dims; ++d)
	{
		squared += std::pow(a[i * dims + d] - b[i * dims + d], 2);
	}
	return std::sqrt(squared);
}

// Runs the solver one step at a time and returns the largest distance any sub-agent moved in one step.
// Before every step the cell at cell_index, if any, grows by volume_per_step.
real_t largest_step(environment& env, openmp_solver& solver, index_t steps, index_t cell_index = no_cell,
					real_t volume_per_step = 0.0)
{
	const index_t dims = env.mesh.dims;
	real_t largest = 0.0;
	for (index_t n = 0; n < steps; ++n)
	{
		if (cell_index != no_cell)
		{
			env.grow_cell(cell_index, volume_per_step);
		}
		const std::vector<real_t> before = positions_of(env);
		solver.solve(env, 1);
		const std::vector<real_t> after = positions_of(env);
		for (index_t i = 0; i < env.agents->size(); ++i)
		{
			largest = std::max(largest, length_of(before, after, i, dims));
		}
	}
	return largest;
}

real_t size_of(environment& env, index_t i)
{
	return element_size(env.agents->get_agent_at(i)->size_increments(), env.params.growth_granularity);
}

// Radius of gyration of a cell, every sub-agent weighted by its volume
real_t gyration_radius(environment& env, index_t cell_index)
{
	std::array<real_t, 3> centre {};
	real_t total = 0.0;
	for (index_t i = 0; i < env.agents->size(); ++i)
	{
		auto* element = env.agents->get_agent_at(i);
		if (element->cell_index() != cell_index)
			continue;
		for (std::size_t d = 0; d < 3; ++d)
		{
			centre.at(d) += size_of(env, i) * element->position()[d];
		}
		total += size_of(env, i);
	}
	for (real_t& x : centre)
	{
		x /= total;
	}

	real_t squared = 0.0;
	for (index_t i = 0; i < env.agents->size(); ++i)
	{
		auto* element = env.agents->get_agent_at(i);
		if (element->cell_index() != cell_index)
			continue;
		for (std::size_t d = 0; d < 3; ++d)
		{
			squared += size_of(env, i) * std::pow(element->position()[d] - centre.at(d), 2);
		}
	}
	return std::sqrt(squared / total);
}

// Largest distance from any sub-agent to the nearest sub-agent of its own cell: about one equilibrium
// distance in a compact cell, much more for a sub-agent that was thrown out of it
real_t loneliest_in_own_cell(environment& env)
{
	real_t result = 0.0;
	for (index_t i = 0; i < env.agents->size(); ++i)
	{
		real_t nearest = std::numeric_limits<real_t>::max();
		for (index_t j = 0; j < env.agents->size(); ++j)
		{
			if (i != j && env.agents->get_agent_at(j)->cell_index() == env.agents->get_agent_at(i)->cell_index())
			{
				nearest = std::min(nearest, squared_distance(env, i, j));
			}
		}
		result = std::max(result, std::sqrt(nearest));
	}
	return result;
}

real_t total_size(environment& env, index_t cell_index)
{
	real_t total = 0.0;
	for (index_t i = 0; i < env.agents->size(); ++i)
	{
		if (env.agents->get_agent_at(i)->cell_index() == cell_index)
		{
			total += size_of(env, i);
		}
	}
	return total;
}

// A cell of one sub-agent at the origin that the next increment splits
void add_cell_about_to_split(environment& env)
{
	env.create_cell();
	env.create_agent(env.cells->size() - 1)->size_increments() = env.params.growth_granularity - 1;
}
} // namespace

// ----------------------------------------------------------------------------------------- volume

TEST(CellVolumeTest, SolverRecomputesTheVolumeFromTheSizes)
{
	environment env = make_environment(3, 0.001);
	const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
	env.create_cell(centre, 10);
	for (index_t i = 0; i < env.agents->size(); ++i)
	{
		env.agents->get_agent_at(i)->size_increments() = i;
	}

	openmp_solver solver;
	solver.initialize(env);
	solver.solve(env, 1);

	// 10 sub-agents with 0 + 1 + ... + 9 = 45 increments of 1/16
	const real_t v0 = element_volume(3, env.cell_types[0].equilibrium_distance);
	EXPECT_NEAR(env.cells->get_agent_at(0)->volume(), (10.0 + 45.0 / 16.0) * v0, 1e-12);
}

// ------------------------------------------------------------------------------------------- the ramp

namespace {
class SplitPairTest : public ::testing::TestWithParam<index_t>
{};
} // namespace

INSTANTIATE_TEST_SUITE_P(Dimensions, SplitPairTest, ::testing::Values(2, 3));

TEST_P(SplitPairTest, DaughtersPushApartAtThePaceOfTheRampAndEndAtTheEquilibriumDistance)
{
	const index_t dims = GetParam();
	const real_t timestep = 0.005;
	environment env = make_environment(dims, timestep);
	add_cell_about_to_split(env);
	env.grow_cell(0, 1.0 / 16.0);
	ASSERT_EQ(env.agents->size(), 2U);

	openmp_solver solver;
	solver.initialize(env);

	// The pair follows its equilibrium distance p r_eq with a lag: it trails behind and never overshoots.
	// No daughter moves faster than half the speed at which p r_eq grows.
	const real_t duration = split_ramp_duration(env.cell_types[0], env.params);
	const real_t start = split_start_fraction(dims);
	const real_t ramp_step = 0.5 * (1.0 - start) * timestep / duration;
	real_t largest = 0.0;
	for (index_t n = 0; n < static_cast<index_t>(std::ceil(duration / timestep)); ++n)
	{
		const std::vector<real_t> before = positions_of(env);
		solver.solve(env, 1);
		const std::vector<real_t> after = positions_of(env);
		largest = std::max({ largest, length_of(before, after, 0, dims), length_of(before, after, 1, dims) });

		const real_t time_left = env.agents->get_agent_at(0)->split_ramp_time();
		const real_t distance = std::sqrt(squared_distance(env, 0, 1));
		EXPECT_GE(distance, start - 1e-12);
		EXPECT_LE(distance, split_ramp_fraction(time_left, duration, dims) + 1e-12) << n;
	}
	EXPECT_LE(largest, ramp_step * (1.0 + 1e-9));
	EXPECT_EQ(env.agents->get_agent_at(0)->split_partner(), no_agent);

	solver.solve(env, 400);
	EXPECT_NEAR(std::sqrt(squared_distance(env, 0, 1)), 1.0, 1e-9);
	// action equals reaction: the centre of mass has not moved
	for (index_t d = 0; d < dims; ++d)
	{
		EXPECT_NEAR(env.agents->get_agent_at(0)->position()[d] + env.agents->get_agent_at(1)->position()[d], 0.0,
					1e-12);
	}
}

TEST(SplitRampClockTest, RampEndsAfterItsDurationRoundedUpToWholeSteps)
{
	// duration 5 / 32 = 0.15625 with steps of 0.01: the pair is an ordinary pair after 16 steps
	environment env = make_environment(3, 0.01);
	add_cell_about_to_split(env);
	env.grow_cell(0, 1.0 / 16.0);
	ASSERT_DOUBLE_EQ(split_ramp_duration(env.cell_types[0], env.params), 0.15625);

	openmp_solver solver;
	solver.initialize(env);
	solver.solve(env, 15);
	EXPECT_EQ(env.agents->get_agent_at(0)->split_partner(), index_t { 1 });
	EXPECT_NEAR(env.agents->get_agent_at(0)->split_ramp_time(), 0.15625 - 0.15, 1e-12);
	solver.solve(env, 1);
	EXPECT_EQ(env.agents->get_agent_at(0)->split_partner(), no_agent);
	EXPECT_EQ(env.agents->get_agent_at(1)->split_partner(), no_agent);
	EXPECT_EQ(env.agents->get_agent_at(1)->split_ramp_time(), 0.0);
}

TEST(SplitRampDivisionTest, RampSurvivesWhenTheDaughtersEndUpInDifferentCells)
{
	const real_t timestep = 0.005;
	environment env = make_environment(3, timestep);
	add_cell_about_to_split(env);
	env.grow_cell(0, 1.0 / 16.0);

	// the cell divides between its two sub-agents straight away
	std::vector<real_t> axis(3);
	for (std::size_t d = 0; d < 3; ++d)
	{
		axis[d] = env.agents->get_agent_at(1)->position()[d] - env.agents->get_agent_at(0)->position()[d];
	}
	env.divide_cell(0, axis);
	ASSERT_NE(env.agents->get_agent_at(0)->cell_index(), env.agents->get_agent_at(1)->cell_index());
	EXPECT_EQ(env.agents->get_agent_at(0)->split_partner(), index_t { 1 });

	openmp_solver solver;
	solver.initialize(env);

	// the inter-cellular bond is ramped as the intra-cellular one was: the two new cells push apart at the
	// pace of the ramp, never in one step
	const real_t duration = split_ramp_duration(env.cell_types[0], env.params);
	const real_t ramp_step = 0.5 * (1.0 - split_start_fraction(3)) * timestep / duration;
	const real_t largest = largest_step(env, solver, static_cast<index_t>(std::ceil(duration / timestep)));
	EXPECT_LE(largest, ramp_step * (1.0 + 1e-9));

	solver.solve(env, 800);
	EXPECT_NEAR(std::sqrt(squared_distance(env, 0, 1)), 1.0, 1e-6);
}

namespace {
class WaitingSplitTest : public ::testing::TestWithParam<real_t>
{};
} // namespace

INSTANTIATE_TEST_SUITE_P(Steepness, WaitingSplitTest, ::testing::Values(2.0, 4.0));

TEST_P(WaitingSplitTest, DaughterDueToSplitDuringItsRampWaitsAndMovesNothingFar)
{
	// A cell of one sub-agent inside a ball of another cell splits. Halfway through the ramp, when the pair
	// is still far inside its equilibrium distance, a daughter is due to split again. Splitting then would
	// end the ramp, and at the steepness 4 the next step would move sub-agents by about one equilibrium
	// distance. The daughter waits for the end of the ramp instead.
	const real_t steepness = GetParam();
	environment env = make_environment(3, timestep_at(steepness, 0.2));
	env.params.steepness = steepness;
	const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
	env.create_cell(centre, 65);
	// the first sub-agent is the one in the middle; another cell takes its place
	const std::vector<real_t> middle(env.agents->get_agent_at(0)->position().begin(),
									 env.agents->get_agent_at(0)->position().end());
	env.remove_agent(0);
	add_cell_about_to_split(env);
	std::ranges::copy(middle, env.agents->get_agent_at(env.agents->size() - 1)->position().begin());

	openmp_solver solver;
	solver.initialize(env);
	solver.solve(env, static_cast<index_t>(1.0 / env.mechanics_timestep));

	env.grow_cell(1, 1.0 / 16.0);
	const real_t duration = split_ramp_duration(env.cell_types[0], env.params);
	const auto half_ramp = static_cast<index_t>(0.5 * duration / env.mechanics_timestep);
	ASSERT_GT(half_ramp, index_t { 30 });

	// In the first half of the ramp the daughters grow by 30 increments, one per step. A daughter that has
	// 15 waits, so both end with 15.
	const real_t largest_growing = largest_step(env, solver, 30, 1, 1.0 / 16.0);
	const real_t largest_rest = largest_step(env, solver, half_ramp - 30);
	ASSERT_EQ(env.cells->get_agent_at(1)->agent_count(), index_t { 2 });
	ASSERT_EQ(total_size(env, 1), 2.0 * (1.0 + 15.0 / 16.0));

	// one more increment has to wait for the end of the ramp
	env.grow_cell(1, 1.0 / 16.0);
	EXPECT_EQ(env.cells->get_agent_at(1)->agent_count(), index_t { 2 });

	// the pending increment is handed out by the first call after the ramp has ended
	const real_t largest_after = largest_step(env, solver, 4 * half_ramp, 1, 0.0);
	EXPECT_EQ(env.cells->get_agent_at(1)->agent_count(), index_t { 3 });
	EXPECT_EQ(total_size(env, 1), 2.0 * (1.0 + 15.0 / 16.0) + 1.0 / 16.0);
	EXPECT_LT(largest_growing, 0.05);
	EXPECT_LT(largest_rest, 0.05);
	EXPECT_LT(largest_after, 0.05);
}

// -------------------------------------------------------------------------------- cells that double

namespace {
class DoublingTest : public ::testing::TestWithParam<real_t>
{};
} // namespace

INSTANTIATE_TEST_SUITE_P(Steepness, DoublingTest, ::testing::Values(2.0, 4.0));

TEST_P(DoublingTest, BallDoublesIntoACompactBallWithoutThrowingAnythingOut)
{
	// 64 sub-agents grow to twice their volume over 2 time units, at half the stability limit. The
	// prototype found, at the steepness 4, a radius of gyration of 1.28 - 1.30 times that of the start
	// (a relaxed ball of twice the elements: 1.265) and nothing thrown out. Measured here: 1.267 at the
	// steepness 4 and 1.253 at 2, largest step 0.017 and 0.026 equilibrium distances. Placed at their final
	// distance at once (split_duration 0), daughters at the steepness 4 throw elements out.
	const real_t steepness = GetParam();
	environment env = make_environment(3, timestep_at(steepness, 0.5));
	env.params.steepness = steepness;
	const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
	env.create_cell(centre, 64);

	openmp_solver solver;
	solver.initialize(env);
	solver.solve(env, static_cast<index_t>(2.0 / env.mechanics_timestep));
	const real_t before = gyration_radius(env, 0);

	const auto steps = static_cast<index_t>(2.0 / env.mechanics_timestep);
	const real_t largest = largest_step(env, solver, steps, 0, 64.0 / static_cast<real_t>(steps));
	env.grow_cell(0, 128.0 - total_size(env, 0)); // the rounding of 64 / steps
	solver.solve(env, static_cast<index_t>(1.0 / env.mechanics_timestep));

	EXPECT_EQ(total_size(env, 0), 128.0);
	const real_t ratio = gyration_radius(env, 0) / before;
	EXPECT_GT(ratio, 1.2);
	EXPECT_LT(ratio, 1.32);
	EXPECT_LT(loneliest_in_own_cell(env), 1.3);
	EXPECT_LT(largest, 0.05);
}

TEST_P(DoublingTest, CellDoublesAmongSixNeighboursWithoutLosingAnElement)
{
	// A cell of 64 sub-agents with a cell of 32 on each side along the axes, the seven at rest and in
	// contact (centres 5 apart). The growing cell pushes the neighbours aside; no sub-agent crosses
	// into another cell or is thrown out.
	const real_t steepness = GetParam();
	environment env = make_environment(3, timestep_at(steepness, 0.5));
	env.params.steepness = steepness;
	const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
	env.create_cell(centre, 64);
	for (std::size_t axis = 0; axis < 3; ++axis)
	{
		for (const real_t side : { -5.0, 5.0 })
		{
			std::array<real_t, 3> position = { 0.0, 0.0, 0.0 };
			position.at(axis) = side;
			env.create_cell(position, 32);
		}
	}

	openmp_solver solver;
	solver.initialize(env);
	solver.solve(env, static_cast<index_t>(2.0 / env.mechanics_timestep));
	ASSERT_LT(loneliest_in_own_cell(env), 1.3);

	const auto steps = static_cast<index_t>(2.0 / env.mechanics_timestep);
	const real_t largest = largest_step(env, solver, steps, 0, 64.0 / static_cast<real_t>(steps));
	env.grow_cell(0, 128.0 - total_size(env, 0));
	solver.solve(env, static_cast<index_t>(1.0 / env.mechanics_timestep));

	EXPECT_EQ(total_size(env, 0), 128.0);
	EXPECT_LT(loneliest_in_own_cell(env), 1.3);
	EXPECT_LT(largest, 0.05);
}

TEST(NoisyDoublingTest, BallDoublesIntoACompactBallWithThermalNoise)
{
	// kT = 0.05 u: a noise kick per step about as large as the largest step of a growth without noise
	const real_t steepness = 4.0;
	environment env = make_environment(3, timestep_at(steepness, 0.5));
	env.params.steepness = steepness;
	env.params.thermal_energy = 0.05;
	const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
	env.create_cell(centre, 64);

	openmp_solver solver;
	solver.initialize(env);
	solver.solve(env, static_cast<index_t>(2.0 / env.mechanics_timestep));
	const real_t before = gyration_radius(env, 0);

	const auto steps = static_cast<index_t>(2.0 / env.mechanics_timestep);
	const real_t largest = largest_step(env, solver, steps, 0, 64.0 / static_cast<real_t>(steps));
	env.grow_cell(0, 128.0 - total_size(env, 0));
	solver.solve(env, static_cast<index_t>(1.0 / env.mechanics_timestep));

	EXPECT_EQ(total_size(env, 0), 128.0);
	const real_t ratio = gyration_radius(env, 0) / before;
	EXPECT_GT(ratio, 1.2);
	EXPECT_LT(ratio, 1.35);
	EXPECT_LT(loneliest_in_own_cell(env), 1.4);
	EXPECT_LT(largest, 0.1);
}

#ifdef _OPENMP
TEST(GrowthThreadsTest, GrowingNoisyCellDoesNotDependOnTheNumberOfThreads)
{
	const auto run = [](int threads) {
		omp_set_num_threads(threads);

		environment env = make_environment(3, 0.002);
		env.params.thermal_energy = 0.05;
		const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
		env.create_cell(centre, 4 * parallel_threshold);
		// sizes spread over all values, so that many sub-agents split during the run
		for (index_t i = 0; i < env.agents->size(); ++i)
		{
			env.agents->get_agent_at(i)->size_increments() = i % 16;
		}

		openmp_solver solver;
		solver.initialize(env);
		for (int n = 0; n < 20; ++n)
		{
			env.grow_cell(0, 2.0);
			solver.solve(env, 1);
		}

		std::vector<real_t> state = positions_of(env);
		for (index_t i = 0; i < env.agents->size(); ++i)
		{
			state.push_back(static_cast<real_t>(env.agents->get_agent_at(i)->size_increments()));
			state.push_back(env.agents->get_agent_at(i)->split_ramp_time());
		}
		return state;
	};

	const int original_threads = omp_get_max_threads();
	const auto single_threaded = run(1);
	const auto multi_threaded = run(4);
	omp_set_num_threads(original_threads);

	EXPECT_GT(single_threaded.size(), 4 * parallel_threshold * 5);
	EXPECT_EQ(single_threaded, multi_threaded);
}
#endif

// ------------------------------------------------------------------------------------------ timestep

TEST_P(DoublingTest, StableTimestepStillHoldsForABallOfMixedSizes)
{
	// Explicit Euler is stable while timestep * lambda < 2, with lambda the largest eigenvalue of
	// M^-1 H (M: the drags, H: the Hessian of the energy). Sizes only lower the stiffness per drag
	// (spec section 6), so the limit of the type still holds for a relaxed ball of random sizes.
	const real_t steepness = GetParam();
	environment env = make_environment(3, timestep_at(steepness, 0.5));
	env.params.steepness = steepness;
	const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
	env.create_cell(centre, 64);
	for (index_t i = 0; i < env.agents->size(); ++i)
	{
		env.agents->get_agent_at(i)->size_increments() = (7 * i + 3) % 16;
	}

	openmp_solver solver;
	solver.initialize(env);
	solver.solve(env, static_cast<index_t>(10.0 / env.mechanics_timestep));

	// symmetric form M^-1/2 H M^-1/2, with H by central differences of the forces
	const index_t n = env.agents->size() * 3;
	std::vector<real_t> matrix(n * n);
	const real_t h = 1e-6;
	for (index_t k = 0; k < n; ++k)
	{
		real_t& coordinate = env.agents->get_agent_at(k / 3)->position()[k % 3];
		coordinate += h;
		const std::vector<real_t> plus = forces_of(env);
		coordinate -= 2.0 * h;
		const std::vector<real_t> minus = forces_of(env);
		coordinate += h;
		for (index_t l = 0; l < n; ++l)
		{
			matrix[l * n + k] = -(plus[l] - minus[l]) / (2.0 * h)
								/ std::sqrt(size_of(env, k / 3) * size_of(env, l / 3)); // drag 1 * size
		}
	}

	// power iteration; the Hessian of a relaxed ball has no large negative eigenvalue
	std::vector<real_t> vector(n, 1.0);
	real_t lambda = 0.0;
	for (int iteration = 0; iteration < 3000; ++iteration)
	{
		std::vector<real_t> next(n, 0.0);
		for (index_t l = 0; l < n; ++l)
		{
			for (index_t k = 0; k < n; ++k)
			{
				next[l] += matrix[l * n + k] * vector[k];
			}
		}
		real_t norm = 0.0;
		for (const real_t x : next)
		{
			norm += x * x;
		}
		norm = std::sqrt(norm);
		lambda = norm;
		for (index_t l = 0; l < n; ++l)
		{
			vector[l] = next[l] / norm;
		}
	}

	const real_t limit = timestep_at(steepness, 1.0);
	EXPECT_GT(lambda, 0.0);
	EXPECT_LT(limit * lambda, 2.0);
}

} // namespace physicore::mechanics::micromechanics::kernels::openmp_solver::tests
