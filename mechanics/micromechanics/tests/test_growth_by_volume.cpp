#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "micromechanics/cell_type.h"
#include "micromechanics/element_size.h"
#include "micromechanics/environment.h"
#include "micromechanics/pair_potential.h"

// Growth by volume (environment::grow_cell(cell, volume), element_size.h) without the solver: how
// volume is handed out, where a split puts the daughters and how the ramp between them is kept.

namespace physicore::mechanics::micromechanics::tests {

namespace {
environment make_environment(index_t dims)
{
	return { { dims, { -100, -100, -100 }, { 100, 100, 100 }, { 20, 20, 20 } }, 0.01 };
}

// Volume of all sub-agents of the cell, in units of v0
real_t total_size(environment& env, index_t cell_index)
{
	real_t total = 0.0;
	for (index_t i = 0; i < env.agents->size(); ++i)
	{
		auto* element = env.agents->get_agent_at(i);
		if (element->cell_index() == cell_index)
		{
			total += element_size(element->size_increments(), env.params.growth_granularity);
		}
	}
	return total;
}

std::vector<real_t> positions_of(environment& env)
{
	std::vector<real_t> positions;
	for (index_t i = 0; i < env.agents->size(); ++i)
	{
		const auto position = env.agents->get_agent_at(i)->position();
		positions.insert(positions.end(), position.begin(), position.end());
	}
	return positions;
}

std::vector<index_t> increments_of(environment& env)
{
	std::vector<index_t> increments;
	for (index_t i = 0; i < env.agents->size(); ++i)
	{
		increments.push_back(env.agents->get_agent_at(i)->size_increments());
	}
	return increments;
}

real_t distance(environment& env, index_t i, index_t j)
{
	const auto a = env.agents->get_agent_at(i)->position();
	const auto b = env.agents->get_agent_at(j)->position();
	real_t squared = 0.0;
	for (std::size_t d = 0; d < a.size(); ++d)
	{
		squared += (a[d] - b[d]) * (a[d] - b[d]);
	}
	return std::sqrt(squared);
}

// Gives the sub-agents spread sizes, 0, 1, ..., 15 increments and again, so that growth soon splits some
void spread_sizes(environment& env)
{
	for (index_t i = 0; i < env.agents->size(); ++i)
	{
		env.agents->get_agent_at(i)->size_increments() = i % env.params.growth_granularity;
	}
}

// A cell of one sub-agent at the origin that is one increment short of splitting
void add_cell_about_to_split(environment& env)
{
	env.create_cell();
	env.create_agent(env.cells->size() - 1)->size_increments() = env.params.growth_granularity - 1;
}
} // namespace

// ------------------------------------------------------------------------------------ handing out volume

TEST(GrowthByVolumeTest, CellGrowsByExactlyTheVolumeGivenAndSplitsConserveIt)
{
	environment env = make_environment(3);
	const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
	env.create_cell(centre, 20);
	spread_sizes(env);
	const real_t start = total_size(env, 0);

	// 7.25 v0 in uneven parts: 116 increments of v0 / 16, all of them whole
	index_t created = 0;
	for (const real_t volume : { 0.5, 3.0, 0.125, 2.0, 1.625 })
	{
		created += env.grow_cell(0, volume);
	}

	// Sizes are multiples of 1/16, so the sums are exact. A split replaces a sub-agent of 2 v0 by two of
	// v0, so it conserves volume, and drag (drag_coefficient * size) as well.
	EXPECT_EQ(start, 20.0 + 126.0 / 16.0);
	EXPECT_EQ(total_size(env, 0), start + 7.25);
	EXPECT_GT(created, index_t { 0 });
	EXPECT_EQ(env.agents->size(), 20 + created);
	EXPECT_EQ(env.cells->get_agent_at(0)->agent_count(), 20 + created);
	for (const index_t increments : increments_of(env))
	{
		EXPECT_LT(increments, index_t { 16 });
	}
}

TEST(GrowthByVolumeTest, GrowingInTwoHalvesIsGrowingInOneGo)
{
	const auto grow = [](bool in_halves) {
		environment env = make_environment(3);
		env.params.random_seed = 9;
		const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
		env.create_cell(centre, 13);
		spread_sizes(env);
		for (int n = 0; n < 6; ++n)
		{
			if (in_halves)
			{
				env.grow_cell(0, 0.5);
				env.grow_cell(0, 0.5);
			}
			else
			{
				env.grow_cell(0, 1.0);
			}
		}
		return std::pair { increments_of(env), positions_of(env) };
	};

	const auto [increments, positions] = grow(false);
	const auto [halves_increments, halves_positions] = grow(true);
	EXPECT_EQ(halves_increments, increments);
	EXPECT_EQ(halves_positions, positions);
	EXPECT_GT(positions.size(), 13U * 3U);
}

TEST(GrowthByVolumeTest, RemainderBelowOneIncrementCarriesOver)
{
	environment env = make_environment(3);
	const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
	env.create_cell(centre, 5);

	// half an increment of v0 / 16
	env.grow_cell(0, 1.0 / 32.0);
	EXPECT_EQ(total_size(env, 0), 5.0);
	env.grow_cell(0, 1.0 / 32.0);
	EXPECT_EQ(total_size(env, 0), 5.0 + 1.0 / 16.0);
}

TEST(GrowthByVolumeTest, SameSeedGrowsTheSameCellAndAnotherSeedADifferentOne)
{
	const auto grow = [](std::uint64_t seed) {
		environment env = make_environment(3);
		env.params.random_seed = seed;
		const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
		env.create_cell(centre, 13);
		spread_sizes(env);
		env.grow_cell(0, 6.0);
		return std::pair { increments_of(env), positions_of(env) };
	};

	const auto first = grow(3);
	EXPECT_EQ(grow(3), first);
	EXPECT_NE(grow(4).second, first.second);
}

TEST(GrowthByVolumeTest, EmptyCellGetsItsFirstElementAtItsPositionOnceItHasOneElementVolume)
{
	environment env = make_environment(3);
	auto* cell = env.create_cell();
	cell->position()[0] = 4.0;
	cell->position()[2] = -1.0;

	EXPECT_EQ(env.grow_cell(0, 0.5), index_t { 0 });
	EXPECT_EQ(env.agents->size(), 0U);

	EXPECT_EQ(env.grow_cell(0, 0.5), index_t { 1 });
	ASSERT_EQ(env.agents->size(), 1U);
	auto* first = env.agents->get_agent_at(0);
	EXPECT_EQ(first->cell_index(), index_t { 0 });
	EXPECT_EQ(first->size_increments(), index_t { 0 });
	EXPECT_DOUBLE_EQ(first->position()[0], 4.0);
	EXPECT_DOUBLE_EQ(first->position()[1], 0.0);
	EXPECT_DOUBLE_EQ(first->position()[2], -1.0);
	EXPECT_EQ(cell->agent_count(), index_t { 1 });
}

TEST(GrowthByVolumeTest, WithGranularityOneEveryElementVolumeIsANewElementAtOnce)
{
	environment env = make_environment(3);
	env.params.growth_granularity = 1;
	const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
	env.create_cell(centre, 10);

	EXPECT_EQ(env.grow_cell(0, 3.0), index_t { 3 });
	EXPECT_EQ(env.agents->size(), 13U);
	EXPECT_EQ(total_size(env, 0), 13.0);
}

TEST(GrowthByVolumeTest, RefusesWhatCannotBeGrown)
{
	environment env = make_environment(3);
	const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
	env.create_cell(centre, 4);

	EXPECT_THROW(env.grow_cell(1, 1.0), std::out_of_range);
	EXPECT_THROW(env.grow_cell(0, -0.1), std::invalid_argument);
	EXPECT_THROW(env.grow_cell(0, std::numeric_limits<real_t>::quiet_NaN()), std::invalid_argument);
	EXPECT_THROW(env.grow_cell(0, std::numeric_limits<real_t>::infinity()), std::invalid_argument);
	env.params.growth_granularity = 0;
	EXPECT_THROW(env.grow_cell(0, 1.0), std::invalid_argument);
	env.params.growth_granularity = 16;

	EXPECT_EQ(total_size(env, 0), 4.0);
	// no volume at all is allowed
	EXPECT_EQ(env.grow_cell(0, 0.0), index_t { 0 });
}

// ------------------------------------------------------------------------------------------- the split

namespace {
class SplitInDimensionsTest : public ::testing::TestWithParam<index_t>
{};
} // namespace

INSTANTIATE_TEST_SUITE_P(Dimensions, SplitInDimensionsTest, ::testing::Values(2, 3));

TEST_P(SplitInDimensionsTest, DaughtersStartInsideTheParentAboutItsPositionWithARampedBond)
{
	const index_t dims = GetParam();
	environment env = make_environment(dims);
	env.cell_types[0].equilibrium_distance = 1.5;
	add_cell_about_to_split(env);
	env.agents->get_agent_at(0)->position()[0] = 2.0;
	env.agents->get_agent_at(0)->velocity()[1] = 0.25;

	EXPECT_EQ(env.grow_cell(0, 1.0 / 16.0), index_t { 1 });

	ASSERT_EQ(env.agents->size(), 2U);
	auto* first = env.agents->get_agent_at(0);
	auto* second = env.agents->get_agent_at(1);
	EXPECT_EQ(first->size_increments(), index_t { 0 });
	EXPECT_EQ(second->size_increments(), index_t { 0 });
	EXPECT_EQ(second->cell_index(), index_t { 0 });
	EXPECT_EQ(env.cells->get_agent_at(0)->agent_count(), index_t { 2 });
	EXPECT_DOUBLE_EQ(second->velocity()[1], 0.25);

	// p0 r_eq apart, with p0 = 2^(1/d) - 1, symmetric about where the parent was
	const real_t start = std::pow(2.0, 1.0 / static_cast<real_t>(dims)) - 1.0;
	EXPECT_NEAR(distance(env, 0, 1), start * 1.5, 1e-12);
	EXPECT_NEAR(0.5 * (first->position()[0] + second->position()[0]), 2.0, 1e-12);
	for (index_t d = 1; d < dims; ++d)
	{
		EXPECT_NEAR(first->position()[d] + second->position()[d], 0.0, 1e-12);
	}

	// each refers to the other, with the whole ramp ahead
	EXPECT_EQ(first->split_partner(), index_t { 1 });
	EXPECT_EQ(second->split_partner(), index_t { 0 });
	const real_t duration = split_ramp_duration(env.cell_types[0], env.params);
	EXPECT_GT(duration, 0.0);
	EXPECT_EQ(first->split_ramp_time(), duration);
	EXPECT_EQ(second->split_ramp_time(), duration);
}

TEST(SplitTest, AxisIsWhereTheDaughtersHaveTheMostRoom)
{
	// An element boxed in by neighbours on the y and z axes, free along x
	environment env = make_environment(3);
	add_cell_about_to_split(env);
	env.create_cell();
	for (const std::array<real_t, 3>& p : std::vector<std::array<real_t, 3>> {
			 { 0.0, 1.0, 0.0 }, { 0.0, -1.0, 0.0 }, { 0.0, 0.0, 1.0 }, { 0.0, 0.0, -1.0 } })
	{
		auto position = env.create_agent(1)->position();
		std::ranges::copy(p, position.begin());
	}

	env.grow_cell(0, 1.0 / 16.0);

	const auto parent = env.agents->get_agent_at(0)->position();
	const auto daughter = env.agents->get_agent_at(5)->position();
	const real_t length = distance(env, 0, 5);
	// the axis is within about 40 degrees of x; a daughter on y or z would land on a neighbour
	EXPECT_GT(std::abs(daughter[0] - parent[0]) / length, 0.75);
}

TEST(SplitTest, InOneDimensionDaughtersStartAtTheirFinalDistanceWithoutARamp)
{
	// two daughters of length r_eq fill their parent of 2 r_eq exactly
	environment env = make_environment(1);
	add_cell_about_to_split(env);
	env.grow_cell(0, 1.0 / 16.0);

	EXPECT_NEAR(distance(env, 0, 1), 1.0, 1e-12);
	EXPECT_EQ(env.agents->get_agent_at(0)->split_partner(), no_agent);
	EXPECT_EQ(env.agents->get_agent_at(1)->split_partner(), no_agent);
}

TEST(SplitTest, ZeroDurationPlacesTheDaughtersAtTheirFinalDistanceAtOnce)
{
	environment env = make_environment(3);
	env.params.split_duration = 0.0;
	add_cell_about_to_split(env);
	env.grow_cell(0, 1.0 / 16.0);

	EXPECT_NEAR(distance(env, 0, 1), 1.0, 1e-12);
	EXPECT_EQ(env.agents->get_agent_at(0)->split_partner(), no_agent);
}

TEST(SplitTest, DaughterInItsRampWaitsAndItsIncrementsGoToTheOthers)
{
	environment env = make_environment(3);
	add_cell_about_to_split(env);
	env.grow_cell(0, 1.0 / 16.0);
	ASSERT_EQ(env.agents->get_agent_at(0)->split_partner(), index_t { 1 });
	for (const real_t x : { 3.0, -3.0 })
	{
		env.create_agent(0)->position()[0] = x;
	}

	// both daughters one increment short of splitting: they take no more until their ramp is over
	env.agents->get_agent_at(0)->size_increments() = 15;
	env.agents->get_agent_at(1)->size_increments() = 15;
	EXPECT_EQ(env.grow_cell(0, 10.0 / 16.0), index_t { 0 });

	EXPECT_EQ(env.agents->size(), 4U);
	EXPECT_EQ(env.agents->get_agent_at(0)->size_increments(), index_t { 15 });
	EXPECT_EQ(env.agents->get_agent_at(1)->size_increments(), index_t { 15 });
	EXPECT_EQ(env.agents->get_agent_at(2)->size_increments() + env.agents->get_agent_at(3)->size_increments(),
			  index_t { 10 });
	EXPECT_EQ(env.agents->get_agent_at(0)->split_partner(), index_t { 1 });
}

TEST(SplitTest, VolumeStaysPendingWhileEverySubAgentWaits)
{
	environment env = make_environment(3);
	add_cell_about_to_split(env);
	env.grow_cell(0, 1.0 / 16.0);
	env.agents->get_agent_at(0)->size_increments() = 15;
	env.agents->get_agent_at(1)->size_increments() = 15;

	EXPECT_EQ(env.grow_cell(0, 3.0 / 16.0), index_t { 0 });
	EXPECT_EQ(total_size(env, 0), 2.0 * (1.0 + 15.0 / 16.0));

	// without its partner the ramp is over; the pending increments are handed out at the next call
	env.remove_agent(1);
	EXPECT_EQ(env.grow_cell(0, 0.0), index_t { 1 });
	EXPECT_EQ(total_size(env, 0), 1.0 + 15.0 / 16.0 + 3.0 / 16.0);
}

TEST(SplitTest, PartnersStayLinkedWhenSubAgentsAreRemovedAndMoved)
{
	environment env = make_environment(3);
	env.create_cell();
	env.create_agent(0);
	env.create_agent(0);
	add_cell_about_to_split(env); // sub-agent 2 in cell 1
	env.grow_cell(1, 1.0 / 16.0); // splits into 2 and 3
	ASSERT_EQ(env.agents->get_agent_at(2)->split_partner(), index_t { 3 });

	// the last sub-agent, 3, moves into the freed slot 0
	env.remove_agent(0);
	EXPECT_EQ(env.agents->get_agent_at(0)->split_partner(), index_t { 2 });
	EXPECT_EQ(env.agents->get_agent_at(2)->split_partner(), index_t { 0 });

	// removing one daughter sets the other free
	env.remove_agent(2);
	EXPECT_EQ(env.agents->get_agent_at(0)->split_partner(), no_agent);
	EXPECT_EQ(env.agents->get_agent_at(0)->split_ramp_time(), 0.0);

	// removing a whole cell keeps the links of the sub-agents that move
	add_cell_about_to_split(env);
	env.grow_cell(env.cells->size() - 1, 1.0 / 16.0);
	const index_t last = env.agents->size() - 1;
	ASSERT_EQ(env.agents->get_agent_at(last)->split_partner(), last - 1);
	env.remove_cell(0);
	for (index_t i = 0; i < env.agents->size(); ++i)
	{
		const index_t partner = env.agents->get_agent_at(i)->split_partner();
		if (partner != no_agent)
		{
			EXPECT_EQ(env.agents->get_agent_at(partner)->split_partner(), i);
		}
	}
}

// ------------------------------------------------------------------------------ volume and division

TEST(CellVolumeTest, VolumeFollowsTheSubAgentsThroughGrowthSplitsRemovalAndDivision)
{
	environment env = make_environment(3);
	const real_t v0 = element_volume(3, env.cell_types[0].equilibrium_distance);
	const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
	env.create_cell(centre, 12);

	auto* cell = env.cells->get_agent_at(0);
	EXPECT_NEAR(cell->volume(), 12.0 * v0, 1e-12);

	// growth, with the splits it causes
	env.grow_cell(0, 20.5);
	EXPECT_GT(env.agents->size(), 12U);
	EXPECT_NEAR(cell->volume(), 32.5 * v0, 1e-12);
	EXPECT_NEAR(cell->volume(), total_size(env, 0) * v0, 1e-12);

	env.remove_agent(0);
	EXPECT_NEAR(cell->volume(), total_size(env, 0) * v0, 1e-12);

	const real_t before = cell->volume();
	const std::vector<real_t> normal = { 1.0, 0.0, 0.0 };
	auto* daughter = env.divide_cell(0, normal);
	EXPECT_NEAR(env.cells->get_agent_at(0)->volume(), total_size(env, 0) * v0, 1e-12);
	EXPECT_NEAR(daughter->volume(), total_size(env, 1) * v0, 1e-12);
	EXPECT_NEAR(env.cells->get_agent_at(0)->volume() + daughter->volume(), before, 1e-12);
}

TEST(DivisionByVolumeTest, DaughterFractionCountsVolume)
{
	// four sub-agents on the x axis; the last one is nearly twice as large as the others
	environment env = make_environment(3);
	env.create_cell();
	for (index_t i = 0; i < 4; ++i)
	{
		env.create_agent(0)->position()[0] = static_cast<real_t>(i);
	}
	env.agents->get_agent_at(3)->size_increments() = 15;
	const std::vector<real_t> normal = { 1.0, 0.0, 0.0 };

	// 40% of 4.9375 is 1.975: the large sub-agent alone (1.9375), where counting sub-agents would give two
	env.divide_cell(0, normal, 0.4);
	EXPECT_EQ(env.cells->get_agent_at(1)->agent_count(), index_t { 1 });
	EXPECT_EQ(env.agents->get_agent_at(3)->cell_index(), index_t { 1 });
	EXPECT_EQ(env.cells->get_agent_at(0)->agent_count(), index_t { 3 });
}

TEST(DivisionByVolumeTest, WithAllSizesOneTheDaughterGetsTheRoundedFractionOfTheSubAgents)
{
	// what divide_cell did before sizes existed: std::llround(fraction * count), clamped to [1, count - 1]
	for (index_t count = 2; count < 10; ++count)
	{
		for (const real_t fraction : { 0.01, 0.1, 0.25, 0.3, 0.5, 0.625, 0.7, 0.75, 0.9, 0.99 })
		{
			environment env = make_environment(3);
			env.create_cell();
			for (index_t i = 0; i < count; ++i)
			{
				env.create_agent(0)->position()[0] = static_cast<real_t>(i);
			}
			const std::vector<real_t> normal = { 1.0, 0.0, 0.0 };
			auto* daughter = env.divide_cell(0, normal, fraction);

			const auto expected = std::clamp<index_t>(
				static_cast<index_t>(std::llround(fraction * static_cast<real_t>(count))), 1, count - 1);
			EXPECT_EQ(daughter->agent_count(), expected) << count << " " << fraction;
		}
	}
}

// --------------------------------------------------------------------------------------------- the ramp

TEST(SplitRampTest, BondKeepsTheStiffnessOfAFullBondAllAlongTheRamp)
{
	const simulation_parameters params;
	const cell_type type;
	const interaction_table table(std::vector<cell_type> { type }, params);
	const real_t full = 8.0 * params.steepness * params.steepness * type.intra_well_depth;

	for (const real_t fraction : { split_start_fraction(3), 0.5, 0.8, 1.0 })
	{
		const pair_interaction ramped = ramped_interaction(table.intra(0), fraction, params.cutoff_factor);
		const real_t r = ramped.potential.equilibrium_distance;
		EXPECT_DOUBLE_EQ(r, fraction);
		EXPECT_DOUBLE_EQ(ramped.potential.well_depth, fraction * fraction);

		const real_t h = 1e-4 * r;
		const auto energy = [&](real_t x) { return potential_energy(ramped, x * x); };
		const real_t stiffness = (energy(r + h) - 2.0 * energy(r) + energy(r - h)) / (h * h);
		EXPECT_NEAR(stiffness, full, 1e-5 * full) << fraction;
	}
}

TEST(SplitRampTest, FractionRisesLinearlyFromTheStartToOne)
{
	const real_t start = split_start_fraction(3);
	EXPECT_DOUBLE_EQ(start, std::cbrt(2.0) - 1.0);
	EXPECT_DOUBLE_EQ(split_start_fraction(2), std::sqrt(2.0) - 1.0);
	EXPECT_EQ(split_start_fraction(1), 1.0);

	EXPECT_DOUBLE_EQ(split_ramp_fraction(2.0, 2.0, 3), start);
	EXPECT_DOUBLE_EQ(split_ramp_fraction(1.0, 2.0, 3), 0.5 * (1.0 + start));
	EXPECT_DOUBLE_EQ(split_ramp_fraction(0.0, 2.0, 3), 1.0);
}

TEST(SplitRampTest, DurationIsSplitDurationRelaxationTimesOfTheType)
{
	simulation_parameters params;
	cell_type type;
	type.drag_coefficient = 3.0;
	type.equilibrium_distance = 2.0;
	type.intra_well_depth = 0.5;
	// stiffness 8 rho^2 u / r_eq^2 = 8 * 4 * 0.5 / 4 = 4, relaxation time drag / stiffness = 0.75
	EXPECT_DOUBLE_EQ(split_ramp_duration(type, params), 5.0 * 0.75);
	params.split_duration = 2.0;
	EXPECT_DOUBLE_EQ(split_ramp_duration(type, params), 1.5);
}

TEST(SplitRampTest, NegativeOrInfiniteDurationIsRefused)
{
	simulation_parameters params;
	params.split_duration = -1.0;
	EXPECT_THROW(interaction_table(std::vector<cell_type> { cell_type {} }, params), std::invalid_argument);
	params.split_duration = std::numeric_limits<real_t>::infinity();
	EXPECT_THROW(interaction_table(std::vector<cell_type> { cell_type {} }, params), std::invalid_argument);
	params.split_duration = 0.0;
	EXPECT_NO_THROW(interaction_table(std::vector<cell_type> { cell_type {} }, params));
}

} // namespace physicore::mechanics::micromechanics::tests
