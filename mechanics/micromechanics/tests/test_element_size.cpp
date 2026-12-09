#include <cmath>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include "micromechanics/cell_type.h"
#include "micromechanics/element_size.h"
#include "micromechanics/pair_potential.h"
#include "micromechanics/simulation_parameters.h"

namespace physicore::mechanics::micromechanics::tests {

namespace {
// Second derivative of the energy of an interaction at the distance r, by central differences
real_t stiffness_at(const pair_interaction& interaction, real_t r)
{
	const real_t h = 1e-4 * r;
	const auto energy = [&](real_t x) { return potential_energy(interaction, x * x); };
	return (energy(r + h) - 2.0 * energy(r) + energy(r - h)) / (h * h);
}
} // namespace

TEST(ElementSizeTest, SizeIsOnePlusTheIncrementsInUnitsOfTheGranularity)
{
	EXPECT_EQ(element_size(0, 16), 1.0);
	EXPECT_EQ(element_size(8, 16), 1.5);
	EXPECT_EQ(element_size(16, 16), 2.0);
	EXPECT_EQ(element_size(1, 1), 2.0);

	EXPECT_EQ(linear_scale(1.0, 3), 1.0);
	EXPECT_DOUBLE_EQ(linear_scale(2.0, 3), std::cbrt(2.0));
	EXPECT_DOUBLE_EQ(linear_scale(2.0, 2), std::sqrt(2.0));
	EXPECT_EQ(linear_scale(2.0, 1), 2.0);
}

TEST(ElementSizeTest, ElementsOfSizeOneGetTheInteractionOfTheirTypesBitForBit)
{
	const simulation_parameters params;
	const cell_type small;
	cell_type large;
	large.equilibrium_distance = 1.7;
	large.inter_well_depth = 0.3;
	const std::vector<cell_type> types = { small, large };
	const interaction_table table(types, params);

	for (const auto& [t, s] : { std::tuple { 0, 0 }, std::tuple { 0, 1 }, std::tuple { 1, 0 }, std::tuple { 1, 1 } })
	{
		const pair_interaction& of_types = table.inter(t, s);
		const pair_interaction sized =
			sized_interaction(of_types, types[t].equilibrium_distance, types[s].equilibrium_distance, 1.0, 1.0, 1.0,
							  1.0, params.cutoff_factor);

		EXPECT_EQ(sized.potential.equilibrium_distance, of_types.potential.equilibrium_distance);
		EXPECT_EQ(sized.potential.well_depth, of_types.potential.well_depth);
		EXPECT_EQ(sized.potential.cutoff_distance, of_types.potential.cutoff_distance);
		EXPECT_EQ(sized.attraction_scale, of_types.attraction_scale);
	}
}

namespace {
class SizedPairTest : public ::testing::TestWithParam<std::tuple<index_t, real_t, real_t>>
{};
} // namespace

INSTANTIATE_TEST_SUITE_P(DimensionsAndSizes, SizedPairTest,
						 ::testing::Combine(::testing::Values(2, 3), ::testing::Values(1.0, 1.5, 2.0),
											::testing::Values(1.0, 2.0)));

TEST_P(SizedPairTest, RestsAtTheContactOfTwoSpheresWithTheStiffnessOfTheSameMaterial)
{
	const auto [dims, size_i, size_j] = GetParam();
	const simulation_parameters params;
	cell_type type;
	type.equilibrium_distance = 1.3;
	type.intra_well_depth = 0.8;
	const interaction_table table(std::vector<cell_type> { type }, params);

	const real_t scale_i = linear_scale(size_i, dims);
	const real_t scale_j = linear_scale(size_j, dims);
	const pair_interaction sized =
		sized_interaction(table.intra(0), 1.3, 1.3, size_i, size_j, scale_i, scale_j, params.cutoff_factor);

	// the sum of the two radii r_eq s^(1/d) / 2
	const real_t contact = 0.5 * 1.3 * (scale_i + scale_j);
	EXPECT_DOUBLE_EQ(sized.potential.equilibrium_distance, contact);
	EXPECT_NEAR(force_coefficient(sized, contact * contact), 0.0, 1e-12);
	EXPECT_DOUBLE_EQ(sized.potential.cutoff_distance, params.cutoff_factor * contact);
	EXPECT_DOUBLE_EQ(potential_energy(sized, contact * contact), -0.8 * std::sqrt(size_i * size_j));

	// Two elements of one size s: the well depth grows as s and the equilibrium distance as s^(1/d), so
	// the stiffness 8 rho^2 u / r_eq^2 grows as s^(1 - 2/d). A block of them then has the elastic modulus
	// of a block of elements of size 1 (element_size.h).
	if (size_i == size_j)
	{
		const real_t of_size_one = 8.0 * params.steepness * params.steepness * 0.8 / (1.3 * 1.3);
		const real_t expected = of_size_one * std::pow(size_i, 1.0 - 2.0 / static_cast<real_t>(dims));
		EXPECT_NEAR(stiffness_at(sized, contact), expected, 1e-5 * expected);
	}
}

TEST(ElementSizeTest, WallOfALargerElementReachesItsLargerRadius)
{
	const simulation_parameters params;
	const cell_type type;
	const pair_potential of_type = wall_potential(type, params);
	const real_t scale = linear_scale(2.0, 3);
	const pair_potential sized = sized_wall(of_type, 2.0, scale, params.cutoff_factor);

	EXPECT_DOUBLE_EQ(sized.equilibrium_distance, scale);
	EXPECT_DOUBLE_EQ(sized.well_depth, 2.0 * of_type.well_depth);
	EXPECT_EQ(sized_wall(of_type, 1.0, 1.0, params.cutoff_factor).equilibrium_distance, of_type.equilibrium_distance);
	EXPECT_EQ(sized_wall(of_type, 1.0, 1.0, params.cutoff_factor).cutoff_distance, of_type.cutoff_distance);
}

TEST(ElementSizeTest, VolumeOfAnElementIsThatOfItsCellOfTheClosePacking)
{
	EXPECT_DOUBLE_EQ(element_volume(1, 2.0), 2.0);
	EXPECT_DOUBLE_EQ(element_volume(2, 2.0), 2.0 * std::sqrt(3.0));
	EXPECT_DOUBLE_EQ(element_volume(3, 2.0), 8.0 / std::sqrt(2.0));
}

TEST(ElementSizeTest, AGranularityOfZeroIsRefused)
{
	simulation_parameters params;
	params.growth_granularity = 0;
	EXPECT_THROW(interaction_table(std::vector<cell_type> { cell_type {} }, params), std::invalid_argument);
}

} // namespace physicore::mechanics::micromechanics::tests
