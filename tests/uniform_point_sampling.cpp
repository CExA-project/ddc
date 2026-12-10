// Copyright (C) The DDC development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT

#include <sstream>
#include <string>

#include <ddc/ddc.hpp>

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

inline namespace anonymous_namespace_workaround_uniform_point_sampling_cpp {

struct DimX
{
};
struct DimY
{
};

struct DDimX : ddc::UniformPointSampling<DimX>
{
};

struct DDimY : ddc::UniformPointSampling<DimY>
{
};

ddc::Coordinate<DimX> constexpr origin(-1.);
ddc::Real constexpr step = 0.5;
ddc::DiscreteElement<DDimX> constexpr point_ix(2);
ddc::Coordinate<DimX> constexpr point_rx(0.);

} // namespace anonymous_namespace_workaround_uniform_point_sampling_cpp

TEST(UniformPointSamplingTest, Constructor)
{
    DDimX::Impl<DDimX, Kokkos::HostSpace> const ddim_x(origin, step);
    EXPECT_EQ(ddim_x.origin(), origin);
    EXPECT_EQ(ddim_x.step(), step);
    EXPECT_EQ(ddim_x.coordinate(point_ix), point_rx);
}

TEST(UniformPointSampling, Formatting)
{
    DDimX::Impl<DDimX, Kokkos::HostSpace> const ddim_x(origin, step);
    std::stringstream oss;
    oss << ddim_x;
    EXPECT_EQ(oss.str(), "UniformPointSampling(origin=-1, step=0.5)");
}

TEST(UniformPointSamplingTest, Coordinate)
{
    ddc::DiscreteElement<DDimY> const point_iy(4);
    ddc::Coordinate<DimY> const point_ry(-6);

    ddc::DiscreteElement<DDimX, DDimY> const point_ixy(point_ix, point_iy);
    ddc::Coordinate<DimX, DimY> const point_rxy(point_rx, point_ry);

    ddc::init_discrete_space<DDimX>(origin, step);
    ddc::init_discrete_space<DDimY>(ddc::Coordinate<DimY>(-10.), 1.);
    EXPECT_EQ(ddc::coordinate(point_ix), point_rx);
    EXPECT_EQ(ddc::coordinate(point_iy), point_ry);
    EXPECT_EQ(ddc::coordinate(point_ixy), point_rxy);
}

TEST(UniformPointSamplingTest, Attributes)
{
    ddc::DiscreteDomain<DDimX> const ddom_x(point_ix, ddc::DiscreteVector<DDimX>(2));
    ddc::init_discrete_space<DDimX>(origin, step);
    EXPECT_EQ(ddc::origin<DDimX>(), origin);
    EXPECT_EQ(ddc::step<DDimX>(), step);
    EXPECT_EQ(ddc::rmin(ddom_x), point_rx);
    EXPECT_EQ(ddc::rmax(ddom_x), point_rx + step);
    EXPECT_EQ(ddc::rlength(ddom_x), step);
    EXPECT_EQ(ddc::distance_at_left(point_ix), step);
    EXPECT_EQ(ddc::distance_at_right(point_ix), step);
}

TEST(UniformPointSamplingTest, NearestPointFrom)
{
    // Points: -1, -0.5, 0, 0.5, ..., 3.5
    ddc::DiscreteDomain<DDimX> const ddom_x = ddc::init_discrete_space<DDimX>(
            DDimX::init<DDimX>(origin, ddc::Coordinate<DimX>(3.5), ddc::DiscreteVector<DDimX>(10)));
    // Mesh points
    for (ddc::DiscreteElement<DDimX> const ix : ddom_x) {
        EXPECT_EQ(ddc::nearest_point_from<DDimX>(ddc::coordinate(ix)), ix);
    }
    ddc::DiscreteElement<DDimX> const ix0 = ddom_x.front();
    EXPECT_EQ(ddc::nearest_point_from<DDimX>(ddc::Coordinate<DimX>(-0.9)), ix0);
    EXPECT_EQ(ddc::nearest_point_from<DDimX>(ddc::Coordinate<DimX>(-0.1)), ix0 + 2);
    EXPECT_EQ(ddc::nearest_point_from<DDimX>(ddc::Coordinate<DimX>(0.1)), ix0 + 2);
    EXPECT_EQ(ddc::nearest_point_from<DDimX>(ddc::Coordinate<DimX>(0.3)), ix0 + 3);
    EXPECT_EQ(ddc::nearest_point_from<DDimX>(ddc::Coordinate<DimX>(3.4)), ix0 + 9);
    // Equidistant from two points: the lowest index is returned
    EXPECT_EQ(ddc::nearest_point_from<DDimX>(ddc::Coordinate<DimX>(-0.75)), ix0);
    EXPECT_EQ(ddc::nearest_point_from<DDimX>(ddc::Coordinate<DimX>(0.25)), ix0 + 2);
    EXPECT_EQ(ddc::nearest_point_from<DDimX>(ddc::Coordinate<DimX>(3.25)), ix0 + 8);
}
