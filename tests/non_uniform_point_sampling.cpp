// Copyright (C) The DDC development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT

#include <array>
#include <list>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include <ddc/ddc.hpp>

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#define VALUES_X                                                                                   \
    {ddc::Coordinate<DimX>(0.1),                                                                   \
     ddc::Coordinate<DimX>(0.2),                                                                   \
     ddc::Coordinate<DimX>(0.3),                                                                   \
     ddc::Coordinate<DimX>(0.4)}

#define VALUES_Y                                                                                   \
    {ddc::Coordinate<DimY>(0.1),                                                                   \
     ddc::Coordinate<DimY>(0.2),                                                                   \
     ddc::Coordinate<DimY>(0.3),                                                                   \
     ddc::Coordinate<DimY>(0.4)}

inline namespace anonymous_namespace_workaround_non_uniform_point_sampling_cpp {

struct DimX
{
};
struct DimY
{
};

struct DDimX : ddc::NonUniformPointSampling<DimX>
{
};

struct DDimY : ddc::NonUniformPointSampling<DimY>
{
};

class NonUniformPointSampling : public testing::Test
{
protected:
    std::array<ddc::Coordinate<DimX>, 4> m_array_points_x;
    std::list<ddc::Coordinate<DimX>> m_list_points_x;
    std::vector<ddc::Coordinate<DimX>> m_vector_points_x;
    std::vector<ddc::Coordinate<DimY>> m_vector_points_y;

    NonUniformPointSampling()
        : m_array_points_x(VALUES_X)
        , m_list_points_x(VALUES_X)
        , m_vector_points_x(VALUES_X)
        , m_vector_points_y(VALUES_Y)
    {
    }
};

ddc::DiscreteElement<DDimX> constexpr point_ix(2);
ddc::Coordinate<DimX> constexpr point_rx(0.3);

ddc::DiscreteElement<DDimY> constexpr point_iy(1);
ddc::Coordinate<DimY> constexpr point_ry(0.2);

ddc::DiscreteElement<DDimX, DDimY> constexpr point_ixy(2, 1);
ddc::Coordinate<DimX, DimY> constexpr point_rxy(0.3, 0.2);

} // namespace anonymous_namespace_workaround_non_uniform_point_sampling_cpp

TEST_F(NonUniformPointSampling, InitializerListConstructor)
{
    DDimX::Impl<DDimX, Kokkos::HostSpace> const ddim_x(VALUES_X);
    EXPECT_EQ(ddim_x.size(), 4);
    EXPECT_EQ(ddim_x.coordinate(point_ix), point_rx);
}

TEST_F(NonUniformPointSampling, ArrayConstructor)
{
    DDimX::Impl<DDimX, Kokkos::HostSpace> const ddim_x(m_array_points_x);
    EXPECT_EQ(ddim_x.size(), m_array_points_x.size());
    EXPECT_EQ(ddim_x.coordinate(point_ix), point_rx);
}

TEST_F(NonUniformPointSampling, VectorConstructor)
{
    DDimX::Impl<DDimX, Kokkos::HostSpace> const ddim_x(m_vector_points_x);
    EXPECT_EQ(ddim_x.size(), m_vector_points_x.size());
    EXPECT_EQ(ddim_x.coordinate(point_ix), point_rx);
}

TEST_F(NonUniformPointSampling, ListConstructor)
{
    DDimX::Impl<DDimX, Kokkos::HostSpace> const ddim_x(m_list_points_x);
    EXPECT_EQ(ddim_x.size(), m_list_points_x.size());
    EXPECT_EQ(ddim_x.coordinate(point_ix), point_rx);
}

TEST_F(NonUniformPointSampling, NotSortedVectorConstructor)
{
    std::vector unordered_vector_points_x = m_vector_points_x;
    std::swap(unordered_vector_points_x.front(), unordered_vector_points_x.back());
    EXPECT_THROW(
            (DDimX::Impl<DDimX, Kokkos::HostSpace>(unordered_vector_points_x)),
            std::runtime_error);
}

TEST_F(NonUniformPointSampling, IteratorConstructor)
{
    DDimX::Impl<DDimX, Kokkos::HostSpace> const
            ddim_x(m_vector_points_x.begin(), m_vector_points_x.end());
    EXPECT_EQ(ddim_x.size(), m_vector_points_x.size());
    EXPECT_EQ(ddim_x.coordinate(point_ix), point_rx);
}

TEST_F(NonUniformPointSampling, Formatting)
{
    DDimX::Impl<DDimX, Kokkos::HostSpace> const ddim_x(
            {ddc::Coordinate<DimX>(0.1), ddc::Coordinate<DimX>(0.4)});
    std::stringstream oss;
    oss << ddim_x;
    EXPECT_EQ(oss.str(), "NonUniformPointSampling(2)");
}

TEST_F(NonUniformPointSampling, Coordinate)
{
    ddc::init_discrete_space<DDimX>(DDimX::init<DDimX>(m_vector_points_x));
    ddc::init_discrete_space<DDimY>(DDimY::init<DDimY>(m_vector_points_y));
    EXPECT_EQ(ddc::coordinate(point_ix), point_rx);
    EXPECT_EQ(ddc::coordinate(point_iy), point_ry);
    EXPECT_EQ(ddc::coordinate(point_ixy), point_rxy);
}

TEST_F(NonUniformPointSampling, Attributes)
{
    ddc::DiscreteDomain<DDimX> const ddom_x(point_ix, ddc::DiscreteVector<DDimX>(2));
    ddc::init_discrete_space<DDimX>(DDimX::init<DDimX>(m_vector_points_x));
    EXPECT_EQ(ddc::rmin(ddom_x), m_vector_points_x[2]);
    EXPECT_EQ(ddc::rmax(ddom_x), m_vector_points_x[3]);
    EXPECT_EQ(ddc::rlength(ddom_x), m_vector_points_x[3] - m_vector_points_x[2]);
    EXPECT_EQ(ddc::distance_at_left(point_ix), m_vector_points_x[2] - m_vector_points_x[1]);
    EXPECT_EQ(ddc::distance_at_right(point_ix), m_vector_points_x[3] - m_vector_points_x[2]);
}

TEST_F(NonUniformPointSampling, NearestPointFrom)
{
    ddc::DiscreteDomain<DDimX> const ddom_x
            = ddc::init_discrete_space<DDimX>(DDimX::init<DDimX>(m_vector_points_x));
    ddc::DiscreteElement<DDimX> const ix0 = ddom_x.front();
    // Mesh points
    for (ddc::DiscreteElement<DDimX> const ix : ddom_x) {
        EXPECT_EQ(ddc::nearest_point_from<DDimX>(ddc::coordinate(ix)), ix);
    }
    EXPECT_EQ(ddc::nearest_point_from<DDimX>(point_rx), point_ix);
    // Inside the mesh
    EXPECT_EQ(ddc::nearest_point_from<DDimX>(ddc::Coordinate<DimX>(0.12)), ix0);
    EXPECT_EQ(ddc::nearest_point_from<DDimX>(ddc::Coordinate<DimX>(0.18)), ix0 + 1);
    EXPECT_EQ(ddc::nearest_point_from<DDimX>(ddc::Coordinate<DimX>(0.22)), ix0 + 1);
    EXPECT_EQ(ddc::nearest_point_from<DDimX>(ddc::Coordinate<DimX>(0.28)), ix0 + 2);
    EXPECT_EQ(ddc::nearest_point_from<DDimX>(ddc::Coordinate<DimX>(0.33)), ix0 + 2);
    EXPECT_EQ(ddc::nearest_point_from<DDimX>(ddc::Coordinate<DimX>(0.37)), ix0 + 3);
}

TEST_F(NonUniformPointSampling, NearestPointFromSinglePoint)
{
    ddc::Coordinate<DimX> const point_x = m_vector_points_x.front();
    ddc::DiscreteDomain<DDimX> const ddom_x = ddc::init_discrete_space<DDimX>(
            DDimX::init<DDimX>(std::vector<ddc::Coordinate<DimX>> {point_x}));
    EXPECT_EQ(ddc::nearest_point_from<DDimX>(point_x), ddom_x.front());
}
