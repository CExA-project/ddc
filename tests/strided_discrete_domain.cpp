// Copyright (C) The DDC development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT

#include <sstream>

#include <ddc/ddc.hpp>

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include "helper_count.hpp"

inline namespace anonymous_namespace_workaround_strided_discrete_domain_cpp {

using DElem0D = ddc::DiscreteElement<>;
using DVect0D = ddc::DiscreteVector<>;
using DDom0D = ddc::DiscreteDomain<>;

struct DDimX : ddc::DiscreteDimension
{
};
using DElemX = ddc::DiscreteElement<DDimX>;
using DVectX = ddc::DiscreteVector<DDimX>;
using DDomX = ddc::StridedDiscreteDomain<DDimX>;


struct DDimY : ddc::DiscreteDimension
{
};
using DElemY = ddc::DiscreteElement<DDimY>;
using DVectY = ddc::DiscreteVector<DDimY>;
using DDomY = ddc::StridedDiscreteDomain<DDimY>;


struct DDimZ : ddc::DiscreteDimension
{
};
using DElemZ = ddc::DiscreteElement<DDimZ>;
using DVectZ = ddc::DiscreteVector<DDimZ>;
using DDomZ = ddc::StridedDiscreteDomain<DDimZ>;


using DElemXY = ddc::DiscreteElement<DDimX, DDimY>;
using DVectXY = ddc::DiscreteVector<DDimX, DDimY>;
using DDomXY = ddc::StridedDiscreteDomain<DDimX, DDimY>;


using DElemYX = ddc::DiscreteElement<DDimY, DDimX>;
using DVectYX = ddc::DiscreteVector<DDimY, DDimX>;
using DDomYX = ddc::StridedDiscreteDomain<DDimY, DDimX>;

using DElemXZ = ddc::DiscreteElement<DDimX, DDimZ>;
using DVectXZ = ddc::DiscreteVector<DDimX, DDimZ>;
using DDomXZ = ddc::StridedDiscreteDomain<DDimX, DDimZ>;

using DElemZY = ddc::DiscreteElement<DDimZ, DDimY>;
using DVectZY = ddc::DiscreteVector<DDimZ, DDimY>;
using DDomZY = ddc::StridedDiscreteDomain<DDimZ, DDimY>;


using DElemXYZ = ddc::DiscreteElement<DDimX, DDimY, DDimZ>;
using DVectXYZ = ddc::DiscreteVector<DDimX, DDimY, DDimZ>;
using DDomXYZ = ddc::StridedDiscreteDomain<DDimX, DDimY, DDimZ>;

using DElemZYX = ddc::DiscreteElement<DDimZ, DDimY, DDimX>;
using DVectZYX = ddc::DiscreteVector<DDimZ, DDimY, DDimX>;
using DDomZYX = ddc::StridedDiscreteDomain<DDimZ, DDimY, DDimX>;

DElemX constexpr lbound_x = ddc::init_trivial_half_bounded_space<DDimX>();
DVectX constexpr nelems_x(3);
DVectX constexpr strides_x(10);
DElemX constexpr sentinel_x(lbound_x + nelems_x * strides_x);
DElemX constexpr ubound_x(sentinel_x - strides_x);


DElemY constexpr lbound_y = ddc::init_trivial_half_bounded_space<DDimY>();
DVectY constexpr nelems_y(12);
DVectY constexpr strides_y(10);
DElemY constexpr sentinel_y(lbound_y + nelems_y * strides_y);
DElemY constexpr ubound_y(sentinel_y - strides_y);

DElemZ constexpr lbound_z = ddc::init_trivial_half_bounded_space<DDimZ>();
DVectZ constexpr nelems_z(15);
DVectZ constexpr strides_z(3);

DElemXY constexpr lbound_x_y(lbound_x, lbound_y);
DVectXY constexpr nelems_x_y(nelems_x, nelems_y);
DVectXY constexpr strides_x_y(strides_x, strides_y);
DElemXY constexpr ubound_x_y(ubound_x, ubound_y);

DElemXZ constexpr lbound_x_z(lbound_x, lbound_z);
DVectXZ constexpr nelems_x_z(nelems_x, nelems_z);
DVectXZ constexpr strides_x_z(strides_x, strides_z);

} // namespace anonymous_namespace_workaround_strided_discrete_domain_cpp

TEST(StridedDiscreteDomainTest, Constructor)
{
    DDomXY const dom_x_y(lbound_x_y, nelems_x_y, strides_x_y);
    EXPECT_EQ(dom_x_y.extents(), nelems_x_y);
    EXPECT_EQ(dom_x_y.front(), lbound_x_y);
    EXPECT_EQ(dom_x_y.back(), ubound_x_y);
    EXPECT_EQ(dom_x_y.size(), nelems_x.value() * nelems_y.value());

    DDomX const dom_x(lbound_x, nelems_x, strides_x);
    EXPECT_EQ(dom_x.size(), nelems_x);
    EXPECT_EQ(dom_x.empty(), false);
    EXPECT_EQ(dom_x[0], lbound_x);
    EXPECT_EQ(dom_x.front(), lbound_x);
    EXPECT_EQ(dom_x.back(), ubound_x);

    DDomX const empty_domain(lbound_x, DVectX(0), DVectX(0));
    EXPECT_EQ(empty_domain.size(), 0);
    EXPECT_EQ(empty_domain.empty(), true);
    EXPECT_EQ(empty_domain[0], lbound_x);
}

TEST(StridedDiscreteDomainTest, ConstructorFromStridedDiscreteDomains)
{
    DDomXY const dom_x_y(lbound_x_y, nelems_x_y, strides_x_y);
    DDomZ const dom_z(lbound_z, nelems_z, strides_z);
    DDomXYZ const dom_x_y_z(dom_z, dom_x_y);
    EXPECT_EQ(dom_x_y_z.front(), DElemXYZ(lbound_x, lbound_y, lbound_z));
    EXPECT_EQ(dom_x_y_z.extents(), DVectXYZ(nelems_x, nelems_y, nelems_z));
}

TEST(StridedDiscreteDomainTest, ConstructorFromStridedDiscreteDomainsWith0D)
{
    ddc::StridedDiscreteDomain<> const dom_0d;
    DDomXY const dom_x_y(lbound_x_y, nelems_x_y, strides_x_y);
    DDomZ const dom_z(lbound_z, nelems_z, strides_z);

    DDomXYZ const dom_x_y_z(dom_z, dom_0d, dom_x_y);
    EXPECT_EQ(dom_x_y_z.front(), DElemXYZ(lbound_x, lbound_y, lbound_z));
    EXPECT_EQ(dom_x_y_z.extents(), DVectXYZ(nelems_x, nelems_y, nelems_z));
    EXPECT_EQ(dom_x_y_z.strides(), DVectXYZ(strides_x, strides_y, strides_z));

    DDomXY const dom_x_y_bis(dom_0d, dom_x_y);
    EXPECT_EQ(dom_x_y_bis, dom_x_y);
}

TEST(StridedDiscreteDomainTest, EmptyDomain)
{
    DDomXY const dom_x_y = DDomXY();
    EXPECT_EQ(dom_x_y.extents(), DVectXY(0, 0));
    EXPECT_EQ(dom_x_y.size(), 0);
    EXPECT_TRUE(dom_x_y.empty());
}

TEST(StridedDiscreteDomainTest, CompareSameDomains)
{
    DDomXY const dom_x_y_1(lbound_x_y, nelems_x_y, strides_x_y);
    DDomXY const dom_x_y_2(dom_x_y_1);
    EXPECT_TRUE(dom_x_y_1 == dom_x_y_2);
    EXPECT_TRUE(dom_x_y_1 == DDomYX(dom_x_y_2));
    EXPECT_FALSE(dom_x_y_1 != dom_x_y_2);
    EXPECT_FALSE(dom_x_y_1 != DDomYX(dom_x_y_2));
}

TEST(StridedDiscreteDomainTest, CompareDifferentDomains)
{
    DDomXY const dom_x_y_1(lbound_x_y + DVectXY(0, 1), DVectXY(1, 2), strides_x_y);
    DDomXY const dom_x_y_2(lbound_x_y + DVectXY(0, 1), DVectXY(3, 4), strides_x_y);
    DDomXY const dom_x_y_3(lbound_x_y + DVectXY(2, 3), DVectXY(1, 2), strides_x_y);
    DDomXY const dom_x_y_4(lbound_x_y + DVectXY(2, 3), DVectXY(1, 2), DVectXY(1, 2));
    EXPECT_FALSE(dom_x_y_1 == dom_x_y_2);
    EXPECT_FALSE(dom_x_y_1 == DDomYX(dom_x_y_2));
    EXPECT_TRUE(dom_x_y_1 != dom_x_y_2);
    EXPECT_TRUE(dom_x_y_1 != DDomYX(dom_x_y_2));

    EXPECT_FALSE(dom_x_y_1 == dom_x_y_3);
    EXPECT_FALSE(dom_x_y_1 == DDomYX(dom_x_y_3));
    EXPECT_TRUE(dom_x_y_1 != dom_x_y_3);
    EXPECT_TRUE(dom_x_y_1 != DDomYX(dom_x_y_3));

    EXPECT_FALSE(dom_x_y_2 == dom_x_y_3);
    EXPECT_FALSE(dom_x_y_2 == DDomYX(dom_x_y_3));
    EXPECT_TRUE(dom_x_y_2 != dom_x_y_3);
    EXPECT_TRUE(dom_x_y_2 != DDomYX(dom_x_y_3));

    EXPECT_FALSE(dom_x_y_3 == dom_x_y_4);
    EXPECT_FALSE(dom_x_y_3 == DDomYX(dom_x_y_4));
    EXPECT_TRUE(dom_x_y_3 != dom_x_y_4);
    EXPECT_TRUE(dom_x_y_3 != DDomYX(dom_x_y_4));
}

TEST(StridedDiscreteDomainTest, CompareEmptyDomains)
{
    DDomXY const dom_x_y_1(lbound_x_y + DVectXY(4, 1), DVectXY(0, 0), strides_x_y);
    DDomXY const dom_x_y_2(lbound_x_y + DVectXY(3, 9), DVectXY(0, 0), strides_x_y);
    DDomXY const dom_x_y_3(lbound_x_y, nelems_x_y, strides_x_y);
    EXPECT_TRUE(dom_x_y_1.empty());
    EXPECT_TRUE(dom_x_y_2.empty());
    EXPECT_FALSE(dom_x_y_3.empty());

    EXPECT_TRUE(dom_x_y_1 == dom_x_y_2);
    EXPECT_FALSE(dom_x_y_1 != dom_x_y_2);

    EXPECT_FALSE(dom_x_y_1 == dom_x_y_3);
    EXPECT_TRUE(dom_x_y_1 != dom_x_y_3);
}

TEST(StridedDiscreteDomainTest, RangeFor)
{
    DDomX const dom(lbound_x, nelems_x, strides_x);
    DElemX ii = lbound_x;
    for (DElemX const ix : dom) {
        EXPECT_LE(lbound_x, ix);
        EXPECT_EQ(ix, ii);
        EXPECT_LE(ix, ubound_x);
        ii += strides_x;
    }
}

TEST(StridedDiscreteDomainTest, DiffEmpty)
{
    DDomX const dom_x = DDomX();
    ddc::remove_dims_of_t<DDomX, DDimX> const subdomain1 = ddc::remove_dims_of(dom_x, dom_x);
    ddc::remove_dims_of_t<DDomX, DDimX> const subdomain2 = ddc::remove_dims_of<DDimX>(dom_x);
    EXPECT_EQ(subdomain1, ddc::StridedDiscreteDomain<>());
    EXPECT_EQ(subdomain2, ddc::StridedDiscreteDomain<>());
}

TEST(StridedDiscreteDomainTest, Diff)
{
    DDomX const dom_x = DDomX();
    DDomXY const dom_x_y = DDomXY();
    DDomZY const dom_z_y = DDomZY();
    ddc::remove_dims_of_t<DDomX, DDimZ, DDimY> const subdomain1
            = ddc::remove_dims_of(dom_x_y, dom_z_y);
    ddc::remove_dims_of_t<DDomX, DDimZ, DDimY> const subdomain2
            = ddc::remove_dims_of<DDimZ, DDimY>(dom_x_y);
    EXPECT_EQ(subdomain1, dom_x);
    EXPECT_EQ(subdomain2, dom_x);
}

TEST(StridedDiscreteDomainTest, Replace)
{
    DDomXY const dom_x_y(lbound_x_y, nelems_x_y, strides_x_y);
    DDomZ const dom_z(lbound_z, nelems_z, strides_z);
    DDomXZ const dom_x_z(lbound_x_z, nelems_x_z, strides_x_z);
    ddc::replace_dim_of_t<DDomXY, DDimY, DDimZ> const subdomain
            = ddc::replace_dim_of<DDimY, DDimZ>(dom_x_y, dom_z);
    EXPECT_EQ(subdomain, dom_x_z);
}


TEST(StridedDiscreteDomainTest, TakeFirst)
{
    DDomXY const dom_x_y(lbound_x_y, nelems_x_y, strides_x_y);
    EXPECT_EQ(
            dom_x_y.take_first(DVectXY(1, 4)),
            DDomXY(dom_x_y.front(), DVectXY(1, 4), strides_x_y));
}

TEST(StridedDiscreteDomainTest, TakeLast)
{
    DDomXY const dom_x_y(lbound_x_y, nelems_x_y, strides_x_y);
    EXPECT_EQ(
            dom_x_y.take_last(DVectXY(1, 4)),
            DDomXY(dom_x_y.front() + ddc::prod(dom_x_y.extents() - DVectXY(1, 4), strides_x_y),
                   DVectXY(1, 4),
                   strides_x_y));
}

TEST(StridedDiscreteDomainTest, RemoveFirst)
{
    DDomXY const dom_x_y(lbound_x_y, nelems_x_y, strides_x_y);
    EXPECT_EQ(
            dom_x_y.remove_first(DVectXY(1, 4)),
            DDomXY(dom_x_y.front() + ddc::prod(DVectXY(1, 4), strides_x_y),
                   dom_x_y.extents() - DVectXY(1, 4),
                   strides_x_y));
}

TEST(StridedDiscreteDomainTest, RemoveLast)
{
    DDomXY const dom_x_y(lbound_x_y, nelems_x_y, strides_x_y);
    EXPECT_EQ(
            dom_x_y.remove_last(DVectXY(1, 4)),
            DDomXY(dom_x_y.front(), dom_x_y.extents() - DVectXY(1, 4), strides_x_y));
}

TEST(StridedDiscreteDomainTest, Remove)
{
    DDomXY const dom_x_y(lbound_x_y, nelems_x_y, strides_x_y);
    EXPECT_EQ(
            dom_x_y.remove(DVectXY(1, 4), DVectXY(1, 1)),
            DDomXY(dom_x_y.front() + prod(DVectXY(1, 4), strides_x_y),
                   dom_x_y.extents() - DVectXY(2, 5),
                   strides_x_y));
}

TEST(StridedDiscreteDomainTest, Contains)
{
    DDomXY const dom_x_y(lbound_x_y + DVectXY(1, 1), nelems_x_y, strides_x_y);
    EXPECT_TRUE(dom_x_y.contains(dom_x_y.front()));
    EXPECT_FALSE(dom_x_y.contains(dom_x_y.front() - DVectXY(1, 1)));
    EXPECT_FALSE(dom_x_y.contains(dom_x_y.back() + DVectXY(1, 1)));
    EXPECT_FALSE(dom_x_y.contains(dom_x_y.front() + DVectXY(1, 1)));
}

TEST(StridedDiscreteDomainTest, DistanceFromFront)
{
    DDomXY const dom_x_y(lbound_x_y, nelems_x_y, strides_x_y);
    EXPECT_EQ(dom_x_y.distance_from_front(lbound_x_y), DVectXY(0, 0));
}

TEST(StridedDiscreteDomainTest, Transpose3DConstructor)
{
    DDomX const dom_x(lbound_x, nelems_x, strides_x);
    DDomY const dom_y(lbound_y, nelems_y, strides_y);
    DDomZ const dom_z(lbound_z, nelems_z, strides_z);
    DDomXYZ const dom_x_y_z(dom_x, dom_y, dom_z);
    DDomZYX const dom_z_y_x(dom_x_y_z);
    EXPECT_EQ(DElemX(dom_x_y_z.front()), DElemX(dom_z_y_x.front()));
    EXPECT_EQ(DElemY(dom_x_y_z.front()), DElemY(dom_z_y_x.front()));
    EXPECT_EQ(DElemZ(dom_x_y_z.front()), DElemZ(dom_z_y_x.front()));
    EXPECT_EQ(DElemX(dom_x_y_z.back()), DElemX(dom_z_y_x.back()));
    EXPECT_EQ(DElemY(dom_x_y_z.back()), DElemY(dom_z_y_x.back()));
    EXPECT_EQ(DElemZ(dom_x_y_z.back()), DElemZ(dom_z_y_x.back()));
}

TEST(StridedDiscreteDomainTest, Select)
{
    DDomX const dom_x(lbound_x, nelems_x, strides_x);
    DDomY const dom_y(lbound_y, nelems_y, strides_y);
    DDomXY const dom_x_y(dom_x, dom_y);
    EXPECT_EQ(ddc::select<DDimX>(dom_x_y), dom_x);
    EXPECT_EQ(ddc::select<DDimY>(dom_x_y), dom_y);
}

void TestDeviceForEachStritedSerialDevice1D(
        ddc::ChunkSpan<
                int,
                DDomX,
                Kokkos::layout_right,
                Kokkos::DefaultExecutionSpace::memory_space> view)
{
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            DDom0D(),
            KOKKOS_LAMBDA(DElem0D) {
                ddc::device_for_each(view.domain(), [=](DElemX const ix) { view(ix) = 1; });
            });
}

TEST(DeviceForEachStritedSerialDevice, OneDimension)
{
    DDomX const dom(lbound_x, nelems_x, strides_x);
    Kokkos::View<int*, Kokkos::LayoutRight, Kokkos::DefaultExecutionSpace> const
            storage("", dom.size());
    ddc::ChunkSpan<
            int,
            DDomX,
            Kokkos::layout_right,
            Kokkos::DefaultExecutionSpace::memory_space> const view(storage.data(), dom);
    TestDeviceForEachStritedSerialDevice1D(view);
    EXPECT_EQ(ddc::testing::count(Kokkos::DefaultExecutionSpace(), storage, 1), dom.size());
}

void TestDeviceForEachStritedSerialDevice2D(
        ddc::ChunkSpan<
                int,
                DDomXY,
                Kokkos::layout_right,
                Kokkos::DefaultExecutionSpace::memory_space> view)
{
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            DDom0D(),
            KOKKOS_LAMBDA(DElem0D) {
                ddc::device_for_each(view.domain(), [=](DElemXY const ixy) { view(ixy) = 1; });
            });
}

TEST(DeviceForEachStritedSerialDevice, TwoDimensions)
{
    DDomXY const dom(lbound_x_y, nelems_x_y, strides_x_y);
    Kokkos::View<int*, Kokkos::LayoutRight, Kokkos::DefaultExecutionSpace> const
            storage("", dom.size());
    ddc::ChunkSpan<
            int,
            DDomXY,
            Kokkos::layout_right,
            Kokkos::DefaultExecutionSpace::memory_space> const view(storage.data(), dom);
    TestDeviceForEachStritedSerialDevice2D(view);
    EXPECT_EQ(ddc::testing::count(Kokkos::DefaultExecutionSpace(), storage, 1), dom.size());
}

int TestDeviceTransformReduceStrided(
        ddc::ChunkSpan<
                int,
                DDomXY,
                Kokkos::layout_right,
                Kokkos::DefaultExecutionSpace::memory_space> chunk)
{
    Kokkos::View<int, Kokkos::LayoutRight, Kokkos::DefaultExecutionSpace> const count("");
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            DDom0D(),
            KOKKOS_LAMBDA(DElem0D) {
                count() = ddc::
                        device_transform_reduce(chunk.domain(), 0, ddc::reducer::sum<int>(), chunk);
            });
    Kokkos::fence();
    auto const count_host = Kokkos::create_mirror_view(count);
    Kokkos::deep_copy(count_host, count);
    return count_host();
}

TEST(DeviceTransformReduceStrided, TwoDimensions)
{
    DDomXY const dom(lbound_x_y, nelems_x_y, strides_x_y);
    Kokkos::View<int*, Kokkos::LayoutRight, Kokkos::DefaultExecutionSpace> const
            storage("", dom.size());
    Kokkos::deep_copy(storage, 1);
    ddc::ChunkSpan<
            int,
            DDomXY,
            Kokkos::layout_right,
            Kokkos::DefaultExecutionSpace::memory_space> const chunk(storage.data(), dom);
    EXPECT_EQ(TestDeviceTransformReduceStrided(chunk), dom.size());
}

TEST(StridedDiscreteDomainTest, Print)
{
    {
        std::stringstream ss;
        ss << ddc::StridedDiscreteDomain<>();
        EXPECT_EQ(ss.str(), "StridedDiscreteDomain(front=(), back=(), strides=())");
    }
    {
        std::stringstream ss;
        ss << DDomX(lbound_x, nelems_x, strides_x);
        EXPECT_EQ(ss.str(), "StridedDiscreteDomain(front=(0), back=(20), strides=(10))");
    }
    {
        std::stringstream ss;
        ss << DDomXY(lbound_x_y, nelems_x_y, strides_x_y);
        EXPECT_EQ(
                ss.str(),
                "StridedDiscreteDomain(front=(0, 0), back=(20, 110), strides=(10, 10))");
    }
}

TEST(StridedDiscreteDomainTest, PrintFrontAndBackOnly)
{
    // Even for a large domain, only the front and back elements are printed
    DDomXY const dom_x_y(lbound_x_y + DVectXY(1, 2), DVectXY(1000, 2000), DVectXY(2, 3));
    std::stringstream ss;
    ss << dom_x_y;
    EXPECT_EQ(ss.str(), "StridedDiscreteDomain(front=(1, 2), back=(1999, 5999), strides=(2, 3))");
}

TEST(StridedDiscreteDomainTest, PrintDimensionOrder)
{
    DDomXY const dom_x_y(lbound_x_y + DVectXY(1, 2), DVectXY(3, 4), DVectXY(2, 3));
    std::stringstream ss;
    ss << DDomYX(dom_x_y);
    EXPECT_EQ(ss.str(), "StridedDiscreteDomain(front=(2, 1), back=(11, 5), strides=(3, 2))");
}

TEST(StridedDiscreteDomainTest, PrintEmpty)
{
    std::stringstream ss;
    ss << DDomX(lbound_x, DVectX(0), DVectX(0));
    EXPECT_EQ(ss.str(), "StridedDiscreteDomain(empty)");
}
