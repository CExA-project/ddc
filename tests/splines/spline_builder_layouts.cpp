// Copyright (C) The DDC development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT

#include <cstddef>
#include <optional>
#include <type_traits>

#include <ddc/ddc.hpp>
#include <ddc/kernels/splines.hpp>

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

inline namespace anonymous_namespace_workaround_spline_builder_layouts_cpp {

constexpr std::size_t s_degree = 3;
constexpr std::size_t s_ncells = 10;

struct DimX
{
};

struct DimY
{
};

struct BSplinesX : ddc::UniformBSplines<DimX, s_degree, true>
{
};

struct BSplinesY : ddc::UniformBSplines<DimY, s_degree, false>
{
};

struct DimZ
{
};

struct BSplinesZ : ddc::UniformBSplines<DimZ, s_degree, false>
{
};

using GrevillePointsX = ddc::GrevilleInterpolationPoints<
        BSplinesX,
        ddc::SplineBuilderClosure::PERIODIC,
        ddc::SplineBuilderClosure::PERIODIC>;

using GrevillePointsY = ddc::GrevilleInterpolationPoints<
        BSplinesY,
        ddc::SplineBuilderClosure::GREVILLE,
        ddc::SplineBuilderClosure::GREVILLE>;

using GrevillePointsZ = ddc::GrevilleInterpolationPoints<
        BSplinesZ,
        ddc::SplineBuilderClosure::HERMITE,
        ddc::SplineBuilderClosure::HERMITE>;

struct DDimX : GrevillePointsX::interpolation_discrete_dimension_type
{
};

struct DDimY : GrevillePointsY::interpolation_discrete_dimension_type
{
};

struct DDimZ : GrevillePointsZ::interpolation_discrete_dimension_type
{
};

struct DDimBatch : ddc::DiscreteDimension
{
};

template <class BSplines>
constexpr ddc::SplineBuilderClosure s_closure
        = BSplines::is_periodic() ? ddc::SplineBuilderClosure::PERIODIC
                                  : ddc::SplineBuilderClosure::GREVILLE;

template <>
constexpr ddc::SplineBuilderClosure s_closure<BSplinesZ> = ddc::SplineBuilderClosure::HERMITE;

template <class ExecSpace, class MemorySpace, class BSplines, class DDim>
using Builder1D = ddc::SplineBuilder<
        ExecSpace,
        MemorySpace,
        BSplines,
        DDim,
        s_closure<BSplines>,
        s_closure<BSplines>,
        ddc::SplineSolver::LAPACK>;

void init_spaces()
{
    ddc::init_discrete_space<
            BSplinesX>(ddc::Coordinate<DimX>(0.), ddc::Coordinate<DimX>(1.), s_ncells);
    ddc::init_discrete_space<DDimX>(GrevillePointsX::get_sampling<DDimX>());
    ddc::init_discrete_space<
            BSplinesY>(ddc::Coordinate<DimY>(0.), ddc::Coordinate<DimY>(1.), s_ncells);
    ddc::init_discrete_space<DDimY>(GrevillePointsY::get_sampling<DDimY>());
    ddc::init_discrete_space<
            BSplinesZ>(ddc::Coordinate<DimZ>(0.), ddc::Coordinate<DimZ>(1.), s_ncells);
    ddc::init_discrete_space<DDimZ>(GrevillePointsZ::get_sampling<DDimZ>());
}

template <class DDim>
ddc::DiscreteDomain<DDim> interpolation_domain()
{
    if constexpr (std::is_same_v<DDim, DDimX>) {
        return GrevillePointsX::get_domain<DDimX>();
    } else if constexpr (std::is_same_v<DDim, DDimY>) {
        return GrevillePointsY::get_domain<DDimY>();
    } else {
        return GrevillePointsZ::get_domain<DDimZ>();
    }
}

// Batch domain [2, 6) inside a "large" batch domain [0, 8)
ddc::DiscreteDomain<DDimBatch> batch_domain()
{
    return {ddc::DiscreteElement<DDimBatch>(2), ddc::DiscreteVector<DDimBatch>(4)};
}

ddc::DiscreteDomain<DDimBatch> large_batch_domain()
{
    return {ddc::DiscreteElement<DDimBatch>(0), ddc::DiscreteVector<DDimBatch>(8)};
}

namespace detail {

// Factor contributed by one dimension: 1 + b for the batch dimension,
// cos(2*pi*x + b) for every other dimension.
template <class DDim>
KOKKOS_FUNCTION double fill_factor(
        ddc::DiscreteElement<DDim> const e,
        ddc::DiscreteElement<DDimBatch> const db)
{
    double const b = db.uid();
    if constexpr (std::is_same_v<DDim, DDimBatch>) {
        return 1. + b;
    } else {
        return Kokkos::cos(2 * Kokkos::numbers::pi * ddc::coordinate(e) + b);
    }
}

} // namespace detail

template <class ExecSpace, class Layout, class MemorySpace, class... DDims>
void fill_values(
        ExecSpace const& exec_space,
        ddc::ChunkSpan<double, ddc::DiscreteDomain<DDims...>, Layout, MemorySpace> const vals)
{
    static_assert(
            ddc::in_tags_v<DDimBatch, ddc::TypeSeq<DDims...>>,
            "The domain must contain the batch dimension DDimBatch");
    ddc::parallel_for_each(
            exec_space,
            vals.domain(),
            KOKKOS_LAMBDA(ddc::DiscreteElement<DDims...> const e) {
                ddc::DiscreteElement<DDimBatch> const db(e);
                double res = 1.;
                ((res *= detail::fill_factor(ddc::DiscreteElement<DDims>(e), db)), ...);
                vals(e) = res;
            });
}

template <class LhsSpan, class RhsSpan>
void expect_equal(LhsSpan const& lhs, RhsSpan const& rhs)
{
    // Contiguous copy of lhs, as ddc::create_mirror_view_and_copy requires a layout_right
    ddc::Chunk lhs_contiguous(
            lhs.domain(),
            ddc::KokkosAllocator<double, typename LhsSpan::memory_space>());
    ddc::parallel_deepcopy(lhs_contiguous.span_view(), lhs);
    auto const lhs_host = ddc::create_mirror_view_and_copy(lhs_contiguous.span_cview());
    auto const rhs_host = ddc::create_mirror_view_and_copy(rhs);
    ASSERT_EQ(lhs.domain(), rhs.domain());
    ddc::host_for_each(lhs.domain(), [&](auto const e) { EXPECT_EQ(lhs_host(e), rhs_host(e)); });
}

// The coefficients can be computed in a strided sub-span of a larger ChunkSpan,
// from values stored in a ChunkSpan with a different layout.
template <class ExecSpace, class MemorySpace, class BSplines, class DDim>
void TestSplineBuilderStridedSpans()
{
    ExecSpace const exec_space;
    init_spaces();

    ddc::DiscreteDomain<DDim, DDimBatch> const dom(interpolation_domain<DDim>(), batch_domain());
    ddc::DiscreteDomain<DDim, DDimBatch> const
            large_dom(ddc::DiscreteDomain<DDim>(dom), large_batch_domain());

    Builder1D<ExecSpace, MemorySpace, BSplines, DDim> const builder(dom);

    ddc::Chunk vals_alloc(dom, ddc::KokkosAllocator<double, MemorySpace>());
    fill_values(exec_space, vals_alloc.span_view());

    ddc::Chunk spline_ref_alloc(
            builder.batched_spline_domain(dom),
            ddc::KokkosAllocator<double, MemorySpace>());
    builder(spline_ref_alloc.span_view(), vals_alloc.span_cview());

    // Strided coefficients, contiguous values
    ddc::Chunk large_spline_alloc(
            builder.batched_spline_domain(large_dom),
            ddc::KokkosAllocator<double, MemorySpace>());
    auto const spline_strided = large_spline_alloc[batch_domain()];
    static_assert(
            std::is_same_v<typename decltype(spline_strided)::layout_type, Kokkos::layout_stride>);
    builder(spline_strided, vals_alloc.span_cview());
    expect_equal(spline_strided, spline_ref_alloc.span_cview());

    // Contiguous coefficients, strided values
    ddc::Chunk large_vals_alloc(large_dom, ddc::KokkosAllocator<double, MemorySpace>());
    auto const vals_strided = large_vals_alloc[batch_domain()];
    static_assert(
            std::is_same_v<typename decltype(vals_strided)::layout_type, Kokkos::layout_stride>);
    ddc::parallel_deepcopy(exec_space, vals_strided, vals_alloc.span_cview());
    ddc::Chunk spline_alloc(
            builder.batched_spline_domain(dom),
            ddc::KokkosAllocator<double, MemorySpace>());
    builder(spline_alloc.span_view(), vals_strided.span_cview());
    expect_equal(spline_alloc.span_cview(), spline_ref_alloc.span_cview());
}

// The values can be written directly into the coefficients and the spline built in place.
template <class ExecSpace, class MemorySpace, class BSplines, class DDim>
void TestSplineBuilderInPlace()
{
    ExecSpace const exec_space;
    init_spaces();

    ddc::DiscreteDomain<DDim, DDimBatch> const dom(interpolation_domain<DDim>(), batch_domain());

    Builder1D<ExecSpace, MemorySpace, BSplines, DDim> const builder(dom);

    ddc::Chunk vals_alloc(dom, ddc::KokkosAllocator<double, MemorySpace>());
    fill_values(exec_space, vals_alloc.span_view());

    ddc::Chunk spline_ref_alloc(
            builder.batched_spline_domain(dom),
            ddc::KokkosAllocator<double, MemorySpace>());
    builder(spline_ref_alloc.span_view(), vals_alloc.span_cview());

    ddc::Chunk spline_alloc(
            builder.batched_spline_domain(dom),
            ddc::KokkosAllocator<double, MemorySpace>());
    auto const vals_in_spline = builder.vals_span_in_spline(spline_alloc.span_view());
    ASSERT_EQ(vals_in_spline.domain(), dom);
    fill_values(exec_space, vals_in_spline);
    builder(spline_alloc.span_view());
    expect_equal(spline_alloc.span_cview(), spline_ref_alloc.span_cview());
}

// In-place build with Hermite closure relations, in a strided sub-span of a larger ChunkSpan, the
// derivatives being contiguous.
template <class ExecSpace, class MemorySpace>
void TestSplineBuilderInPlaceHermiteStrided()
{
    ExecSpace const exec_space;
    init_spaces();

    ddc::DiscreteDomain<DDimZ, DDimBatch> const dom(interpolation_domain<DDimZ>(), batch_domain());
    ddc::DiscreteDomain<DDimZ, DDimBatch> const
            large_dom(interpolation_domain<DDimZ>(), large_batch_domain());

    Builder1D<ExecSpace, MemorySpace, BSplinesZ, DDimZ> const builder(dom);

    ddc::Chunk vals_alloc(dom, ddc::KokkosAllocator<double, MemorySpace>());
    fill_values(exec_space, vals_alloc.span_view());

    ddc::Chunk derivs_xmin_alloc(
            builder.batched_derivs_xmin_domain(dom),
            ddc::KokkosAllocator<double, MemorySpace>());
    ddc::Chunk derivs_xmax_alloc(
            builder.batched_derivs_xmax_domain(dom),
            ddc::KokkosAllocator<double, MemorySpace>());
    ddc::ChunkSpan const derivs_xmin = derivs_xmin_alloc.span_view();
    ddc::ChunkSpan const derivs_xmax = derivs_xmax_alloc.span_view();
    ddc::parallel_for_each(
            exec_space,
            derivs_xmin.domain(),
            KOKKOS_LAMBDA(ddc::DiscreteElement<ddc::Deriv<DimZ>, DDimBatch> const e) {
                derivs_xmin(e) = 0.5 + ddc::DiscreteElement<DDimBatch>(e).uid();
                derivs_xmax(e) = -2. + ddc::DiscreteElement<DDimBatch>(e).uid();
            });

    ddc::Chunk spline_ref_alloc(
            builder.batched_spline_domain(dom),
            ddc::KokkosAllocator<double, MemorySpace>());
    builder(spline_ref_alloc.span_view(),
            vals_alloc.span_cview(),
            std::optional(derivs_xmin_alloc.span_cview()),
            std::optional(derivs_xmax_alloc.span_cview()));

    ddc::Chunk large_spline_alloc(
            builder.batched_spline_domain(large_dom),
            ddc::KokkosAllocator<double, MemorySpace>());
    auto const spline_strided = large_spline_alloc[batch_domain()];
    static_assert(
            std::is_same_v<typename decltype(spline_strided)::layout_type, Kokkos::layout_stride>);
    ddc::parallel_deepcopy(
            exec_space,
            builder.vals_span_in_spline(spline_strided),
            vals_alloc.span_cview());
    builder(spline_strided,
            std::optional(derivs_xmin_alloc.span_cview()),
            std::optional(derivs_xmax_alloc.span_cview()));
    expect_equal(spline_strided, spline_ref_alloc.span_cview());
}

// SplineBuilder2D gives exactly the same coefficients as two successive 1D builds.
template <
        class ExecSpace,
        class MemorySpace,
        class BSplines1,
        class BSplines2,
        class DDim1,
        class DDim2>
void TestSplineBuilder2DMatchesSuccessive1DBuilds()
{
    ExecSpace const exec_space;
    init_spaces();

    ddc::DiscreteDomain<DDim1, DDim2, DDimBatch> const
            dom(interpolation_domain<DDim1>(), interpolation_domain<DDim2>(), batch_domain());

    ddc::SplineBuilder2D<
            ExecSpace,
            MemorySpace,
            BSplines1,
            BSplines2,
            DDim1,
            DDim2,
            s_closure<BSplines1>,
            s_closure<BSplines1>,
            s_closure<BSplines2>,
            s_closure<BSplines2>,
            ddc::SplineSolver::LAPACK> const builder_2d(dom);
    Builder1D<ExecSpace, MemorySpace, BSplines1, DDim1> const builder_1(dom);
    Builder1D<ExecSpace, MemorySpace, BSplines2, DDim2> const builder_2(
            builder_1.batched_spline_domain(dom));

    ddc::Chunk vals_alloc(dom, ddc::KokkosAllocator<double, MemorySpace>());
    fill_values(exec_space, vals_alloc.span_view());

    ddc::Chunk spline1_alloc(
            builder_1.batched_spline_domain(dom),
            ddc::KokkosAllocator<double, MemorySpace>());
    builder_1(spline1_alloc.span_view(), vals_alloc.span_cview());
    ddc::Chunk spline_ref_alloc(
            builder_2.batched_spline_domain(spline1_alloc.domain()),
            ddc::KokkosAllocator<double, MemorySpace>());
    builder_2(spline_ref_alloc.span_view(), spline1_alloc.span_cview());

    ddc::Chunk spline_alloc(
            builder_2d.batched_spline_domain(dom),
            ddc::KokkosAllocator<double, MemorySpace>());
    builder_2d(spline_alloc.span_view(), vals_alloc.span_cview());
    expect_equal(spline_alloc.span_cview(), spline_ref_alloc.span_cview());
}

// With an empty batch, both overloads of operator() return without doing anything.
template <class ExecSpace, class MemorySpace, class BSplines, class DDim>
void TestSplineBuilderEmptyBatch()
{
    init_spaces();

    ddc::DiscreteDomain<DDim, DDimBatch> const
            dom(interpolation_domain<DDim>(),
                ddc::DiscreteDomain<DDimBatch>(
                        ddc::DiscreteElement<DDimBatch>(0),
                        ddc::DiscreteVector<DDimBatch>(0)));

    Builder1D<ExecSpace, MemorySpace, BSplines, DDim> const builder(dom);

    ddc::Chunk const vals_alloc(dom, ddc::KokkosAllocator<double, MemorySpace>());
    ddc::Chunk spline_alloc(
            builder.batched_spline_domain(dom),
            ddc::KokkosAllocator<double, MemorySpace>());
    EXPECT_NO_THROW(builder(spline_alloc.span_view(), vals_alloc.span_cview()));
    EXPECT_NO_THROW(builder(spline_alloc.span_view()));
}

} // namespace anonymous_namespace_workaround_spline_builder_layouts_cpp

TEST(SplineBuilderLayoutsHost, StridedSpansPeriodic)
{
    TestSplineBuilderStridedSpans<
            Kokkos::DefaultHostExecutionSpace,
            Kokkos::HostSpace,
            BSplinesX,
            DDimX>();
}

TEST(SplineBuilderLayoutsHost, StridedSpansNonPeriodic)
{
    TestSplineBuilderStridedSpans<
            Kokkos::DefaultHostExecutionSpace,
            Kokkos::HostSpace,
            BSplinesY,
            DDimY>();
}

TEST(SplineBuilderLayoutsDevice, StridedSpansPeriodic)
{
    TestSplineBuilderStridedSpans<
            Kokkos::DefaultExecutionSpace,
            Kokkos::DefaultExecutionSpace::memory_space,
            BSplinesX,
            DDimX>();
}

TEST(SplineBuilderLayoutsDevice, StridedSpansNonPeriodic)
{
    TestSplineBuilderStridedSpans<
            Kokkos::DefaultExecutionSpace,
            Kokkos::DefaultExecutionSpace::memory_space,
            BSplinesY,
            DDimY>();
}

TEST(SplineBuilderLayoutsHost, InPlacePeriodic)
{
    TestSplineBuilderInPlace<
            Kokkos::DefaultHostExecutionSpace,
            Kokkos::HostSpace,
            BSplinesX,
            DDimX>();
}

TEST(SplineBuilderLayoutsHost, InPlaceNonPeriodic)
{
    TestSplineBuilderInPlace<
            Kokkos::DefaultHostExecutionSpace,
            Kokkos::HostSpace,
            BSplinesY,
            DDimY>();
}

TEST(SplineBuilderLayoutsDevice, InPlacePeriodic)
{
    TestSplineBuilderInPlace<
            Kokkos::DefaultExecutionSpace,
            Kokkos::DefaultExecutionSpace::memory_space,
            BSplinesX,
            DDimX>();
}

TEST(SplineBuilderLayoutsDevice, InPlaceNonPeriodic)
{
    TestSplineBuilderInPlace<
            Kokkos::DefaultExecutionSpace,
            Kokkos::DefaultExecutionSpace::memory_space,
            BSplinesY,
            DDimY>();
}

TEST(SplineBuilderLayoutsHost, Builder2DNonPeriodicPeriodic)
{
    TestSplineBuilder2DMatchesSuccessive1DBuilds<
            Kokkos::DefaultHostExecutionSpace,
            Kokkos::HostSpace,
            BSplinesY,
            BSplinesX,
            DDimY,
            DDimX>();
}

TEST(SplineBuilderLayoutsHost, Builder2DPeriodicNonPeriodic)
{
    TestSplineBuilder2DMatchesSuccessive1DBuilds<
            Kokkos::DefaultHostExecutionSpace,
            Kokkos::HostSpace,
            BSplinesX,
            BSplinesY,
            DDimX,
            DDimY>();
}

TEST(SplineBuilderLayoutsDevice, Builder2DNonPeriodicPeriodic)
{
    TestSplineBuilder2DMatchesSuccessive1DBuilds<
            Kokkos::DefaultExecutionSpace,
            Kokkos::DefaultExecutionSpace::memory_space,
            BSplinesY,
            BSplinesX,
            DDimY,
            DDimX>();
}

TEST(SplineBuilderLayoutsDevice, Builder2DPeriodicNonPeriodic)
{
    TestSplineBuilder2DMatchesSuccessive1DBuilds<
            Kokkos::DefaultExecutionSpace,
            Kokkos::DefaultExecutionSpace::memory_space,
            BSplinesX,
            BSplinesY,
            DDimX,
            DDimY>();
}

TEST(SplineBuilderLayoutsHost, InPlaceHermiteStrided)
{
    TestSplineBuilderInPlaceHermiteStrided<Kokkos::DefaultHostExecutionSpace, Kokkos::HostSpace>();
}

TEST(SplineBuilderLayoutsDevice, InPlaceHermiteStrided)
{
    TestSplineBuilderInPlaceHermiteStrided<
            Kokkos::DefaultExecutionSpace,
            Kokkos::DefaultExecutionSpace::memory_space>();
}

TEST(SplineBuilderLayoutsHost, EmptyBatch)
{
    TestSplineBuilderEmptyBatch<
            Kokkos::DefaultHostExecutionSpace,
            Kokkos::HostSpace,
            BSplinesX,
            DDimX>();
}

TEST(SplineBuilderLayoutsDevice, EmptyBatch)
{
    TestSplineBuilderEmptyBatch<
            Kokkos::DefaultExecutionSpace,
            Kokkos::DefaultExecutionSpace::memory_space,
            BSplinesX,
            DDimX>();
}
