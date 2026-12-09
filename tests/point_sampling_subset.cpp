// Copyright (C) The DDC development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT

#include <vector>

#include <ddc/ddc.hpp>

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

inline namespace anonymous_namespace_workaround_point_sampling_subset_cpp {

struct DimX
{
};

// Break points: {0, 1, 2, 3}
struct DDimBreakPoints : ddc::NonUniformPointSampling<DimX>
{
};

// Interpolation points: {0, 0.5, 1, 1.5, 2, 2.5, 3}
struct DDimInterpPoints : ddc::NonUniformPointSampling<DimX>
{
};

// Uniform points: {0, 1, 2, 3, 4}
struct DDimUniform : ddc::UniformPointSampling<DimX>
{
};

// Points close to break points: {1 + 1e-10, 2}
struct DDimPerturbed : ddc::NonUniformPointSampling<DimX>
{
};

struct DDimPeriodic : ddc::PeriodicSampling<DimX>
{
};

template <class DDim>
ddc::DiscreteDomain<DDim> init_non_uniform(std::vector<ddc::Coordinate<DimX>> const& points)
{
    if (!ddc::is_discrete_space_initialized<DDim>()) {
        ddc::init_discrete_space<DDim>(DDim::template init<DDim>(points));
    }
    return ddc::DiscreteDomain<
            DDim>(ddc::discrete_space<DDim>().front(), ddc::DiscreteVector<DDim>(points.size()));
}

ddc::DiscreteDomain<DDimBreakPoints> break_points()
{
    return init_non_uniform<DDimBreakPoints>({
            ddc::Coordinate<DimX>(0.),
            ddc::Coordinate<DimX>(1.),
            ddc::Coordinate<DimX>(2.),
            ddc::Coordinate<DimX>(3.),
    });
}

ddc::DiscreteDomain<DDimInterpPoints> interp_points()
{
    return init_non_uniform<DDimInterpPoints>({
            ddc::Coordinate<DimX>(0.),
            ddc::Coordinate<DimX>(0.5),
            ddc::Coordinate<DimX>(1.),
            ddc::Coordinate<DimX>(1.5),
            ddc::Coordinate<DimX>(2.),
            ddc::Coordinate<DimX>(2.5),
            ddc::Coordinate<DimX>(3.),
    });
}

ddc::DiscreteDomain<DDimPerturbed> perturbed_points()
{
    return init_non_uniform<DDimPerturbed>(
            {ddc::Coordinate<DimX>(1. + 1e-10), ddc::Coordinate<DimX>(2.)});
}

ddc::DiscreteDomain<DDimUniform> uniform_points()
{
    ddc::DiscreteVector<DDimUniform> const n(5);
    if (!ddc::is_discrete_space_initialized<DDimUniform>()) {
        ddc::init_discrete_space<DDimUniform>(
                DDimUniform::init<
                        DDimUniform>(ddc::Coordinate<DimX>(0.), ddc::Coordinate<DimX>(4.), n));
    }
    return {ddc::discrete_space<DDimUniform>().front(), n};
}

} // namespace anonymous_namespace_workaround_point_sampling_subset_cpp

TEST(PointSamplingSubset, Subset)
{
    ddc::DiscreteDomain<DDimBreakPoints> const break_pts = break_points();
    ddc::DiscreteDomain<DDimInterpPoints> const interp_pts = interp_points();
    EXPECT_EQ(ddc::find_first_point_not_in(break_pts, interp_pts), break_pts.end());
    EXPECT_TRUE(ddc::points_are_subset_of(break_pts, interp_pts));
}

TEST(PointSamplingSubset, SameDomain)
{
    ddc::DiscreteDomain<DDimInterpPoints> const interp_pts = interp_points();
    EXPECT_TRUE(ddc::points_are_subset_of(interp_pts, interp_pts));
    EXPECT_TRUE(ddc::points_are_subset_of(interp_pts, interp_pts, 0.));
}

TEST(PointSamplingSubset, SubDomainOfSameSampling)
{
    ddc::DiscreteDomain<DDimInterpPoints> const interp_pts = interp_points();
    ddc::DiscreteDomain<DDimInterpPoints> const inner
            = interp_pts
                      .remove(ddc::DiscreteVector<DDimInterpPoints>(1),
                              ddc::DiscreteVector<DDimInterpPoints>(1));
    EXPECT_TRUE(ddc::points_are_subset_of(inner, interp_pts));
    EXPECT_EQ(*ddc::find_first_point_not_in(interp_pts, inner), interp_pts.front());
}

TEST(PointSamplingSubset, MissingInTheMiddle)
{
    ddc::DiscreteDomain<DDimBreakPoints> const break_pts = break_points();
    ddc::DiscreteDomain<DDimInterpPoints> const interp_pts = interp_points();
    auto const it = ddc::find_first_point_not_in(interp_pts, break_pts);
    ASSERT_NE(it, interp_pts.end());
    EXPECT_EQ(*it, interp_pts.front() + 1);
    EXPECT_DOUBLE_EQ(ddc::coordinate(*it), 0.5);
    EXPECT_FALSE(ddc::points_are_subset_of(interp_pts, break_pts));
}

TEST(PointSamplingSubset, MissingAtTheEnd)
{
    // {0, 1, 2, 3, 4} vs {0, 0.5, 1, 1.5, 2, 2.5, 3}
    ddc::DiscreteDomain<DDimUniform> const uniform_pts = uniform_points();
    ddc::DiscreteDomain<DDimInterpPoints> const interp_pts = interp_points();
    auto const it = ddc::find_first_point_not_in(uniform_pts, interp_pts);
    ASSERT_NE(it, uniform_pts.end());
    EXPECT_EQ(*it, uniform_pts.back());
    EXPECT_FALSE(ddc::points_are_subset_of(uniform_pts, interp_pts));
    // Without the last point it is a subset
    EXPECT_TRUE(
            ddc::points_are_subset_of(
                    uniform_pts.remove_last(ddc::DiscreteVector<DDimUniform>(1)),
                    interp_pts));
}

TEST(PointSamplingSubset, MissingAtTheBeginning)
{
    // {0, 1, 2, 3} vs {1, 2, 3, 4}
    ddc::DiscreteDomain<DDimBreakPoints> const break_pts = break_points();
    ddc::DiscreteDomain<DDimUniform> const uniform_pts = uniform_points();
    ddc::DiscreteDomain<DDimUniform> const shifted_pts
            = uniform_pts.remove_first(ddc::DiscreteVector<DDimUniform>(1));
    EXPECT_EQ(*ddc::find_first_point_not_in(break_pts, shifted_pts), break_pts.front());
    EXPECT_FALSE(ddc::points_are_subset_of(break_pts, shifted_pts));
    EXPECT_TRUE(ddc::points_are_subset_of(break_pts, uniform_pts));
}

TEST(PointSamplingSubset, EmptyDomains)
{
    ddc::DiscreteDomain<DDimBreakPoints> const break_pts = break_points();
    ddc::DiscreteDomain<DDimInterpPoints> const interp_pts = interp_points();
    ddc::DiscreteDomain<DDimBreakPoints> const empty_break_pts
            = break_pts.take_first(ddc::DiscreteVector<DDimBreakPoints>(0));
    ddc::DiscreteDomain<DDimInterpPoints> const empty_interp_pts
            = interp_pts.take_first(ddc::DiscreteVector<DDimInterpPoints>(0));
    // An empty domain is a subset of any domain
    EXPECT_EQ(ddc::find_first_point_not_in(empty_break_pts, interp_pts), empty_break_pts.end());
    EXPECT_TRUE(ddc::points_are_subset_of(empty_break_pts, interp_pts));
    EXPECT_TRUE(ddc::points_are_subset_of(empty_break_pts, empty_interp_pts));
    // A non-empty domain is not a subset of an empty domain
    EXPECT_EQ(ddc::find_first_point_not_in(break_pts, empty_interp_pts), break_pts.begin());
    EXPECT_FALSE(ddc::points_are_subset_of(break_pts, empty_interp_pts));
}

TEST(PointSamplingSubset, Tolerance)
{
    // {1 + 1e-10, 2} vs {0, 1, 2, 3}
    ddc::DiscreteDomain<DDimPerturbed> const perturbed_pts = perturbed_points();
    ddc::DiscreteDomain<DDimBreakPoints> const break_pts = break_points();
    EXPECT_EQ(*ddc::find_first_point_not_in(perturbed_pts, break_pts), perturbed_pts.front());
    EXPECT_FALSE(ddc::points_are_subset_of(perturbed_pts, break_pts));
    EXPECT_FALSE(ddc::points_are_subset_of(perturbed_pts, break_pts, 1e-11));
    EXPECT_TRUE(ddc::points_are_subset_of(perturbed_pts, break_pts, 1e-9));
    EXPECT_TRUE(
            ddc::points_are_subset_of(
                    break_pts.remove_first(ddc::DiscreteVector<DDimBreakPoints>(1))
                            .take_first(ddc::DiscreteVector<DDimBreakPoints>(2)),
                    perturbed_pts,
                    1e-9));
}

TEST(PointSamplingSubset, StridedDomain)
{
    ddc::DiscreteDomain<DDimBreakPoints> const break_pts = break_points();
    ddc::DiscreteDomain<DDimInterpPoints> const interp_pts = interp_points();
    // Every other interpolation point: {0, 1, 2, 3}
    ddc::StridedDiscreteDomain<DDimInterpPoints> const even_pts(
            interp_pts.front(),
            ddc::DiscreteVector<DDimInterpPoints>(4),
            ddc::DiscreteVector<DDimInterpPoints>(2));
    EXPECT_TRUE(ddc::points_are_subset_of(even_pts, break_pts));
    EXPECT_TRUE(ddc::points_are_subset_of(break_pts, even_pts));
    EXPECT_TRUE(ddc::points_are_subset_of(even_pts, interp_pts));
    // The other interpolation points: {0.5, 1.5, 2.5}
    ddc::StridedDiscreteDomain<DDimInterpPoints> const
            odd_pts(interp_pts.front() + 1,
                    ddc::DiscreteVector<DDimInterpPoints>(3),
                    ddc::DiscreteVector<DDimInterpPoints>(2));
    EXPECT_EQ(ddc::find_first_point_not_in(odd_pts, break_pts), odd_pts.begin());
    EXPECT_EQ(*ddc::find_first_point_not_in(interp_pts, odd_pts), interp_pts.front());
    EXPECT_EQ(ddc::find_first_point_not_in(even_pts, odd_pts), even_pts.begin());
}

TEST(PointSamplingSubset, SparseDomain)
{
    ddc::DiscreteDomain<DDimBreakPoints> const break_pts = break_points();
    ddc::DiscreteDomain<DDimInterpPoints> const interp_pts = interp_points();
    // Sparse selection of interpolation points: {0, 1, 2.5}
    Kokkos::View<ddc::DiscreteElement<DDimInterpPoints>*, Kokkos::SharedSpace> const
            view("view", 3);
    view(0) = interp_pts.front();
    view(1) = interp_pts.front() + 2;
    view(2) = interp_pts.front() + 5;
    ddc::SparseDiscreteDomain<DDimInterpPoints> const sparse_pts(view);
    EXPECT_TRUE(ddc::points_are_subset_of(sparse_pts, interp_pts));
    auto const it = ddc::find_first_point_not_in(sparse_pts, break_pts);
    ASSERT_NE(it, sparse_pts.end());
    EXPECT_EQ(it - sparse_pts.begin(), 2);
    EXPECT_EQ(*ddc::find_first_point_not_in(break_pts, sparse_pts), break_pts.front() + 2);
    // A sparse domain compared with a strided domain: {0, 1, 2.5} vs {0, 1, 2, 3}
    ddc::StridedDiscreteDomain<DDimInterpPoints> const even_pts(
            interp_pts.front(),
            ddc::DiscreteVector<DDimInterpPoints>(4),
            ddc::DiscreteVector<DDimInterpPoints>(2));
    EXPECT_EQ(ddc::find_first_point_not_in(sparse_pts, even_pts) - sparse_pts.begin(), 2);
    EXPECT_FALSE(ddc::points_are_subset_of(even_pts, sparse_pts));
}

TEST(PointSamplingSubset, SupportedDomains)
{
    EXPECT_TRUE(ddc::detail::sorted_point_sampling_domain<ddc::DiscreteDomain<DDimInterpPoints>>);
    EXPECT_TRUE(
            ddc::detail::sorted_point_sampling_domain<
                    ddc::StridedDiscreteDomain<DDimInterpPoints>>);
    EXPECT_TRUE(ddc::detail::sorted_point_sampling_domain<ddc::SparseDiscreteDomain<DDimUniform>>);
    // Multi-dimensional domains are not supported
    EXPECT_FALSE((ddc::detail::sorted_point_sampling_domain<
                  ddc::DiscreteDomain<DDimInterpPoints, DDimUniform>>));
    EXPECT_FALSE((ddc::detail::sorted_point_sampling_domain<ddc::DiscreteDomain<>>));
    // Periodic samplings are not sorted
    EXPECT_FALSE((ddc::detail::sorted_point_sampling_domain<ddc::DiscreteDomain<DDimPeriodic>>));
}
