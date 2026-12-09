// Copyright (C) The DDC development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT

#pragma once

#include <limits>
#include <type_traits>

#include <Kokkos_Core.hpp>

#include "non_uniform_point_sampling.hpp"
#include "real_type.hpp"
#include "type_seq.hpp"
#include "uniform_point_sampling.hpp"

namespace ddc {

namespace detail {

/// A discrete dimension whose coordinates are sorted in increasing order.
template <class T>
concept sorted_point_sampling
        = ddc::concepts::uniform_point_sampling<T> || ddc::concepts::non_uniform_point_sampling<T>;

/// A one-dimensional domain of any kind defined on a sorted point sampling.
template <class T>
concept sorted_point_sampling_domain
        = (T::rank() == 1) && sorted_point_sampling<type_seq_element_t<0, to_type_seq_t<T>>>;

template <sorted_point_sampling_domain DDom>
using domain_ddim_t = type_seq_element_t<0, to_type_seq_t<DDom>>;

template <class DDom, class ODDom>
concept same_continuous_dimension = std::is_same_v<
        typename domain_ddim_t<DDom>::continuous_dimension_type,
        typename domain_ddim_t<ODDom>::continuous_dimension_type>;

} // namespace detail

/**
 * @brief Find the first point of `domain` whose coordinate does not match any coordinate of `other`.
 *
 * Two coordinates `x` and `y` are considered to match if `|x - y| <= tol`.
 * Both domains must be one-dimensional (`ddc::DiscreteDomain`, `ddc::StridedDiscreteDomain` or
 * `ddc::SparseDiscreteDomain`, possibly of different kinds) and defined on point samplings of the
 * same continuous dimension with sorted coordinates (`ddc::UniformPointSampling` or
 * `ddc::NonUniformPointSampling`). The elements of each domain are expected to be iterated in
 * increasing order (positive strides, sorted sparse elements), which allows a single pass over both
 * domains, i.e. a complexity of O(domain.size() + other.size()).
 *
 * @param domain The domain whose points are looked for in `other`.
 * @param other The domain in which the points of `domain` are looked for.
 * @param tol The absolute tolerance used to compare coordinates, must be non-negative.
 * @return An iterator to the first element of `domain` that has no match in `other`,
 * or `domain.end()` if all the points of `domain` are found in `other`.
 */
template <detail::sorted_point_sampling_domain DDom, detail::sorted_point_sampling_domain ODDom>
    requires(detail::same_continuous_dimension<DDom, ODDom>)
auto find_first_point_not_in(
        DDom const& domain,
        ODDom const& other,
        Real const tol = std::numeric_limits<Real>::epsilon()) -> decltype(domain.begin())
{
    assert(tol >= 0);
    auto other_it = other.begin();
    auto const other_end = other.end();
    for (auto it = domain.begin(); it != domain.end(); ++it) {
        Real const x = coordinate(*it);
        // Skip the points of `other` that are too small to match `x`
        while (other_it != other_end && Real(coordinate(*other_it)) < x - tol) {
            ++other_it;
        }
        if (other_it == other_end || Real(coordinate(*other_it)) > x + tol) {
            return it;
        }
        // `other_it` is not incremented as the next point of `domain` can not be smaller than `x`.
    }
    return domain.end();
}

/**
 * @brief Check whether all the points of `domain` match a point of `other`.
 *
 * Two coordinates `x` and `y` are considered to match if `|x - y| <= tol`.
 * See `ddc::find_first_point_not_in` for the requirements on the domains.
 *
 * @param domain The domain whose points are looked for in `other`.
 * @param other The domain in which the points of `domain` are looked for.
 * @param tol The absolute tolerance used to compare coordinates, must be non-negative.
 * @return true if every point of `domain` has a match in `other`, false otherwise.
 */
template <detail::sorted_point_sampling_domain DDom, detail::sorted_point_sampling_domain ODDom>
    requires(detail::same_continuous_dimension<DDom, ODDom>)
bool points_are_subset_of(
        DDom const& domain,
        ODDom const& other,
        Real const tol = std::numeric_limits<Real>::epsilon())
{
    return find_first_point_not_in(domain, other, tol) == domain.end();
}

} // namespace ddc
