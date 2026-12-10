<!--
Copyright (C) The DDC development team, see COPYRIGHT.md file

SPDX-License-Identifier: MIT
-->

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [UNRELEASED]

### Added

* Add `operator<<` for `ddc::DiscreteDomain` (front and back elements), `ddc::StridedDiscreteDomain` (front and back elements and strides) and `ddc::SparseDiscreteDomain` (extents and a non-exhaustive list of the elements of each dimension).
* Add an overload of `ddc::SplineBuilder::operator()` without the values, which builds the spline in place: the values must already be stored in the coefficients, in the sub-span given by the new `ddc::SplineBuilder::vals_span_in_spline()`.
* Add `ddc::SparseDiscreteDomainIterator`, the iterator type of one-dimensional `ddc::SparseDiscreteDomain`.
* Add `ddc::find_first_point_not_in` and `ddc::points_are_subset_of` to check whether the points of a one-dimensional domain (`ddc::DiscreteDomain`, `ddc::StridedDiscreteDomain` or `ddc::SparseDiscreteDomain`) based on a uniform or non-uniform point sampling are found, up to a tolerance, in another one, see <https://github.com/CExA-project/ddc/issues/1282>
* Add the free function `ddc::nearest_point_from` to get the `ddc::DiscreteElement` of a uniform or non-uniform point sampling whose coordinate is the nearest to a given `ddc::Coordinate`, see <https://github.com/CExA-project/ddc/issues/1060>

### Changed

* `ddc::SplineBuilder2D` and `ddc::SplineBuilder3D` only allocate the temporary derivative buffers required by the Hermite boundary conditions if they are needed.
* `ddc::SplineBuilder::operator()` accepts a layout for the spline coefficients different from the layout of the values and derivatives.
* `ddc::SplineBuilder2D::operator()` computes the intermediate coefficients (along the first dimension) directly in the output coefficients, which removes a temporary allocation of the size of the coefficients.

### Deprecated

### Removed

### Fixed

* Fix `ddc::SplineBuilder3D` requiring cross-derivatives when Hermite boundary conditions are used in fewer than 3 dimensions, see <https://github.com/CExA-project/ddc/issues/1280>
* Fix the iterators and `operator[]` of a one-dimensional `ddc::SparseDiscreteDomain` giving the underlying integer instead of a `ddc::DiscreteElement`, unlike the other domains.

### Dependency requirements

## [v0.17.0] - 2026-10-22

### Added

* Add `ddc::parallel_for_each_team` and `ddc::TeamHandle` to iterate over a domain with a Kokkos team policy, exposing the team handle and the element assigned to each team in <https://github.com/CExA-project/ddc/pull/1267>
* Add concept `ddc::concepts::bsplines` in <https://github.com/CExA-project/ddc/pull/1255>
* Add concept `ddc::concepts::discrete dimension` in <https://github.com/CExA-project/ddc/pull/1246>
* Add concept `ddc::concepts::type_seq` in <https://github.com/CExA-project/ddc/pull/1258>

### Changed

* The class `ddc::detail::TypeSeq` is now an alias to the public symbol `ddc::TypeSeq` in <https://github.com/CExA-project/ddc/pull/1249>

### Deprecated

* Deprecate `ddc::detail::TypeSeq` in <https://github.com/CExA-project/ddc/pull/1249>

### Removed

* Remove deprecated code from v0.16.0 in <https://github.com/CExA-project/ddc/pull/1251>

### Fixed

### Dependency requirements

* Support Kokkos-FFT v2.0.0 in <https://github.com/CExA-project/ddc/pull/1207>

## [v0.16.0] - 2026-09-22

### Added

* Add a layout conversion constructor in <https://github.com/CExA-project/ddc/pull/1198>
* Add `static_assert` for MemorySpace in `ChunkSpan` in <https://github.com/CExA-project/ddc/pull/1202>
* Add Spack CI in <https://github.com/CExA-project/ddc/pull/1219>
* Add CMake components in <https://github.com/CExA-project/ddc/pull/1225>
* Allow different precisions for spline calculations in <https://github.com/CExA-project/ddc/pull/1232>
* Add helper to combine tagged types in <https://github.com/CExA-project/ddc/pull/1238>
* Generalise `ConstantExtrapolationRule` implementation to ND in <https://github.com/CExA-project/ddc/pull/1236>

### Changed

* Create BSplines on a subset of a periodic domain in <https://github.com/CExA-project/ddc/pull/1233>

### Deprecated

* Deprecate aliases in `view.hpp` in <https://github.com/CExA-project/ddc/pull/1234>

### Removed

* Remove vendored dependencies and related CMake options in <https://github.com/CExA-project/ddc/pull/1222>
* Remove `Kokkos::Experimental` symbols in <https://github.com/CExA-project/ddc/pull/1227>

### Fixed

* Fix 2D extrapolation rule usage in `SplineEvaluatorND` in <https://github.com/CExA-project/ddc/pull/1210>

### Dependency requirements

* Ginkgo: bump minimum requirement to 1.9 in <https://github.com/CExA-project/ddc/pull/1218>
