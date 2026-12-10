//===----------------------------------------------------------------------===//
//
// Copyright (C) 2021 Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <concepts>
#include <type_traits>

#include <xvec/detail/compat.hpp>
#include <xvec/detail/config.hpp>
#include <xvec/detail/utilities.hpp>

namespace _XVEC_NAMESPACE::simd
{
/**
 * @defgroup cpp29_p2956 SIMD saturating arithmetic
 * @brief Saturating integer arithmetic and element conversion to integers.
 *
 * Proposed in P2956, "Add saturating library support to std::simd".
 *
 * @see https://wg21.link/P2956
 * @{
 */

/// @brief Compute the saturated addition of each respective pair of SIMD elements.
/// @tparam _Vp The integral basic_vec type.
/// @param lhs The first basic_vec value.
/// @param rhs The second basic_vec value.
/// @return A basic_vec containing the saturated element-wise sums.
template<vec_integral _Vp> constexpr _Vp saturating_add(const _Vp& lhs, const _Vp& rhs) noexcept {
  if (std::is_constant_evaluated())
    return _Vp([&](auto i) { return detail::saturating_add(lhs[i], rhs[i]); });
  else
    return detail::saturating_add(target, lhs, rhs);
}

/// @brief Compute the saturated subtraction of each respective pair of SIMD elements.
/// @tparam _Vp The integral basic_vec type.
/// @param lhs The first basic_vec value.
/// @param rhs The second basic_vec value.
/// @return A basic_vec containing the saturated element-wise differences.
template<vec_integral _Vp> constexpr _Vp saturating_sub(const _Vp& lhs, const _Vp& rhs) noexcept {
  if (std::is_constant_evaluated())
    return _Vp([&](auto i) { return detail::saturating_sub(lhs[i], rhs[i]); });
  else
    return detail::saturating_sub(target, lhs, rhs);
}

/// @brief Compute the saturated multiplication of each respective pair of SIMD elements.
/// @tparam _Vp The integral basic_vec type.
/// @param lhs The first basic_vec value.
/// @param rhs The second basic_vec value.
/// @return A basic_vec containing the saturated element-wise products.
template<vec_integral _Vp> constexpr _Vp saturating_mul(const _Vp& lhs, const _Vp& rhs) noexcept
  { return _Vp([&](auto i) { return detail::saturating_mul(lhs[i], rhs[i]); }); }

/// @brief Compute the saturated division of each respective pair of SIMD elements.
/// @tparam _Vp The integral basic_vec type.
/// @param lhs The dividend basic_vec value.
/// @param rhs The divisor basic_vec value.
/// @return A basic_vec containing the saturated element-wise quotients.
template<vec_integral _Vp> constexpr _Vp saturating_div(const _Vp& lhs, const _Vp& rhs) noexcept
  { return _Vp([&](auto i) { return detail::saturating_div(lhs[i], rhs[i]); }); }

/// @brief Convert each element to an integer, clamping to the destination range.
/// Floating-point inputs truncate toward zero. NaN converts to zero at runtime
/// and is not a constant expression.
/// @tparam _Up The destination signed or unsigned integer type.
/// @tparam _Vp A basic_vec of signed integers, unsigned integers, or floating-point values.
/// @param v The basic_vec value to convert.
/// @return A basic_vec value in which each element is the saturating cast of the respective input value.
template<detail::fundamental_integer _Up, typename _Vp>
  requires (detail::vec_fundamental_integer<_Vp> || vec_floating_point<_Vp>)
constexpr rebind_t<_Up, _Vp> saturating_cast(const _Vp& v) noexcept {
  if (std::is_constant_evaluated())
    return rebind_t<_Up, _Vp>([&](auto i) { return detail::saturating_cast<_Up>(v[i]); });
  else
    return detail::saturating_cast<_Up>(target, v);
}

/// @} cpp29_p2956

/**
 * @defgroup xvec_dot Dot product
 * @brief Sum of the products of two vectors, following std::linalg::dot.
 * @{
 */

/// @brief Compute the dot product of two vectors of any size, as in `std::linalg::dot`.
/// The products are accumulated in the common type of the element product type
/// (`decltype(lhs[0] * rhs[0])`) and the type of init, so a higher-precision init widens the
/// whole computation. For example, FP16 inputs with an FP32 init are widened and accumulated
/// in FP32, and 8-bit or 16-bit integers with a 64-bit init are accumulated in 64 bits.
/// Integer sums wrap on overflow. The result has the type of init; if init is narrower than the
/// accumulator, the final sum is converted to it (truncated or rounded). Targets with a native
/// dot-product instruction use it where the types allow.
/// @tparam _Lhs The first vec type.
/// @tparam _Rhs The second vec type, with the same size as the first.
/// @tparam _Scalar The arithmetic result and initial value type.
/// @param lhs The first vector.
/// @param rhs The second vector.
/// @param init The initial value added to the sum of products.
/// @return init plus the sum of lhs[i] * rhs[i].
template<typename _Lhs, typename _Rhs, typename _Scalar>
requires detail::dot_operands<_Lhs, _Rhs, _Scalar>
constexpr _Scalar dot(const _Lhs& lhs, const _Rhs& rhs, _Scalar init)
{
  if (std::is_constant_evaluated())
    return detail::dot(generic_tag{}, lhs, rhs, init);
  else
    return detail::dot(target, lhs, rhs, init);
}

/// @brief Compute the dot product of two vectors, accumulating in the element product type.
/// The result type is `decltype(lhs[0] * rhs[0])`. Integers narrower than int are therefore
/// accumulated in int, and FP16 inputs are accumulated in FP16. Pass an explicit init of a wider
/// type to accumulate in higher precision.
/// @param lhs The first vector.
/// @param rhs The second vector.
/// @return The sum of lhs[i] * rhs[i].
template<typename _Lhs, typename _Rhs>
requires (vec_arithmetic<_Lhs> && vec_arithmetic<_Rhs>)
constexpr auto dot(const _Lhs& lhs, const _Rhs& rhs)
  { return dot(lhs, rhs, detail::dot_product_t<typename _Lhs::value_type, typename _Rhs::value_type>{}); }

/// @} xvec_dot

} // namespace _XVEC_NAMESPACE::simd
