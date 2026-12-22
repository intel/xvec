//===----------------------------------------------------------------------===//
//
// Copyright (C) 2021 Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <xvec/detail/config.hpp>

#include <utility>
#include <cstddef>

namespace _XVEC_NAMESPACE::simd
{

namespace detail {
  /// @brief A vector with non-bool integral or enumeration elements.
  template<typename _Vp>
  concept vec_sign_convertible = vec_type<_Vp> && !std::same_as<typename _Vp::value_type, bool> &&
                                 (std::integral<typename _Vp::value_type> || std::is_enum_v<typename _Vp::value_type>);

  /// @brief The underlying type of an enumeration, or the integral type itself.
  template<typename _Tp>
  using underlying_int_t =
    typename std::conditional_t<std::is_enum_v<_Tp>,
                                std::underlying_type<_Tp>,
                                std::type_identity<_Tp>>::type;
}

/// @defgroup cpp29_p3643 Signed and unsigned integer conversions
/// @see https://wg21.link/P3643
/// @{

/// @brief Convert each element to its corresponding signed integer type.
/// @tparam _Vp A vector with non-bool integral or enumeration elements.
/// @param x The vector to convert.
/// @return A vector of the same size, with each element converted as by `static_cast`.
/// For enums, the destination is the signed counterpart of the underlying type.
template<detail::vec_sign_convertible _Vp>
constexpr auto to_signed(const _Vp& x) noexcept {
  return rebind_cast<std::make_signed_t<detail::underlying_int_t<typename _Vp::value_type>>>(x);
}

/// @brief Convert each element to its corresponding unsigned integer type.
/// @tparam _Vp A vector with non-bool integral or enumeration elements.
/// @param x The vector to convert.
/// @return A vector of the same size, with each element converted as by `static_cast`.
/// For enums, the destination is the unsigned counterpart of the underlying type.
template<detail::vec_sign_convertible _Vp>
constexpr auto to_unsigned(const _Vp& x) noexcept {
  return rebind_cast<std::make_unsigned_t<detail::underlying_int_t<typename _Vp::value_type>>>(x);
}

/// @} cpp29_p3643

/// @addtogroup cpp29_p2964
/// @{

/// @brief Convert each enumeration element to its underlying type.
/// @tparam _Tp The enumeration type.
/// @tparam _Abi The ABI of the vector.
/// @param x The vector of enumeration values to convert.
/// @return A vector whose elements have the enumeration's underlying type.
template<typename _Tp, typename _Abi>
requires (std::is_enum_v<_Tp>)
constexpr auto to_underlying(const basic_vec<_Tp, _Abi>& x) { return simd_bit_cast<std::underlying_type_t<_Tp>>(x); }

/// @brief Convert each std::byte element to an integer type.
/// @tparam _Tp The integral type to convert to.
/// @tparam _Vp The input vector type, whose elements must be std::byte.
/// @param b The vector of byte values to convert.
/// @return A vector whose elements have the specified integer type.
template<std::integral _Tp, vec_of<std::byte> _Vp>
constexpr rebind_t<_Tp, _Vp> to_integer(const _Vp& b) noexcept { return rebind_cast<_Tp>(b); }

/// @} cpp29_p2964

} // namespace _XVEC_NAMESPACE::simd