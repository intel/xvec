//===----------------------------------------------------------------------===//
//
// Copyright (C) 2021 Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <xvec/detail/config.hpp>

#include <algorithm> // std::min
#include <cstddef>
#include <tuple>
#include <type_traits>

#include <utility> // std::forward

namespace _XVEC_NAMESPACE::simd
{

namespace detail
{

/// Given a tuple, convert it into an array of values.
/// @tparam _Tuple The type of the tuple to convert
/// @param tuple The tuple value to convert
/// @return An array containing the same elements as the original tuple
template<typename _Tuple> constexpr auto get_array_from_tuple(_Tuple&& tuple) {
  constexpr auto get_array = [](auto &&...x) { return std::array{std::forward<decltype(x)>(x)...}; };
  return std::apply(get_array, std::forward<_Tuple>(tuple));
}

/// Split the incoming vec_or_mask_type value into smaller values no bigger than size N (i.e., multiple blocks of size
/// N, and possibly one remainder block less than N).
/// @tparam _Begin The starting position in the input vector to extract from
/// @tparam _Np The maximum number of elements to include in each extracted block
/// @tparam _Sp The type of the input vec or mask value
/// @param v The vec or mask value to split
/// @return A tuple of smaller vec or mask values
/// @internal
template<simd_size_type _Begin, simd_size_type _Np, vec_or_mask_type _Sp>
constexpr auto splitNHelper(const _Sp& v)
{
  constexpr simd_size_type remaining = _Sp::size - _Begin;
  constexpr simd_size_type numInBlock = std::min(remaining, _Np);

  const auto headTuple = std::make_tuple(extract<_Begin, _Begin + numInBlock>(v));

  if constexpr (remaining <= _Np)
    return headTuple;
  else
  {
    const auto tailTuple = splitNHelper<_Begin + numInBlock, _Np>(v);
    return std::tuple_cat(headTuple, tailTuple);
  }
}

template<vec_or_mask_type _First, vec_or_mask_type... _Parts>
using concat_result_t = resize_t<(_First::size() + ... + _Parts::size()), _First>;

template<vec_or_mask_type _Part>
constexpr auto concatConstexpr(const _Part& part)
{
  return resize_t<_Part::size(), _Part>(part);
}

template<vec_or_mask_type _First, vec_or_mask_type _Second, typename... _Tail>
constexpr auto concatConstexpr(const _First& first, const _Second& second, const _Tail&... tail)
{
  using _Joined = resize_t<_First::size() + _Second::size(), _First>;
  const _Joined joined([&](auto i) {
    if constexpr (i < _First::size()) return first[i];
    else return second[i - _First::size()];
  });
  return concatConstexpr(joined, tail...);
}

template<typename _Result, std::size_t _ElementBytes, typename... _Parts>
[[gnu::always_inline]] inline _Result concatStorage(const _Parts&... parts)
{
  // Both full-vector masks and vectors wrap a single builtin vector.
  static_assert(std::is_standard_layout_v<_Result> && std::is_trivially_copyable_v<_Result> &&
                sizeof(_Result) == sizeof(typename _Result::builtin_type));
  _Result out{};
  auto* dst = reinterpret_cast<std::byte*>(&out);
  auto append = [&]<typename _Part>(const _Part& part) {
    // A non-power-of-two input can have trailing storage padding. Do not copy it.
    constexpr auto bytes = _Part::size() * _ElementBytes;
    const auto src = part.to_builtin();
    __builtin_memcpy(dst, &src, bytes);
    dst += bytes;
  };
  (append(parts), ...);
  return out;
}

}

/**
 * @defgroup cpp26_creation C++26: Vector and mask creation
 * @brief Split vectors and masks into chunks, or concatenate them into larger values.
 *
 * @see https://wg21.link/P3441R2
 * @{
 */

/// Chunk the vec_or_mask_type values into a tuple of smaller values, each of which has
/// no more than N elements. The returned tuple will be a set of (size / N)
/// full-sized vec or mask values, and one element with (size % N) vec or mask values. If
/// there are no remainders then an array of equal-sized simd values will be
/// returned.
/// @tparam _Np The size to split into
/// @param container The vec or mask object to split
/// @return A tuple or array of vec or mask values of no more than _Np elements.
template<simd_size_type _Np, vec_or_mask_type _S>
constexpr auto
chunk(const _S& container) noexcept {
  auto r = detail::splitNHelper<0, _Np>(container);

  // Exact multiplies return as a uniform array. Non-exact multiplies have to allow the last
  // element to be a different size, so return as a tuple.
  if constexpr (_S::size % _Np == 0)
    return detail::get_array_from_tuple(r);
  else
    return r;
}

/// Chunk the vec into smaller values, each of which has no more than
/// _V::size elements. An exact partition returns an array; a partition with a
/// remainder returns a tuple.
/// @tparam _V The target vector type that determines the chunk size
/// @tparam _Abi The ABI type of the input vec value
/// @param s The vec object to split
/// @return A tuple or array of vec values of no more than _V::size elements.
template<typename _V, typename _Abi>
constexpr auto
chunk(const basic_vec<typename _V::value_type, _Abi>& s) noexcept { return chunk<_V::size>(s); }

/// Chunk the mask into smaller values determined by the target mask width.
/// @tparam _M The target mask type that determines the chunk size
/// @tparam _Abi The ABI type of the input mask value
/// @param m The mask-like object to split
/// @return A tuple or array of mask-like values of no more than _M::size elements.
template<mask_type _M, typename _Abi>
constexpr auto chunk(const basic_mask<simd_mask_element_size_v<_M>, _Abi>& m) noexcept  { return chunk<_M::size>(m); }

/// @brief Concatenate several smaller mask values with the same element size
/// into a single large mask value.
/// @tparam _Bytes The element size represented by each mask
/// @tparam _Abi The ABI of the first mask.
/// @tparam _Abis The ABIs of the remaining masks.
/// @param first The first mask.
/// @param masks The remaining masks to append in order.
/// @return A mask containing all incoming mask elements in argument order.
template<std::size_t _Bytes, typename _Abi, typename... _Abis>
[[gnu::always_inline]] constexpr auto cat(const basic_mask<_Bytes, _Abi>& first, const basic_mask<_Bytes, _Abis>&... masks) noexcept
  -> detail::concat_result_t<basic_mask<_Bytes, _Abi>, basic_mask<_Bytes, _Abis>...>
{
  if (std::is_constant_evaluated())
    return detail::concatConstexpr(first, masks...);
  using ResultMask = detail::concat_result_t<basic_mask<_Bytes, _Abi>, basic_mask<_Bytes, _Abis>...>;
  if constexpr (has_compact_mask<target_tag>)
  {
    using _Bits = typename ResultMask::builtin_type;
    _Bits bits(first.to_builtin());
    [[maybe_unused]] simd_size_type offset = first.size();
    ((bits |= _Bits(masks.to_builtin()) << offset, offset += masks.size()), ...);
    return ResultMask::from_builtin(bits);
  }
  else
    return detail::concatStorage<ResultMask, _Bytes>(first, masks...);
}

/// @brief Concatenate several smaller vec values with the same element type into
/// a single large value.
/// The result is the same size as the concatenation of the incoming containers.
/// @tparam _Tp The element type shared by all input vectors.
/// @tparam _Abi The ABI of the first vector.
/// @tparam _Abis The ABIs of the remaining vectors.
/// @param first The first vector.
/// @param vecs The remaining vectors to append in order.
/// @return A single vec which is the same size as all the incoming
/// vec values put together, and in which their respective elements are
/// concatenated together.
template<typename _Tp, typename _Abi, typename... _Abis>
[[gnu::always_inline]] constexpr auto cat(const basic_vec<_Tp, _Abi>& first, const basic_vec<_Tp, _Abis>&... vecs) noexcept
  -> detail::concat_result_t<basic_vec<_Tp, _Abi>, basic_vec<_Tp, _Abis>...>
{
  if (std::is_constant_evaluated())
    return detail::concatConstexpr(first, vecs...);
  using _Result = detail::concat_result_t<basic_vec<_Tp, _Abi>, basic_vec<_Tp, _Abis>...>;
  return detail::concatStorage<_Result, sizeof(typename _Result::traits::element_container_type)>(first, vecs...);
}

/// @} cpp26_creation

} // namespace _XVEC_NAMESPACE::simd