//===----------------------------------------------------------------------===//
//
// Copyright (C) 2021 Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <immintrin.h>

#include <cstdint> // std::uint8_t

#include <xvec/detail/config.hpp>
#include <xvec/detail/utilities.hpp>
#include <xvec/detail/core.hpp>

namespace _XVEC_NAMESPACE::simd::x86 {

/**
 * @defgroup x86_intrin x86 intrinsic interfaces
 * @brief Register-size concepts and SIMD wrappers for x86-specific operations.
 * @{
 */

/// @brief Detect a vector occupying at most an xmm-sized register.
/// @tparam _Vec The vector type.
/// @tparam _Tp The required element type.
template<typename _Vec, typename _Tp = typename _Vec::value_type>
concept xmm_register = (sizeof(_Vec) <= 16) && (std::same_as<_Tp, typename _Vec::value_type>);

/// @brief Detect a vector larger than xmm and no larger than ymm.
/// @tparam _Vec The vector type.
/// @tparam _Tp The required element type.
template<typename _Vec, typename _Tp = typename _Vec::value_type>
concept ymm_register = (sizeof(_Vec) > 16 && sizeof(_Vec) <= 32) && (std::same_as<_Tp, typename _Vec::value_type>);

/// @brief Detect a vector larger than ymm and no larger than zmm.
/// @tparam _Vec The vector type.
/// @tparam _Tp The required element type.
template<typename _Vec, typename _Tp = typename _Vec::value_type>
concept zmm_register = (sizeof(_Vec) > 32 && sizeof(_Vec) <= 64) && (std::same_as<_Tp, typename _Vec::value_type>);

#if defined(__GFNI__)
/// Compute an affine transformation in the Galois Field 2^8. An affine
/// transformation is defined by A * x + b, where A represents an 8 by 8 bit
/// matrix, x represents an 8-bit vector, and b is a constant immediate byte.
///
/// This function call wraps a call directly to the underlying GFNI instruction
/// using 64-bit elements throughout. It allows the underlying GFNI instruction
/// to be used in any way that the hardware supports. It requires 8 bytes to be
/// supplied for every 8x8 matrix element. It allows arbitrary numbers of
/// byte/matrix groups, and will call the intrinsic as many times as needed for
/// all the groups.
/// @tparam imm_byte The constant byte added by the affine transformation.
/// @tparam _Bytes The vector type containing byte elements.
/// @tparam _Matrix The vector type containing 64-bit matrix elements.
/// @param b The input byte elements.
/// @param m The matrix elements.
/// @return The transformed byte elements.
template<std::uint8_t imm_byte = 0, vec_type _Bytes, vec_type _Matrix>
requires ((sizeof(typename _Bytes::value_type) == 1) &&
          (sizeof(typename _Matrix::value_type) == 8) &&
          ((_Matrix::size() * 8) == _Bytes::size()))
inline _Bytes gf2p8affine(const _Bytes& b, const _Matrix& m)
{
  using namespace detail;

  target_overloads impl {
    [=]<xmm_register<std::uint8_t> _Vec>(_Vec x, _Vec y)
      { return _mm_gf2p8affine_epi64_epi8 (x.to_register(), y.to_register(), imm_byte); },
    [=]<ymm_register<std::uint8_t> _Vec>(_Vec x, _Vec y)
      { return _mm256_gf2p8affine_epi64_epi8 (x.to_register(), y.to_register(), imm_byte); },
    [=]<zmm_register<std::uint8_t> _Vec>(_Vec x, _Vec y)
      { return _mm512_gf2p8affine_epi64_epi8 (x.to_register(), y.to_register(), imm_byte); },
 
    [=](auto unhandled, auto) { static_assert(dependent_false<decltype(unhandled)>, "No target intrinsics"); return unhandled; }
  };

  return std::bit_cast<_Bytes>(chunked_invoke([=](auto x, auto y) { return decltype(x)(impl(x, y)); }, 
                                              simd_bit_cast<std::uint8_t>(b), simd_bit_cast<std::uint8_t>(m)));
}

/// This variant of the GFNI affine instruction provides an easy way of
/// accessing the most common use case, where every input byte element is
/// multiplied by a single 8x8 bit matrix.
/// @tparam imm_byte The constant byte added by the affine transformation.
/// @tparam _Bytes The vector type containing byte elements.
/// @param b The input byte elements.
/// @param m The shared matrix.
/// @return The transformed byte elements.
template<std::uint8_t imm_byte = 0, vec_type _Bytes>
requires (sizeof(typename _Bytes::value_type) == 1) // Allow any type of single byte element to be transformed.
inline _Bytes gf2p8affine(const _Bytes& b, std::uint64_t m)
{
  constexpr int roundedTo8 = ((_Bytes::size() + 7) / 8) * 8;
  auto resizeTo8 = permute<roundedTo8>(b, detail::perm_uninitResize);
  auto r = gf2p8affine<imm_byte>(resizeTo8, vec<std::uint64_t, roundedTo8 / 8>(m));
  return take<(int)_Bytes::size()>(r);
}

#else
inline auto gf2p8affine(auto unhandled, auto); // Does nothing for other platforms to allow link-time detection.
#endif

#if defined(__AVX10_2__)
/// Accumulate FP16 dot products into FP32 values using the x86 AVX10
/// VDPPHPS instruction. Each FP32 result element is the accumulator element
/// plus the products of the corresponding adjacent pair of FP16 elements, i.e.
/// `acc[i] + a[2*i] * b[2*i] + a[2*i+1] * b[2*i+1]`. Any number of result
/// elements is supported, and the instruction is called as many times as needed.
/// The products and sums are accumulated in FP32 rather than FP16 to improve precision.
/// Both FP16 inputs must have exactly two elements per accumulator element.
/// @tparam _Half The vector type of the FP16 inputs.
/// @tparam _Acc The FP32 accumulator vector type, with one element per pair of inputs.
/// @param a The first FP16 inputs.
/// @param b The second FP16 inputs.
/// @param acc The accumulator values.
/// @return The accumulated FP32 values.
template<vec_of<_Float16> _Half, vec_of<float> _Acc>
requires (_Half::size() == 2 * _Acc::size() && _Acc::size() <= detail::max_native_size<float>)
inline _Acc dpphps(const _Half& a, const _Half& b, const _Acc& acc)
{
  constexpr int pairs = _Acc::size();
  constexpr int width = detail::register_size<float, pairs>;
  const auto x = grow<2 * width>(a).to_register();
  const auto y = grow<2 * width>(b).to_register();
  const auto w = grow<width>(acc).to_register();
  if constexpr (pairs <= 4)
    return _Acc(_mm_dpph_ps(w, x, y));
  else if constexpr (pairs <= 8)
    return _Acc(_mm256_dpph_ps(w, x, y));
  else
    return _Acc(_mm512_dpph_ps(w, x, y));
}

/// @overload
/// Handle arbitrary length inputs which use more than one register.
template<vec_of<_Float16> _Half, vec_of<float> _Acc>
requires (_Half::size() == 2 * _Acc::size() && _Acc::size() > detail::max_native_size<float>)
inline _Acc dpphps(const _Half& a, const _Half& b, const _Acc& acc)
{
  // Chunk in pairs so the FP16 inputs and the accumulator advance together.
  auto wrapper = [](auto x, auto y, auto w) {
    return dpphps(simd_bit_cast<_Float16>(x), simd_bit_cast<_Float16>(y), w);
  };
  return chunked_invoke(wrapper, simd_bit_cast<std::uint32_t>(a), simd_bit_cast<std::uint32_t>(b), acc);
}
#else
inline auto dpphps(auto unhandled, auto, auto); // Does nothing for other platforms to allow link-time detection.
#endif

/// Multiply signed 16-bit elements and add adjacent pairs of the 32-bit products, using the
/// PMADDWD instruction. Each result element is `a[2*i] * b[2*i] + a[2*i+1] * b[2*i+1]`.
/// The sum wraps on overflow, which can only happen when all four inputs are -32768.
/// Any number of elements is supported, and the instruction is called as many times as needed.
/// @tparam _Sh The signed 16-bit input vector type, with an even number of elements.
/// @param a The first inputs.
/// @param b The second inputs.
/// @return One 32-bit result element per pair of input elements.
template<vec_of<std::int16_t> _Sh>
requires (_Sh::size() % 2 == 0)
inline vec<std::int32_t, _Sh::size() / 2> pmaddwd(const _Sh& a, const _Sh& b)
{
  // AVX has no 256-bit integer instructions, so it is limited to 128-bit registers.
  constexpr int chunk = detail::hasAvx2 ? detail::max_native_size<std::int16_t> : 8;
  return chunked_invoke<chunk>([](auto x, auto y) {
    constexpr int numAccs = decltype(x)::size() / 2;
    constexpr int width = detail::register_size<std::int32_t, numAccs>;
    using _Res = vec<std::int32_t, numAccs>;
    const auto xr = grow<2 * width>(x).to_register();
    const auto yr = grow<2 * width>(y).to_register();
    if constexpr (numAccs <= 4)
      return _Res(_mm_madd_epi16(xr, yr));
#if defined(__AVX2__)
    else if constexpr (numAccs <= 8)
      return _Res(_mm256_madd_epi16(xr, yr));
#endif
#if defined(__AVX512BW__)
    else if constexpr (numAccs <= 16)
      return _Res(_mm512_madd_epi16(xr, yr));
#endif
    else
      static_assert(detail::dependent_false<decltype(x)>, "Unsupported register width");
  }, a, b);
}

/// @} x86_intrin

} // End of simd::x86 namespace

namespace _XVEC_NAMESPACE::simd::detail {
  using x86::xmm_register;
  using x86::ymm_register;
  using x86::zmm_register;
}
