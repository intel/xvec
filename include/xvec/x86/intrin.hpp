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

#if (defined(__AVX512VNNI__) && defined(__AVX512VL__)) || defined(__AVX10_2__)
namespace detail_vnni {

// Plain char has a distinct type; match it to the byte type with the same signedness.
template<typename _Tp>
using canonical_vnni_element_t = std::conditional_t<std::is_signed_v<_Tp>, std::make_signed_t<_Tp>, std::make_unsigned_t<_Tp>>;

template<typename _Vp, typename _Byte>
concept byte_vec_of = vec_integral<_Vp> && !vec_of<_Vp, bool> &&
                      std::same_as<canonical_vnni_element_t<typename _Vp::value_type>, _Byte>;

enum class op { none, busd, busds, wssd, wssds, bssd, bssds, buud, buuds, wusd, wusds, wuud, wuuds };

/// Apply one VNNI instruction to a single register of accumulator elements.
template<op _Op, typename _A, typename _B, vec_integral _Acc>
inline _Acc vnni_impl(const _A& a, const _B& b, const _Acc& acc)
{
  constexpr int count = _Acc::size();
  constexpr int width = simd::detail::register_size<std::int32_t, count>;
  constexpr int perAcc = sizeof(std::int32_t) / sizeof(typename _A::value_type);

  // VNNI requires pairs of quads of input for each accumulator. If too few
  // elements are provided zero out the others to give the illusion that it
  // works.
  const auto lhs = grow<perAcc * width>(a).to_register();
  const auto rhs = grow<perAcc * width>(b).to_register();

  // Some ISAs only have unsigned-signed instructions, so the opposite way around
  // requires swapping the operands around. AVX10 ISA does provide both orders,
  // but that adds more source code for no perf advantage, so stick to
  // canonicalising the unsigned first.
  constexpr bool swap = std::is_signed_v<typename _A::value_type> && std::is_unsigned_v<typename _B::value_type>;
  const auto x = swap ? rhs : lhs;
  const auto y = swap ? lhs : rhs;
  const auto w = grow<width>(acc).to_register();
  if constexpr (width == 4)
  {
    if constexpr (_Op == op::busd)  return _Acc(_mm_dpbusd_epi32(w, x, y));
    if constexpr (_Op == op::busds) return _Acc(_mm_dpbusds_epi32(w, x, y));
    if constexpr (_Op == op::wssd)  return _Acc(_mm_dpwssd_epi32(w, x, y));
    if constexpr (_Op == op::wssds) return _Acc(_mm_dpwssds_epi32(w, x, y));
#if defined(__AVX10_2__)
    if constexpr (_Op == op::bssd)  return _Acc(_mm_dpbssd_epi32(w, x, y));
    if constexpr (_Op == op::bssds) return _Acc(_mm_dpbssds_epi32(w, x, y));
    if constexpr (_Op == op::buud)  return _Acc(_mm_dpbuud_epi32(w, x, y));
    if constexpr (_Op == op::buuds) return _Acc(_mm_dpbuuds_epi32(w, x, y));
    if constexpr (_Op == op::wusd)  return _Acc(_mm_dpwusd_epi32(w, x, y));
    if constexpr (_Op == op::wusds) return _Acc(_mm_dpwusds_epi32(w, x, y));
    if constexpr (_Op == op::wuud)  return _Acc(_mm_dpwuud_epi32(w, x, y));
    if constexpr (_Op == op::wuuds) return _Acc(_mm_dpwuuds_epi32(w, x, y));
#endif
  }
  else if constexpr (width == 8)
  {
    if constexpr (_Op == op::busd)  return _Acc(_mm256_dpbusd_epi32(w, x, y));
    if constexpr (_Op == op::busds) return _Acc(_mm256_dpbusds_epi32(w, x, y));
    if constexpr (_Op == op::wssd)  return _Acc(_mm256_dpwssd_epi32(w, x, y));
    if constexpr (_Op == op::wssds) return _Acc(_mm256_dpwssds_epi32(w, x, y));
#if defined(__AVX10_2__)
    if constexpr (_Op == op::bssd)  return _Acc(_mm256_dpbssd_epi32(w, x, y));
    if constexpr (_Op == op::bssds) return _Acc(_mm256_dpbssds_epi32(w, x, y));
    if constexpr (_Op == op::buud)  return _Acc(_mm256_dpbuud_epi32(w, x, y));
    if constexpr (_Op == op::buuds) return _Acc(_mm256_dpbuuds_epi32(w, x, y));
    if constexpr (_Op == op::wusd)  return _Acc(_mm256_dpwusd_epi32(w, x, y));
    if constexpr (_Op == op::wusds) return _Acc(_mm256_dpwusds_epi32(w, x, y));
    if constexpr (_Op == op::wuud)  return _Acc(_mm256_dpwuud_epi32(w, x, y));
    if constexpr (_Op == op::wuuds) return _Acc(_mm256_dpwuuds_epi32(w, x, y));
#endif
  }
  else
  {
    if constexpr (_Op == op::busd)  return _Acc(_mm512_dpbusd_epi32(w, x, y));
    if constexpr (_Op == op::busds) return _Acc(_mm512_dpbusds_epi32(w, x, y));
    if constexpr (_Op == op::wssd)  return _Acc(_mm512_dpwssd_epi32(w, x, y));
    if constexpr (_Op == op::wssds) return _Acc(_mm512_dpwssds_epi32(w, x, y));
#if defined(__AVX10_2__)
    if constexpr (_Op == op::bssd)  return _Acc(_mm512_dpbssd_epi32(w, x, y));
    if constexpr (_Op == op::bssds) return _Acc(_mm512_dpbssds_epi32(w, x, y));
    if constexpr (_Op == op::buud)  return _Acc(_mm512_dpbuud_epi32(w, x, y));
    if constexpr (_Op == op::buuds) return _Acc(_mm512_dpbuuds_epi32(w, x, y));
    if constexpr (_Op == op::wusd)  return _Acc(_mm512_dpwusd_epi32(w, x, y));
    if constexpr (_Op == op::wusds) return _Acc(_mm512_dpwusds_epi32(w, x, y));
    if constexpr (_Op == op::wuud)  return _Acc(_mm512_dpwuud_epi32(w, x, y));
    if constexpr (_Op == op::wuuds) return _Acc(_mm512_dpwuuds_epi32(w, x, y));
#endif
  }
}

/// Apply a VNNI instruction to any number of accumulator elements, using as many registers as needed.
template<op _Op, typename _A, typename _B, vec_integral _Acc>
inline _Acc chunked_vnni(const _A& a, const _B& b, const _Acc& acc)
{
  using _InA = typename _A::value_type;
  using _InB = typename _B::value_type;
  // Chunk in groups so the inputs and the accumulator advance together.
  auto wrapper = [](auto x, auto y, auto w) {
    return vnni_impl<_Op>(simd_bit_cast<_InA>(x), simd_bit_cast<_InB>(y), w);
  };
  return chunked_invoke(wrapper, simd_bit_cast<std::uint32_t>(a), simd_bit_cast<std::uint32_t>(b), acc);
}

} // namespace detail_vnni
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
/// Accumulate unsigned 8-bit by signed 8-bit dot products into 32-bit values using the
/// AVX512-VNNI VPDPBUSD instruction. Each result element is the accumulator element plus
/// the products of the four corresponding input elements, i.e.
/// `acc[i] + a[4*i]*b[4*i] + a[4*i+1]*b[4*i+1] + a[4*i+2]*b[4*i+2] + a[4*i+3]*b[4*i+3]`.
/// The arithmetic wraps on overflow. Any number of result elements is supported, and the
/// instruction is called as many times as needed. Both inputs must have exactly four
/// elements per accumulator element.
/// @tparam _Ub The unsigned 8-bit input vector type.
/// @tparam _Sb The signed 8-bit input vector type.
/// @tparam _Acc The 32-bit accumulator vector type.
/// @param a The unsigned inputs.
/// @param b The signed inputs.
/// @param acc The accumulator values.
/// @return The accumulated 32-bit values.
template<detail_vnni::byte_vec_of<std::uint8_t> _Ub, detail_vnni::byte_vec_of<std::int8_t> _Sb, vec_of<std::int32_t> _Acc>
requires (_Ub::size() == 4 * _Acc::size() && _Sb::size() == _Ub::size())
inline _Acc dpbusd(const _Ub& a, const _Sb& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::busd>(a, b, acc); }

/// @overload
/// Operands in the opposite order, with the signed values first. The result is identical.
template<detail_vnni::byte_vec_of<std::int8_t> _Sb, detail_vnni::byte_vec_of<std::uint8_t> _Ub, vec_of<std::int32_t> _Acc>
requires (_Ub::size() == 4 * _Acc::size() && _Sb::size() == _Ub::size())
inline _Acc dpbusd(const _Sb& a, const _Ub& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::busd>(a, b, acc); }

/// As dpbusd, but each 32-bit result is saturated to the signed 32-bit range (VPDPBUSDS).
template<detail_vnni::byte_vec_of<std::uint8_t> _Ub, detail_vnni::byte_vec_of<std::int8_t> _Sb, vec_of<std::int32_t> _Acc>
requires (_Ub::size() == 4 * _Acc::size() && _Sb::size() == _Ub::size())
inline _Acc dpbusds(const _Ub& a, const _Sb& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::busds>(a, b, acc); }

/// @overload
/// Operands in the opposite order, with the signed values first. The result is identical.
template<detail_vnni::byte_vec_of<std::int8_t> _Sb, detail_vnni::byte_vec_of<std::uint8_t> _Ub, vec_of<std::int32_t> _Acc>
requires (_Ub::size() == 4 * _Acc::size() && _Sb::size() == _Ub::size())
inline _Acc dpbusds(const _Sb& a, const _Ub& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::busds>(a, b, acc); }

/// Accumulate signed 16-bit dot products into 32-bit values using the AVX512-VNNI
/// VPDPWSSD instruction. Each result element is the accumulator element plus the
/// products of the two corresponding input elements, i.e. `acc[i] + a[2*i]*b[2*i] + a[2*i+1]*b[2*i+1]`.
/// The arithmetic wraps on overflow. Both inputs must have exactly two elements per accumulator element.
/// @tparam _Sh The signed 16-bit input vector type.
/// @tparam _Acc The 32-bit accumulator vector type.
/// @param a The first inputs.
/// @param b The second inputs.
/// @param acc The accumulator values.
/// @return The accumulated 32-bit values.
template<vec_of<std::int16_t> _Sh, vec_of<std::int32_t> _Acc>
requires (_Sh::size() == 2 * _Acc::size())
inline _Acc dpwssd(const _Sh& a, const _Sh& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::wssd>(a, b, acc); }

/// As dpwssd, but each 32-bit result is saturated to the signed 32-bit range (VPDPWSSDS).
template<vec_of<std::int16_t> _Sh, vec_of<std::int32_t> _Acc>
requires (_Sh::size() == 2 * _Acc::size())
inline _Acc dpwssds(const _Sh& a, const _Sh& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::wssds>(a, b, acc); }
#else
inline auto dpbusd(auto unhandled, auto, auto);  // Does nothing for other platforms to allow link-time detection.
inline auto dpbusds(auto unhandled, auto, auto);
inline auto dpwssd(auto unhandled, auto, auto);
inline auto dpwssds(auto unhandled, auto, auto);
#endif

#if defined(__AVX10_2__)
/// Accumulate four signed byte products per signed 32-bit element, wrapping on overflow.
template<detail_vnni::byte_vec_of<std::int8_t> _A, vec_of<std::int32_t> _Acc, detail_vnni::byte_vec_of<std::int8_t> _B = _A>
requires (_A::size() == 4 * _Acc::size() && _B::size() == _A::size())
inline _Acc dpbssd(const _A& a, const _B& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::bssd>(a, b, acc); }

/// As dpbssd, with signed 32-bit saturation.
template<detail_vnni::byte_vec_of<std::int8_t> _A, vec_of<std::int32_t> _Acc, detail_vnni::byte_vec_of<std::int8_t> _B = _A>
requires (_A::size() == 4 * _Acc::size() && _B::size() == _A::size())
inline _Acc dpbssds(const _A& a, const _B& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::bssds>(a, b, acc); }

/// Accumulate four unsigned byte products per unsigned 32-bit element, wrapping on overflow.
template<detail_vnni::byte_vec_of<std::uint8_t> _A, vec_of<std::uint32_t> _Acc, detail_vnni::byte_vec_of<std::uint8_t> _B = _A>
requires (_A::size() == 4 * _Acc::size() && _B::size() == _A::size())
inline _Acc dpbuud(const _A& a, const _B& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::buud>(a, b, acc); }

/// As dpbuud, with unsigned 32-bit saturation.
template<detail_vnni::byte_vec_of<std::uint8_t> _A, vec_of<std::uint32_t> _Acc, detail_vnni::byte_vec_of<std::uint8_t> _B = _A>
requires (_A::size() == 4 * _Acc::size() && _B::size() == _A::size())
inline _Acc dpbuuds(const _A& a, const _B& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::buuds>(a, b, acc); }

/// Accumulate two unsigned by signed 16-bit products per signed 32-bit element, wrapping on overflow.
template<vec_of<std::uint16_t> _Uh, vec_of<std::int16_t> _Sh, vec_of<std::int32_t> _Acc>
requires (_Uh::size() == 2 * _Acc::size() && _Sh::size() == _Uh::size())
inline _Acc dpwusd(const _Uh& a, const _Sh& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::wusd>(a, b, acc); }

/// @overload
template<vec_of<std::int16_t> _Sh, vec_of<std::uint16_t> _Uh, vec_of<std::int32_t> _Acc>
requires (_Uh::size() == 2 * _Acc::size() && _Sh::size() == _Uh::size())
inline _Acc dpwusd(const _Sh& a, const _Uh& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::wusd>(a, b, acc); }

/// As dpwusd, with signed 32-bit saturation.
template<vec_of<std::uint16_t> _Uh, vec_of<std::int16_t> _Sh, vec_of<std::int32_t> _Acc>
requires (_Uh::size() == 2 * _Acc::size() && _Sh::size() == _Uh::size())
inline _Acc dpwusds(const _Uh& a, const _Sh& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::wusds>(a, b, acc); }

/// @overload
template<vec_of<std::int16_t> _Sh, vec_of<std::uint16_t> _Uh, vec_of<std::int32_t> _Acc>
requires (_Uh::size() == 2 * _Acc::size() && _Sh::size() == _Uh::size())
inline _Acc dpwusds(const _Sh& a, const _Uh& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::wusds>(a, b, acc); }

/// Accumulate two unsigned 16-bit products per unsigned 32-bit element, wrapping on overflow.
template<vec_of<std::uint16_t> _Uh, vec_of<std::uint32_t> _Acc>
requires (_Uh::size() == 2 * _Acc::size())
inline _Acc dpwuud(const _Uh& a, const _Uh& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::wuud>(a, b, acc); }

/// As dpwuud, with unsigned 32-bit saturation.
template<vec_of<std::uint16_t> _Uh, vec_of<std::uint32_t> _Acc>
requires (_Uh::size() == 2 * _Acc::size())
inline _Acc dpwuuds(const _Uh& a, const _Uh& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::wuuds>(a, b, acc); }
#else
inline auto dpbssd(auto unhandled, auto, auto);
inline auto dpbssds(auto unhandled, auto, auto);
inline auto dpbuud(auto unhandled, auto, auto);
inline auto dpbuuds(auto unhandled, auto, auto);
inline auto dpwusd(auto unhandled, auto, auto);
inline auto dpwusds(auto unhandled, auto, auto);
inline auto dpwuud(auto unhandled, auto, auto);
inline auto dpwuuds(auto unhandled, auto, auto);
#endif

/// @} x86_intrin

} // End of simd::x86 namespace

namespace _XVEC_NAMESPACE::simd::detail {
  using x86::xmm_register;
  using x86::ymm_register;
  using x86::zmm_register;
}
