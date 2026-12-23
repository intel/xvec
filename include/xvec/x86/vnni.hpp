//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <immintrin.h>

#include <cstdint>

#include <xvec/detail/config.hpp>
#include <xvec/detail/utilities.hpp>
#include <xvec/detail/core.hpp>

namespace _XVEC_NAMESPACE::simd::x86 {

#if (defined(__AVX512VNNI__) && defined(__AVX512VL__)) || defined(__AVXVNNI__)
#define _XVEC_VNNI_BASE 1
#endif
#if defined(__AVX10_2__) || defined(__AVXVNNIINT8__)
#define _XVEC_VNNI_INT8 1
#endif
#if defined(__AVX10_2__) || defined(__AVXVNNIINT16__)
#define _XVEC_VNNI_INT16 1
#endif

#if defined(_XVEC_VNNI_BASE) || defined(_XVEC_VNNI_INT8) || defined(_XVEC_VNNI_INT16)
namespace detail_vnni {

// Plain char has a distinct type; match it to the byte type with the same signedness.
template<typename _Tp>
using canonical_vnni_element_t = std::conditional_t<std::is_signed_v<_Tp>, std::make_signed_t<_Tp>, std::make_unsigned_t<_Tp>>;

template<typename _Tp>
using operand_element_t = std::conditional_t<sizeof(_Tp) == 1, canonical_vnni_element_t<_Tp>, _Tp>;

enum class op { none, busd, busds, wssd, wssds, bssd, bssds, buud, buuds, wusd, wusds, wuud, wuuds };

template<typename _L, typename _R>
inline constexpr op dot_instruction = op::none;

#if defined(_XVEC_VNNI_BASE)
template<> inline constexpr op dot_instruction<std::uint8_t, std::int8_t> = op::busd;
template<> inline constexpr op dot_instruction<std::int8_t, std::uint8_t> = op::busd;
template<> inline constexpr op dot_instruction<std::int16_t, std::int16_t> = op::wssd;
#endif

#if defined(_XVEC_VNNI_INT8)
template<> inline constexpr op dot_instruction<std::int8_t, std::int8_t> = op::bssd;
template<> inline constexpr op dot_instruction<std::uint8_t, std::uint8_t> = op::buud;
#endif

#if defined(_XVEC_VNNI_INT16)
template<> inline constexpr op dot_instruction<std::uint16_t, std::int16_t> = op::wusd;
template<> inline constexpr op dot_instruction<std::int16_t, std::uint16_t> = op::wusd;
template<> inline constexpr op dot_instruction<std::uint16_t, std::uint16_t> = op::wuud;
#endif

// Map character types such as plain char to their explicitly signed or unsigned
// counterparts for opcode lookup in the variables above. The fixed-width
// integer types stay unchanged.
template<vec_integral _Lhs, vec_integral _Rhs>
inline constexpr op dot_operation =
    dot_instruction<canonical_vnni_element_t<typename _Lhs::value_type>,
                    canonical_vnni_element_t<typename _Rhs::value_type>>;

template<op _Base, typename _A, typename _B, typename _Acc>
concept operands_for =
    vec_integral<_A> && vec_integral<_B> && !vec_of<_A, bool> && !vec_of<_B, bool> &&
    (dot_instruction<operand_element_t<typename _A::value_type>, operand_element_t<typename _B::value_type>> == _Base) &&
    vec_of<_Acc, std::conditional_t<_Base == op::buud || _Base == op::wuud, std::uint32_t, std::int32_t>> &&
    (_A::size() == _B::size()) &&
    (_A::size() == _Acc::size() * (sizeof(std::uint32_t) / sizeof(typename _A::value_type)));

template<op _Op, int _Chunk, typename _A, typename _B, vec_integral _Acc>
_Acc chunked_vnni(const _A& a, const _B& b, const _Acc& acc);

/// Apply a VNNI operation to a single register of accumulator elements.
template<op _Op, typename _A, typename _B, vec_integral _Acc>
_Acc vnni_impl(const _A& a, const _B& b, const _Acc& acc)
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
    else if constexpr (_Op == op::busds) return _Acc(_mm_dpbusds_epi32(w, x, y));
    else if constexpr (_Op == op::wssd)  return _Acc(_mm_dpwssd_epi32(w, x, y));
    else if constexpr (_Op == op::wssds) return _Acc(_mm_dpwssds_epi32(w, x, y));
#if defined(_XVEC_VNNI_INT8)
    else if constexpr (_Op == op::bssd)  return _Acc(_mm_dpbssd_epi32(w, x, y));
    else if constexpr (_Op == op::bssds) return _Acc(_mm_dpbssds_epi32(w, x, y));
    else if constexpr (_Op == op::buud)  return _Acc(_mm_dpbuud_epi32(w, x, y));
    else if constexpr (_Op == op::buuds) return _Acc(_mm_dpbuuds_epi32(w, x, y));
#endif
#if defined(_XVEC_VNNI_INT16)
    else if constexpr (_Op == op::wusd)  return _Acc(_mm_dpwusd_epi32(w, x, y));
    else if constexpr (_Op == op::wusds) return _Acc(_mm_dpwusds_epi32(w, x, y));
    else if constexpr (_Op == op::wuud)  return _Acc(_mm_dpwuud_epi32(w, x, y));
    else if constexpr (_Op == op::wuuds) return _Acc(_mm_dpwuuds_epi32(w, x, y));
#endif
    else static_assert(detail::dependent_false<_Acc>, "Unsupported VNNI opcode for this target");
  }
  else if constexpr (width == 8)
  {
    if constexpr (_Op == op::busd)  return _Acc(_mm256_dpbusd_epi32(w, x, y));
    else if constexpr (_Op == op::busds) return _Acc(_mm256_dpbusds_epi32(w, x, y));
    else if constexpr (_Op == op::wssd)  return _Acc(_mm256_dpwssd_epi32(w, x, y));
    else if constexpr (_Op == op::wssds) return _Acc(_mm256_dpwssds_epi32(w, x, y));
#if defined(_XVEC_VNNI_INT8)
    else if constexpr (_Op == op::bssd)  return _Acc(_mm256_dpbssd_epi32(w, x, y));
    else if constexpr (_Op == op::bssds) return _Acc(_mm256_dpbssds_epi32(w, x, y));
    else if constexpr (_Op == op::buud)  return _Acc(_mm256_dpbuud_epi32(w, x, y));
    else if constexpr (_Op == op::buuds) return _Acc(_mm256_dpbuuds_epi32(w, x, y));
#endif
#if defined(_XVEC_VNNI_INT16)
    else if constexpr (_Op == op::wusd)  return _Acc(_mm256_dpwusd_epi32(w, x, y));
    else if constexpr (_Op == op::wusds) return _Acc(_mm256_dpwusds_epi32(w, x, y));
    else if constexpr (_Op == op::wuud)  return _Acc(_mm256_dpwuud_epi32(w, x, y));
    else if constexpr (_Op == op::wuuds) return _Acc(_mm256_dpwuuds_epi32(w, x, y));
#endif
    else static_assert(detail::dependent_false<_Acc>, "Unsupported VNNI opcode for this target");
  }
  else if constexpr (width == 16)
  {
#if defined(__AVX512VNNI__) || defined(__AVX10_2__)
    if constexpr (_Op == op::busd)  return _Acc(_mm512_dpbusd_epi32(w, x, y));
    else if constexpr (_Op == op::busds) return _Acc(_mm512_dpbusds_epi32(w, x, y));
    else if constexpr (_Op == op::wssd)  return _Acc(_mm512_dpwssd_epi32(w, x, y));
    else if constexpr (_Op == op::wssds) return _Acc(_mm512_dpwssds_epi32(w, x, y));
    else
#endif
#if defined(__AVX10_2__)
    if constexpr (_Op == op::bssd)  return _Acc(_mm512_dpbssd_epi32(w, x, y));
    else if constexpr (_Op == op::bssds) return _Acc(_mm512_dpbssds_epi32(w, x, y));
    else if constexpr (_Op == op::buud)  return _Acc(_mm512_dpbuud_epi32(w, x, y));
    else if constexpr (_Op == op::buuds) return _Acc(_mm512_dpbuuds_epi32(w, x, y));
    else if constexpr (_Op == op::wusd)  return _Acc(_mm512_dpwusd_epi32(w, x, y));
    else if constexpr (_Op == op::wusds) return _Acc(_mm512_dpwusds_epi32(w, x, y));
    else if constexpr (_Op == op::wuud)  return _Acc(_mm512_dpwuud_epi32(w, x, y));
    else if constexpr (_Op == op::wuuds) return _Acc(_mm512_dpwuuds_epi32(w, x, y));
    else static_assert(detail::dependent_false<_Acc>, "Unsupported VNNI opcode for this target");
#else
      // The target has ZMM registers, but this operation has only a VEX encoding.
      return chunked_vnni<_Op, 8>(a, b, acc);
#endif
  }
  else static_assert(detail::dependent_false<_Acc>, "Unsupported VNNI register width");
}

/// Apply a VNNI instruction to any number of accumulator elements, using as many registers as needed.
template<op _Op, int _Chunk = 0, typename _A, typename _B, vec_integral _Acc>
_Acc chunked_vnni(const _A& a, const _B& b, const _Acc& acc)
{
  using _InA = typename _A::value_type;
  using _InB = typename _B::value_type;
  // Chunk in groups so the inputs and the accumulator advance together.
  auto wrapper = [](auto x, auto y, auto w) {
    return vnni_impl<_Op>(simd_bit_cast<_InA>(x), simd_bit_cast<_InB>(y), w);
  };
  return chunked_invoke<_Chunk>(wrapper, simd_bit_cast<std::uint32_t>(a), simd_bit_cast<std::uint32_t>(b), acc);
}

} // namespace detail_vnni
#endif

// Saturating instructions use the same operand constraints as their wrapping counterparts.
/// @defgroup x86_vnni VNNI integer dot products
/// @ingroup x86_intrin
/// Each 32-bit accumulator lane receives the sum of four byte products or two
/// 16-bit word products from corresponding lanes of the two input vectors.
/// Mixed signed and unsigned inputs may be supplied in either order. The
/// accumulator is unsigned only when both inputs are unsigned. Names ending
/// in `s` saturate to the accumulator's range; the other forms wrap.
/// @{
#if defined(_XVEC_VNNI_BASE)
template<typename _A, typename _B, typename _Acc>
requires detail_vnni::operands_for<detail_vnni::op::busd, _A, _B, _Acc>
_Acc dpbusd(const _A& a, const _B& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::busd>(a, b, acc); }

template<typename _A, typename _B, typename _Acc>
requires detail_vnni::operands_for<detail_vnni::op::busd, _A, _B, _Acc>
_Acc dpbusds(const _A& a, const _B& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::busds>(a, b, acc); }

template<typename _A, typename _Acc>
requires detail_vnni::operands_for<detail_vnni::op::wssd, _A, _A, _Acc>
_Acc dpwssd(const _A& a, const _A& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::wssd>(a, b, acc); }

template<typename _A, typename _Acc>
requires detail_vnni::operands_for<detail_vnni::op::wssd, _A, _A, _Acc>
_Acc dpwssds(const _A& a, const _A& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::wssds>(a, b, acc); }
#endif

#if defined(_XVEC_VNNI_INT8)
template<typename _A, typename _Acc, typename _B = _A>
requires detail_vnni::operands_for<detail_vnni::op::bssd, _A, _B, _Acc>
_Acc dpbssd(const _A& a, const _B& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::bssd>(a, b, acc); }

template<typename _A, typename _Acc, typename _B = _A>
requires detail_vnni::operands_for<detail_vnni::op::bssd, _A, _B, _Acc>
_Acc dpbssds(const _A& a, const _B& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::bssds>(a, b, acc); }

template<typename _A, typename _Acc, typename _B = _A>
requires detail_vnni::operands_for<detail_vnni::op::buud, _A, _B, _Acc>
_Acc dpbuud(const _A& a, const _B& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::buud>(a, b, acc); }

template<typename _A, typename _Acc, typename _B = _A>
requires detail_vnni::operands_for<detail_vnni::op::buud, _A, _B, _Acc>
_Acc dpbuuds(const _A& a, const _B& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::buuds>(a, b, acc); }
#endif

#if defined(_XVEC_VNNI_INT16)
template<typename _A, typename _B, typename _Acc>
requires detail_vnni::operands_for<detail_vnni::op::wusd, _A, _B, _Acc>
_Acc dpwusd(const _A& a, const _B& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::wusd>(a, b, acc); }

template<typename _A, typename _B, typename _Acc>
requires detail_vnni::operands_for<detail_vnni::op::wusd, _A, _B, _Acc>
_Acc dpwusds(const _A& a, const _B& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::wusds>(a, b, acc); }

template<typename _A, typename _Acc>
requires detail_vnni::operands_for<detail_vnni::op::wuud, _A, _A, _Acc>
_Acc dpwuud(const _A& a, const _A& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::wuud>(a, b, acc); }

template<typename _A, typename _Acc>
requires detail_vnni::operands_for<detail_vnni::op::wuud, _A, _A, _Acc>
_Acc dpwuuds(const _A& a, const _A& b, const _Acc& acc)
  { return detail_vnni::chunked_vnni<detail_vnni::op::wuuds>(a, b, acc); }
#endif
/// @}

} // End of simd::x86 namespace
