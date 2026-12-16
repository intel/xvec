//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TypesToTest.hpp"
#include "SimdTestUtilities.hpp"

#if defined(__FLT16_MIN__)
using Fp16SimdTypes = to_simd<Fp16FloatTypes>;

BOOST_AUTO_TEST_CASE_TEMPLATE(DotFp16, TypeParam, Fp16SimdTypes)
{
  // Small integer inputs keep every partial sum exact in FP32, in any order.
  const TypeParam lhs = GetRandomVector<TypeParam>(8);
  const TypeParam rhs = GetRandomVector<TypeParam>(8);

  float expected = 0.0f;
  for (int i = 0; i < TypeParam::size(); ++i)
    expected += float(lhs[i]) * float(rhs[i]);

  BOOST_TEST(xvec::simd::dot(lhs, rhs, 0.0f) == expected);
  BOOST_TEST(xvec::simd::dot(lhs, rhs, 100.0f) == expected + 100.0f);
}

// Non-float initializers must resolve to the generic overload rather than being ambiguous.
BOOST_AUTO_TEST_CASE(DotFp16OtherInitializers)
{
  using Vec = xvec::simd::vec<_Float16, 8>;
  const Vec ones(1.f16);
  BOOST_TEST(xvec::simd::dot(ones, ones, 0.0) == 8.0);
  BOOST_TEST(xvec::simd::dot(ones, ones, 1) == 9);
  BOOST_TEST(xvec::simd::dot(ones, ones) == 8.f16);
}

// An even size that is not a multiple of the register size exercises the partial final chunk.
BOOST_AUTO_TEST_CASE(DotFp16PartialChunk)
{
  using Vec = xvec::simd::vec<_Float16, 34>;
  const Vec lhs = GetRandomVector<Vec>(8);
  const Vec rhs = GetRandomVector<Vec>(8);

  float expected = 0.0f;
  for (int i = 0; i < Vec::size(); ++i)
    expected += float(lhs[i]) * float(rhs[i]);

  BOOST_TEST(xvec::simd::dot(lhs, rhs, 100.0f) == expected + 100.0f);
}

// Products and sums are formed in FP32, so values that would overflow or
// stall in FP16 arithmetic must still give exact results.
BOOST_AUTO_TEST_CASE_TEMPLATE(DotFp16AccumulatesInFp32, TypeParam, Fp16SimdTypes)
{
  // 300 * 300 exceeds the largest FP16 value (65504) when multiplied.
  const TypeParam big(300.f16);
  BOOST_TEST(xvec::simd::dot(big, big, 0.0f) == 90000.0f * TypeParam::size());

  // 2048 + 1 is not representable in FP16, so FP16 accumulation would stall.
  const TypeParam ones(1.f16);
  BOOST_TEST(xvec::simd::dot(ones, ones, 2048.0f) == 2048.0f + TypeParam::size());
}

#if defined(_XVEC_HAS_CONSTEXPR)
constexpr float constexprDot()
{
  using Vec = xvec::simd::vec<_Float16, 5>;
  const Vec lhs = xvec::simd::iota<Vec> + 1.f16;
  const Vec rhs = 2.f16 * xvec::simd::iota<Vec> - 3.f16;
  return xvec::simd::dot(lhs, rhs, 10.0f);
}

// 10 + (1*-3) + (2*-1) + (3*1) + (4*3) + (5*5) = 45
static_assert(constexprDot() == 45.0f);
#endif

#else // __FLT16_MIN__

// Keep the suite non-empty on targets without FP16 support.
BOOST_AUTO_TEST_CASE(Fp16Unavailable)
{
  BOOST_TEST(true);
}
#endif // __FLT16_MIN__

template<typename _L, typename _R, typename _Size>
void checkDotInt(int limit)
{
  using LV = xvec::simd::vec<_L, _Size::value>;
  using RV = xvec::simd::vec<_R, _Size::value>;
  const LV lhs = GetRandomVector<LV>(limit);
  const RV rhs = GetRandomVector<RV>(limit);
  std::uint32_t expected = 7;
  for (int i = 0; i < _Size::value; ++i)
    expected += std::uint32_t(std::int32_t(lhs[i])) * std::uint32_t(std::int32_t(rhs[i]));
  BOOST_TEST(xvec::simd::dot(lhs, rhs, 7) == std::int32_t(expected));
}

BOOST_AUTO_TEST_CASE_TEMPLATE(DotIntU8S8, TypeParam, AllSizes)
{ checkDotInt<std::uint8_t, std::int8_t, TypeParam>(100); }

BOOST_AUTO_TEST_CASE_TEMPLATE(DotIntS8U8, TypeParam, AllSizes)
{ checkDotInt<std::int8_t, std::uint8_t, TypeParam>(100); }

BOOST_AUTO_TEST_CASE_TEMPLATE(DotIntU8U8, TypeParam, AllSizes)
{ checkDotInt<std::uint8_t, std::uint8_t, TypeParam>(255); }

BOOST_AUTO_TEST_CASE_TEMPLATE(DotIntS8S8, TypeParam, AllSizes)
{ checkDotInt<std::int8_t, std::int8_t, TypeParam>(127); }

BOOST_AUTO_TEST_CASE_TEMPLATE(DotIntS16, TypeParam, AllSizes)
{ checkDotInt<std::int16_t, std::int16_t, TypeParam>(30000); }

BOOST_AUTO_TEST_CASE_TEMPLATE(DotIntU16U16, TypeParam, AllSizes)
{ checkDotInt<std::uint16_t, std::uint16_t, TypeParam>(60000); }

BOOST_AUTO_TEST_CASE_TEMPLATE(DotIntU16S16, TypeParam, AllSizes)
{ checkDotInt<std::uint16_t, std::int16_t, TypeParam>(30000); }

BOOST_AUTO_TEST_CASE_TEMPLATE(DotIntS16U16, TypeParam, AllSizes)
{ checkDotInt<std::int16_t, std::uint16_t, TypeParam>(30000); }

// Extreme values overflow 32 bits and must wrap rather than saturate.
BOOST_AUTO_TEST_CASE(DotIntWraps)
{
  using V = xvec::simd::vec<std::int16_t, 8>;
  const V m(std::int16_t(-32768));
  // 8 * 2^30 = 2^33, which wraps to 0; plus init.
  BOOST_TEST(xvec::simd::dot(m, m, 5) == 5);
}

// Extreme values of each signedness combination, including products that exceed the signed range.
BOOST_AUTO_TEST_CASE(DotIntExtremes)
{
  using U = xvec::simd::vec<std::uint8_t, 37>;
  using S = xvec::simd::vec<std::int8_t, 37>;
  BOOST_TEST(xvec::simd::dot(U(std::uint8_t(255)), U(std::uint8_t(255))) == 37 * 255 * 255);
  BOOST_TEST(xvec::simd::dot(S(std::int8_t(-128)), S(std::int8_t(-128)), 3) == 37 * 128 * 128 + 3);
  BOOST_TEST(xvec::simd::dot(S(std::int8_t(-128)), S(std::int8_t(127))) == -37 * 128 * 127);
  BOOST_TEST(xvec::simd::dot(U(std::uint8_t(255)), S(std::int8_t(-128))) == -37 * 255 * 128);

  using U16 = xvec::simd::vec<std::uint16_t, 37>;
  using S16 = xvec::simd::vec<std::int16_t, 37>;
  const std::uint32_t uu = std::uint32_t(37) * 65535u * 65535u;
  BOOST_TEST(xvec::simd::dot(U16(std::uint16_t(65535)), U16(std::uint16_t(65535))) == std::int32_t(uu));
  const std::uint32_t us = std::uint32_t(0) - std::uint32_t(37) * 65535u * 32768u;
  BOOST_TEST(xvec::simd::dot(U16(std::uint16_t(65535)), S16(std::int16_t(-32768))) == std::int32_t(us));
}

template<typename L, typename R, typename... Init>
concept CanDot = requires(const L& lhs, const R& rhs, Init... init) { xvec::simd::dot(lhs, rhs, init...); };

static_assert(!CanDot<xvec::simd::vec<int, 3>, xvec::simd::vec<int, 4>>);
static_assert(!CanDot<xvec::simd::vec<int, 3>, xvec::simd::vec<int, 4>, int>);

// The default result type is the element product type, so narrow integers accumulate in int.
static_assert(std::is_same_v<decltype(xvec::simd::dot(std::declval<xvec::simd::vec<std::int8_t, 4>>(),
                                                      std::declval<xvec::simd::vec<std::uint8_t, 4>>())), int>);
static_assert(std::is_same_v<decltype(xvec::simd::dot(std::declval<xvec::simd::vec<std::uint32_t, 4>>(),
                                                      std::declval<xvec::simd::vec<std::int32_t, 4>>())), std::uint32_t>);
static_assert(std::is_same_v<decltype(xvec::simd::dot(std::declval<xvec::simd::vec<std::int16_t, 4>>(),
                                                      std::declval<xvec::simd::vec<float, 4>>())), float>);
static_assert(std::is_same_v<decltype(xvec::simd::dot(std::declval<xvec::simd::vec<float, 4>>(),
                                                      std::declval<xvec::simd::vec<double, 4>>(), 0)), int>);

// A wider init widens the whole accumulation, so nothing wraps within the wider type.
BOOST_AUTO_TEST_CASE(DotWiderInit)
{
  using V8 = xvec::simd::vec<std::int8_t, 37>;
  const std::int64_t base = std::int64_t(1) << 40;
  const auto r8 = xvec::simd::dot(V8(std::int8_t(127)), V8(std::int8_t(127)), base);
  static_assert(std::is_same_v<std::remove_const_t<decltype(r8)>, std::int64_t>);
  BOOST_TEST(r8 == base + 37 * 127 * 127);

  using V16 = xvec::simd::vec<std::int16_t, 8>;
  const V16 m(std::int16_t(-32768));
  BOOST_TEST(xvec::simd::dot(m, m, std::int64_t(0)) == std::int64_t(1) << 33);
  BOOST_TEST(xvec::simd::dot(m, m, std::int32_t(0)) == 0);
}

// A narrower init is accumulated at the wider product type, then truncated at the end.
BOOST_AUTO_TEST_CASE(DotNarrowInit)
{
  using V16 = xvec::simd::vec<std::int16_t, 3>;
  const auto r = xvec::simd::dot(V16(std::int16_t(100)), V16(std::int16_t(100)), std::int8_t(1));
  static_assert(std::is_same_v<std::remove_const_t<decltype(r)>, std::int8_t>);
  BOOST_TEST(r == static_cast<std::int8_t>(30001));
}

// A higher-precision init is used for the whole floating-point accumulation.
BOOST_AUTO_TEST_CASE(DotWiderFloatInit)
{
  using V = xvec::simd::vec<float, 3>;
  const auto r = xvec::simd::dot(V(1.0f), V(1.0f), 16777216.0);
  static_assert(std::is_same_v<std::remove_const_t<decltype(r)>, double>);
  BOOST_TEST(r == 16777219.0);
}

#if defined(_XVEC_HAS_CONSTEXPR)
constexpr std::int32_t constexprDotInt()
{
  using A = xvec::simd::vec<std::uint8_t, 5>;
  using B = xvec::simd::vec<std::int8_t, 5>;
  const A a = xvec::simd::iota<A> + std::uint8_t(1);
  const B b = B(std::int8_t(2)) * xvec::simd::iota<B> - B(std::int8_t(3));
  return xvec::simd::dot(a, b, 10);
}
static_assert(constexprDotInt() == 45);
#endif

// long double cannot be vectorized, so accumulation falls back to scalars.
BOOST_AUTO_TEST_CASE(DotLongDoubleInitializer)
{
  using V = xvec::simd::vec<float, 3>;
  BOOST_TEST(xvec::simd::dot(V(1.0f), V(2.0f), 0.5L) == 6.5L);
  static_assert(std::is_same_v<decltype(xvec::simd::dot(V(1.0f), V(1.0f), 0.0L)), long double>);
}
