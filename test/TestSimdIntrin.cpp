//===----------------------------------------------------------------------===//
//
// Copyright (C) 2021 Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TypesToTest.hpp"
#include "SimdTestUtilities.hpp"

#if defined(__GFNI__) && !defined(_XVEC_FORCE_SCALAR)

using namespace xvec::simd::x86;

using Uint8SimdTypes = boost::mp11::mp_product<to_vec, boost::mp11::mp_list<uint8_t>, AllSizes>;
BOOST_AUTO_TEST_CASE_TEMPLATE(Gfni, TypeParam, Uint8SimdTypes)
{
  SimdTestFixture<TypeParam> f;

  // This GFNI control word reverse the bits in a byte.
  uint64_t revBits = 0x8040201008040201;

  // Scalar call reference implementation - reverse and invert the bits.
  auto ref = [](uint8_t b) -> uint8_t 
  { uint8_t r = 0;
    for (int i=0; i<8; ++i)
      r = (r << 1) | ((b >> i) & 1);
    return r ^ 0xff;
  };

  // The raw form requires exact multiples of 8 bytes to work properly, and is
  // then called with one matrix element for each block of 8.
  constexpr int roundedSize = (TypeParam::size() + 7) & ~7;
  auto as64 = grow<roundedSize>(f.v0);
  auto m64 = xvec::simd::vec<uint64_t, roundedSize / 8>(revBits);
  auto computedRaw = xvec::simd::x86::gf2p8affine<0xff>(as64, m64);
  auto expectedRaw = applyUnary(as64, [&](auto b) -> uint8_t { return ref(b); });
  BOOST_SIMD_EQUAL(computedRaw, expectedRaw);

  // The refined form takes a single 64-bit matrix and applies it to however
  // many bytes are provided.
  auto expectedRefined = applyUnary(f.v0, [&](auto b) -> uint8_t { return ref(b); });
  auto computedRefined = xvec::simd::x86::gf2p8affine<0xff>(f.v0, revBits);
  BOOST_SIMD_EQUAL(computedRefined, expectedRefined);
}
#else
// On machines without GFNI then this test file will be empty. Provide at least
// something, so that boost doesn't complain of an empty test.
BOOST_AUTO_TEST_CASE(GfniUnavailable)
{
  BOOST_TEST(true);
}
#endif

#if defined(__AVX10_2__) && !defined(_XVEC_FORCE_SCALAR)
using Fp16SimdTypes = to_simd<Fp16FloatTypes>;
// Include an even, non-register-aligned size to exercise the partial final chunk.
using DpphpsTypes = mp11::mp_set_push_back<Fp16SimdTypes, xvec::simd::vec<_Float16, 34>>;
BOOST_AUTO_TEST_CASE_TEMPLATE(Dpphps, TypeParam, DpphpsTypes)
{
  if constexpr (TypeParam::size() % 2 != 0)
  {
    // Odd sizes get rejected.
    using Acc = xvec::simd::vec<float, (TypeParam::size() + 1) / 2>;
    static_assert(!requires(TypeParam v, Acc w) { xvec::simd::x86::dpphps(v, v, w); });
  }
  else
  {
    using Acc = xvec::simd::vec<float, TypeParam::size() / 2>;
    const TypeParam a = GetRandomVector<TypeParam>(8);
    const TypeParam b = GetRandomVector<TypeParam>(8);
    const Acc acc = xvec::simd::iota<Acc>;

    float pairSum[Acc::size()]{};
    for (int i = 0; i < TypeParam::size(); ++i)
      pairSum[i / 2] += float(a[i]) * float(b[i]);

    const Acc withAcc = xvec::simd::x86::dpphps(a, b, acc);
    const Acc fromZero = xvec::simd::x86::dpphps(a, b, Acc(0.0f));
    for (int i = 0; i < Acc::size(); ++i)
    {
      BOOST_TEST(withAcc[i] == acc[i] + pairSum[i]);
      BOOST_TEST(fromZero[i] == pairSum[i]);
    }
  }
}
#endif

#if (defined(_XVEC_VNNI_BASE) || defined(_XVEC_VNNI_INT8) || defined(_XVEC_VNNI_INT16)) && !defined(_XVEC_FORCE_SCALAR)
template<typename _A, typename _B, typename _Acc, bool _Sat, typename _Fn>
void checkVnni(_Fn fn, int per, int limit)
{
  const _A a = GetRandomVector<_A>(limit);
  const _B b = GetRandomVector<_B>(limit);
  using T = typename _Acc::value_type;
  const _Acc acc([](auto i) -> T {
    return i % 3 == 0 ? std::numeric_limits<T>::max() :
           i % 3 == 1 ? std::numeric_limits<T>::min() : T(i);
  });
  const _Acc r = fn(a, b, acc);
  for (int i = 0; i < _Acc::size(); ++i)
  {
    std::int64_t sum = acc[i];
    for (int j = 0; j < per; ++j)
      sum += std::int64_t(a[per * i + j]) * std::int64_t(b[per * i + j]);
    if constexpr (_Sat)
      sum = std::clamp<std::int64_t>(sum, std::numeric_limits<T>::min(), std::numeric_limits<T>::max());
    BOOST_TEST(r[i] == static_cast<T>(sum));
  }
}

// AllSizes gives the input element count; the accumulator count is derived from it so
// that inputs stay within compiler vector limits, rounded down to whole groups of inputs.
template<int _N, int _Per>
inline constexpr int vnniAccs = std::max(1, _N / _Per);

#if defined(_XVEC_VNNI_BASE)
BOOST_AUTO_TEST_CASE_TEMPLATE(Dpbusd, TypeParam, AllSizes)
{
  using Acc = xvec::simd::vec<std::int32_t, vnniAccs<TypeParam::value, 4>>;
  using U = xvec::simd::vec<std::uint8_t, 4 * vnniAccs<TypeParam::value, 4>>;
  using I = xvec::simd::vec<std::int8_t, 4 * vnniAccs<TypeParam::value, 4>>;
  checkVnni<U, I, Acc, true>([](auto a, auto b, auto c) { return xvec::simd::x86::dpbusds(a, b, c); }, 4, 100);
  checkVnni<I, U, Acc, true>([](auto a, auto b, auto c) { return xvec::simd::x86::dpbusds(a, b, c); }, 4, 100);

  // char is a distinct type, so test it as well.
  using C = xvec::simd::vec<char, 4 * vnniAccs<TypeParam::value, 4>>;
  using Other = std::conditional_t<std::is_signed_v<char>, U, I>;
  checkVnni<C, Other, Acc, false>([](auto a, auto b, auto c) { return xvec::simd::x86::dpbusd(a, b, c); }, 4, 100);

  // Swapped operand order gives the same result.
  const U u = GetRandomVector<U>(100);
  const I i = GetRandomVector<I>(100);
  BOOST_TEST(xvec::simd::all_of(xvec::simd::x86::dpbusd(i, u, Acc(0)) == xvec::simd::x86::dpbusd(u, i, Acc(0))));
}

BOOST_AUTO_TEST_CASE_TEMPLATE(Dpwssd, TypeParam, AllSizes)
{
  using Acc = xvec::simd::vec<std::int32_t, vnniAccs<TypeParam::value, 2>>;
  using H = xvec::simd::vec<std::int16_t, 2 * vnniAccs<TypeParam::value, 2>>;
  static_assert(requires(H h, Acc acc) {
    xvec::simd::x86::dpwssd<H, Acc>(h, std::int16_t{1}, acc);
    xvec::simd::x86::dpwssds<H, Acc>(h, std::int16_t{1}, acc);
  });
  checkVnni<H, H, Acc, false>([](auto a, auto b, auto c) { return xvec::simd::x86::dpwssd(a, b, c); }, 2, 30000);
  checkVnni<H, H, Acc, true>([](auto a, auto b, auto c) { return xvec::simd::x86::dpwssds(a, b, c); }, 2, 30000);
}

// Wrapping and saturating forms differ only on overflow.
BOOST_AUTO_TEST_CASE(DpwssdWrapAndSaturate)
{
  using Acc = xvec::simd::vec<std::int32_t, 4>;
  using H = xvec::simd::vec<std::int16_t, 8>;
  const H m(std::int16_t(-32768));
  const Acc top(0x7fffffff);
  BOOST_TEST(xvec::simd::x86::dpwssd(m, m, top)[0] == std::int32_t(0x7fffffffu + 0x80000000u));
  BOOST_TEST(xvec::simd::x86::dpwssds(m, m, top)[0] == 0x7fffffff);
}
#endif

#if defined(_XVEC_VNNI_INT8)
BOOST_AUTO_TEST_CASE_TEMPLATE(DpSameSignBytes, TypeParam, AllSizes)
{
  using namespace xvec::simd;
  using S = vec<std::int8_t, 4 * vnniAccs<TypeParam::value, 4>>;
  using U = vec<std::uint8_t, 4 * vnniAccs<TypeParam::value, 4>>;
  using I32 = vec<std::int32_t, vnniAccs<TypeParam::value, 4>>;
  using U32 = vec<std::uint32_t, vnniAccs<TypeParam::value, 4>>;
  checkVnni<S, S, I32, false>(x86::dpbssd<S, I32>, 4, 127);
  checkVnni<S, S, I32, true>(x86::dpbssds<S, I32>, 4, 127);
  checkVnni<U, U, U32, false>(x86::dpbuud<U, U32>, 4, 255);
  checkVnni<U, U, U32, true>(x86::dpbuuds<U, U32>, 4, 255);
}

#endif

#if defined(_XVEC_VNNI_INT16)
BOOST_AUTO_TEST_CASE_TEMPLATE(DpUnsignedWords, TypeParam, AllSizes)
{
  using namespace xvec::simd;
  using S = vec<std::int16_t, 2 * vnniAccs<TypeParam::value, 2>>;
  using U = vec<std::uint16_t, 2 * vnniAccs<TypeParam::value, 2>>;
  using I32 = vec<std::int32_t, vnniAccs<TypeParam::value, 2>>;
  using U32 = vec<std::uint32_t, vnniAccs<TypeParam::value, 2>>;
  static_assert(requires(U u, U32 acc) {
    x86::dpwuud<U, U32>(u, std::uint16_t{1}, acc);
    x86::dpwuuds<U, U32>(u, std::uint16_t{1}, acc);
  });
  checkVnni<U, U, U32, false>(x86::dpwuud<U, U32>, 2, 65535);
  checkVnni<U, U, U32, true>(x86::dpwuuds<U, U32>, 2, 65535);
  checkVnni<U, S, I32, false>(x86::dpwusd<U, S, I32>, 2, 32767);
  checkVnni<S, U, I32, false>(x86::dpwusd<S, U, I32>, 2, 32767);
  checkVnni<U, S, I32, true>(x86::dpwusds<U, S, I32>, 2, 32767);
  checkVnni<S, U, I32, true>(x86::dpwusds<S, U, I32>, 2, 32767);
}
#endif
#endif
