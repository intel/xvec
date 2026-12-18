//===----------------------------------------------------------------------===//
//
// Copyright (C) 2021 Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <iostream>

#include "TypesToTest.hpp"
#include "SimdTestUtilities.hpp"

using namespace xvec;

BOOST_AUTO_TEST_CASE_TEMPLATE(ToUnderlying, TypeParam, EnumSimdTypes)
{
  SimdTestFixture<TypeParam> f;
  using _Tp = typename TypeParam::value_type;
  using _Under = std::underlying_type_t<_Tp>;

  const auto expected = applyUnary (f.v0, [](auto v) -> _Under { return static_cast<_Under>(v); });
  const auto computed = to_underlying(f.v0);
  BOOST_SIMD_EQUAL(computed, expected);
}

using SignConversionTypes = mp11::mp_push_back<IntegerSimdTypes, simd::vec<char16_t, 7>>;

BOOST_AUTO_TEST_CASE_TEMPLATE(SignConversions, TypeParam, SignConversionTypes)
{
  using T = typename TypeParam::value_type;
  using S = std::make_signed_t<T>;
  using U = std::make_unsigned_t<T>;
  const TypeParam v([](auto i) -> T {
    constexpr U values[] = {std::numeric_limits<U>::max(), U(0), U(1),
                            static_cast<U>(std::numeric_limits<S>::min())};
    return static_cast<T>(values[i % 4]);
  });
  BOOST_SIMD_EQUAL(to_signed(v), applyUnary(v, [](T e) { return static_cast<S>(e); }));
  BOOST_SIMD_EQUAL(to_unsigned(v), applyUnary(v, [](T e) { return static_cast<U>(e); }));
}

// On LP64, long and long long have the same size but different ranks.
enum class LongLongEnum : long long { negative = -1, zero, positive };
using EnumSignConversionTypes = mp11::mp_append<EnumSimdTypes, ByteSimdTypes, mp11::mp_list<simd::vec<LongLongEnum, 3>>>;

BOOST_AUTO_TEST_CASE_TEMPLATE(EnumSignConversions, TypeParam, EnumSignConversionTypes)
{
  using E = typename TypeParam::value_type;
  using I = std::underlying_type_t<E>;
  const TypeParam v([](auto i) { return static_cast<E>(int(i % 3) - 1); });
  BOOST_SIMD_EQUAL(to_signed(v), applyUnary(v, [](E e) { return static_cast<std::make_signed_t<I>>(e); }));
  BOOST_SIMD_EQUAL(to_unsigned(v), applyUnary(v, [](E e) { return static_cast<std::make_unsigned_t<I>>(e); }));
}

template<typename V> concept NoSignConversion =
  !requires(const V& v) { to_signed(v); } && !requires(const V& v) { to_unsigned(v); };

static_assert(NoSignConversion<simd::vec<float>> && NoSignConversion<simd::vec<Meters>> &&
              NoSignConversion<simd::mask<int>>);

#ifdef _XVEC_HAS_CONSTEXPR
static_assert(to_signed(simd::vec<unsigned, 4>(~0u))[1] == -1);
static_assert(to_unsigned(simd::vec<int, 4>(-1))[1] == ~0u);
#endif
