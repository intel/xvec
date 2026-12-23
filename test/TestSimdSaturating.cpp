//===----------------------------------------------------------------------===//
//
// Copyright (C) 2021 Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TypesToTest.hpp"
#include "SimdTestUtilities.hpp"
#include <xvec/detail/compat.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>

/// Loads repeating values from an array.
template<typename Simd, typename T, std::size_t N>
constexpr Simd makeSimdFromValues(const std::array<T, N>& values)
{
  return Simd([&](auto i) { return values[i % N]; });
}

BOOST_AUTO_TEST_CASE_TEMPLATE(SatAdd, TypeParam, IntegerSimdTypes)
{
  using _Tp = typename TypeParam::value_type;

  constexpr auto lowest = std::numeric_limits<_Tp>::min();
  constexpr auto highest = std::numeric_limits<_Tp>::max();

  constexpr auto expected_add = [](_Tp lhs, _Tp rhs) {
    return xvec::simd::detail::saturating_add(lhs, rhs);
  };

  // Different elements exercise ordinary addition, zero, both endpoints,
  // upper saturation, and both operand orders.
  constexpr std::array lhsValues{
    _Tp(20),
    _Tp(0),
    lowest,
    highest,
    highest,
    _Tp(1),
  };

  constexpr std::array rhsValues{
    _Tp(22),
    _Tp(0),
    _Tp(0),
    _Tp(0),
    _Tp(1),
    highest,
  };

  const auto lhs = makeSimdFromValues<TypeParam>(lhsValues);
  const auto rhs = makeSimdFromValues<TypeParam>(rhsValues);

  BOOST_TEST(
    to_array(saturating_add(lhs, rhs)) ==
      applyBinaryToArray(lhs, rhs, expected_add),
    boost::test_tools::per_element());

#if defined(_XVEC_HAS_CONSTEXPR)
  {
    constexpr auto constexprLhs =
      makeSimdFromValues<TypeParam>(lhsValues);
    constexpr auto constexprRhs =
      makeSimdFromValues<TypeParam>(rhsValues);

    static_assert(
      to_array(saturating_add(constexprLhs, constexprRhs)) ==
      applyBinaryToArray(constexprLhs, constexprRhs, expected_add));
  }
#endif

  if constexpr (std::signed_integral<_Tp>) {
    // Exercise lower saturation, values adjacent to both endpoints, and
    // ordinary addition of operands with opposite signs.
    constexpr std::array signedLhsValues{
      lowest,
      _Tp(-1),
      highest,
      lowest,
      _Tp(42),
      _Tp(-20),
    };

    constexpr std::array signedRhsValues{
      _Tp(-1),
      lowest,
      _Tp(-1),
      _Tp(1),
      _Tp(-20),
      _Tp(42),
    };

    const auto signedLhs =
      makeSimdFromValues<TypeParam>(signedLhsValues);
    const auto signedRhs =
      makeSimdFromValues<TypeParam>(signedRhsValues);

    BOOST_TEST(
      to_array(saturating_add(signedLhs, signedRhs)) ==
        applyBinaryToArray(signedLhs, signedRhs, expected_add),
      boost::test_tools::per_element());

#if defined(_XVEC_HAS_CONSTEXPR)
    {
      constexpr auto constexprLhs =
        makeSimdFromValues<TypeParam>(signedLhsValues);
      constexpr auto constexprRhs =
        makeSimdFromValues<TypeParam>(signedRhsValues);

      static_assert(
        to_array(saturating_add(constexprLhs, constexprRhs)) ==
        applyBinaryToArray(
          constexprLhs, constexprRhs, expected_add));
    }
#endif
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(SatSub, TypeParam, IntegerSimdTypes)
{
  using _Tp = typename TypeParam::value_type;

  constexpr auto lowest = std::numeric_limits<_Tp>::min();
  constexpr auto highest = std::numeric_limits<_Tp>::max();

  constexpr auto expected_sub = [](_Tp lhs, _Tp rhs) {
    return xvec::simd::detail::saturating_sub(lhs, rhs);
  };

  // Different elements exercise ordinary subtraction, zero, exact
  // endpoints, and lower saturation.
  constexpr std::array lhsValues{
    _Tp(42),
    _Tp(42),
    lowest,
    highest,
    highest,
    lowest,
  };

  constexpr std::array rhsValues{
    _Tp(20),
    _Tp(42),
    _Tp(0),
    _Tp(0),
    highest,
    _Tp(1),
  };

  const auto lhs = makeSimdFromValues<TypeParam>(lhsValues);
  const auto rhs = makeSimdFromValues<TypeParam>(rhsValues);

  BOOST_TEST(
    to_array(saturating_sub(lhs, rhs)) ==
      applyBinaryToArray(lhs, rhs, expected_sub),
    boost::test_tools::per_element());

#if defined(_XVEC_HAS_CONSTEXPR)
  {
    constexpr auto constexprLhs =
      makeSimdFromValues<TypeParam>(lhsValues);
    constexpr auto constexprRhs =
      makeSimdFromValues<TypeParam>(rhsValues);

    static_assert(
      to_array(saturating_sub(constexprLhs, constexprRhs)) ==
      applyBinaryToArray(constexprLhs, constexprRhs, expected_sub));
  }
#endif

  if constexpr (std::signed_integral<_Tp>) {
    // Exercise upper saturation, values adjacent to both endpoints, and
    // ordinary subtraction involving negative values.
    constexpr std::array signedLhsValues{
      highest,
      lowest,
      highest,
      _Tp(20),
      _Tp(-20),
    };

    constexpr std::array signedRhsValues{
      _Tp(-1),
      _Tp(-1),
      _Tp(1),
      _Tp(-22),
      _Tp(22),
    };

    const auto signedLhs =
      makeSimdFromValues<TypeParam>(signedLhsValues);
    const auto signedRhs =
      makeSimdFromValues<TypeParam>(signedRhsValues);

    BOOST_TEST(
      to_array(saturating_sub(signedLhs, signedRhs)) ==
        applyBinaryToArray(signedLhs, signedRhs, expected_sub),
      boost::test_tools::per_element());

#if defined(_XVEC_HAS_CONSTEXPR)
    {
      constexpr auto constexprLhs =
        makeSimdFromValues<TypeParam>(signedLhsValues);
      constexpr auto constexprRhs =
        makeSimdFromValues<TypeParam>(signedRhsValues);

      static_assert(
        to_array(saturating_sub(constexprLhs, constexprRhs)) ==
        applyBinaryToArray(
          constexprLhs, constexprRhs, expected_sub));
    }
#endif
  } else {
    // Exercise unsigned underflow, exact zero, and a representable value
    // adjacent to the upper endpoint.
    constexpr std::array unsignedLhsValues{
      _Tp(0),
      _Tp(1),
      highest,
    };

    constexpr std::array unsignedRhsValues{
      _Tp(1),
      _Tp(1),
      _Tp(1),
    };

    const auto unsignedLhs =
      makeSimdFromValues<TypeParam>(unsignedLhsValues);
    const auto unsignedRhs =
      makeSimdFromValues<TypeParam>(unsignedRhsValues);

    BOOST_TEST(
      to_array(saturating_sub(unsignedLhs, unsignedRhs)) ==
        applyBinaryToArray(
          unsignedLhs, unsignedRhs, expected_sub),
      boost::test_tools::per_element());

#if defined(_XVEC_HAS_CONSTEXPR)
    {
      constexpr auto constexprLhs =
        makeSimdFromValues<TypeParam>(unsignedLhsValues);
      constexpr auto constexprRhs =
        makeSimdFromValues<TypeParam>(unsignedRhsValues);

      static_assert(
        to_array(saturating_sub(constexprLhs, constexprRhs)) ==
        applyBinaryToArray(
          constexprLhs, constexprRhs, expected_sub));
    }
#endif
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(SatMul, TypeParam, IntegerSimdTypes)
{
  using _Tp = typename TypeParam::value_type;

  constexpr auto lowest = std::numeric_limits<_Tp>::min();
  constexpr auto highest = std::numeric_limits<_Tp>::max();

  constexpr auto expected_mul = [](_Tp lhs, _Tp rhs) {
    return xvec::simd::detail::saturating_mul(lhs, rhs);
  };

  // Different elements exercise ordinary multiplication, zero, identity,
  // upper saturation, and both operand orders.
  constexpr std::array lhsValues{
    _Tp(6),
    _Tp(0),
    highest,
    highest,
    _Tp(1),
    highest,
    _Tp(2),
  };

  constexpr std::array rhsValues{
    _Tp(7),
    highest,
    _Tp(0),
    _Tp(1),
    highest,
    _Tp(2),
    highest,
  };

  const auto lhs = makeSimdFromValues<TypeParam>(lhsValues);
  const auto rhs = makeSimdFromValues<TypeParam>(rhsValues);

  BOOST_TEST(
    to_array(saturating_mul(lhs, rhs)) ==
      applyBinaryToArray(lhs, rhs, expected_mul),
    boost::test_tools::per_element());

#if defined(_XVEC_HAS_CONSTEXPR)
  {
    constexpr auto constexprLhs =
      makeSimdFromValues<TypeParam>(lhsValues);
    constexpr auto constexprRhs =
      makeSimdFromValues<TypeParam>(rhsValues);

    static_assert(
      to_array(saturating_mul(constexprLhs, constexprRhs)) ==
      applyBinaryToArray(constexprLhs, constexprRhs, expected_mul));
  }
#endif

  if constexpr (std::signed_integral<_Tp>) {
    // Exercise every sign combination, lower and upper saturation, both
    // operand orders, and multiplication of the lower endpoint by one.
    constexpr std::array signedLhsValues{
      _Tp(6),
      _Tp(-6),
      _Tp(-6),
      lowest,
      _Tp(2),
      highest,
      _Tp(-2),
      lowest,
      _Tp(-1),
      lowest,
      _Tp(1),
    };

    constexpr std::array signedRhsValues{
      _Tp(-7),
      _Tp(7),
      _Tp(-7),
      _Tp(2),
      lowest,
      _Tp(-2),
      highest,
      _Tp(-1),
      lowest,
      _Tp(1),
      lowest,
    };

    const auto signedLhs =
      makeSimdFromValues<TypeParam>(signedLhsValues);
    const auto signedRhs =
      makeSimdFromValues<TypeParam>(signedRhsValues);

    BOOST_TEST(
      to_array(saturating_mul(signedLhs, signedRhs)) ==
        applyBinaryToArray(signedLhs, signedRhs, expected_mul),
      boost::test_tools::per_element());

#if defined(_XVEC_HAS_CONSTEXPR)
    {
      constexpr auto constexprLhs =
        makeSimdFromValues<TypeParam>(signedLhsValues);
      constexpr auto constexprRhs =
        makeSimdFromValues<TypeParam>(signedRhsValues);

      static_assert(
        to_array(saturating_mul(constexprLhs, constexprRhs)) ==
        applyBinaryToArray(
          constexprLhs, constexprRhs, expected_mul));
    }
#endif
  }
}

BOOST_AUTO_TEST_CASE_TEMPLATE(SatDiv, TypeParam, IntegerSimdTypes)
{
  using _Tp = typename TypeParam::value_type;

  constexpr auto lowest = std::numeric_limits<_Tp>::min();
  constexpr auto highest = std::numeric_limits<_Tp>::max();

  constexpr auto expected_div = [](_Tp lhs, _Tp rhs) {
    return xvec::simd::detail::saturating_div(lhs, rhs);
  };

  // Different elements exercise ordinary division, a zero numerator, and
  // division by one. No divisor is zero.
  constexpr std::array lhsValues{
    _Tp(42),
    _Tp(0),
    highest,
  };

  constexpr std::array rhsValues{
    _Tp(2),
    _Tp(1),
    _Tp(1),
  };

  const auto lhs = makeSimdFromValues<TypeParam>(lhsValues);
  const auto rhs = makeSimdFromValues<TypeParam>(rhsValues);

  BOOST_TEST(
    to_array(saturating_div(lhs, rhs)) ==
      applyBinaryToArray(lhs, rhs, expected_div),
    boost::test_tools::per_element());

#if defined(_XVEC_HAS_CONSTEXPR)
  {
    constexpr auto constexprLhs =
      makeSimdFromValues<TypeParam>(lhsValues);
    constexpr auto constexprRhs =
      makeSimdFromValues<TypeParam>(rhsValues);

    static_assert(
      to_array(saturating_div(constexprLhs, constexprRhs)) ==
      applyBinaryToArray(constexprLhs, constexprRhs, expected_div));
  }
#endif

  if constexpr (std::signed_integral<_Tp>) {
    // Exercise all sign combinations and the only integral division that
    // requires saturation: lowest / -1.
    constexpr std::array signedLhsValues{
      lowest,
      _Tp(-42),
      _Tp(42),
      _Tp(-42),
      lowest,
    };

    constexpr std::array signedRhsValues{
      _Tp(1),
      _Tp(2),
      _Tp(-2),
      _Tp(-2),
      _Tp(-1),
    };

    const auto signedLhs =
      makeSimdFromValues<TypeParam>(signedLhsValues);
    const auto signedRhs =
      makeSimdFromValues<TypeParam>(signedRhsValues);

    BOOST_TEST(
      to_array(saturating_div(signedLhs, signedRhs)) ==
        applyBinaryToArray(signedLhs, signedRhs, expected_div),
      boost::test_tools::per_element());

#if defined(_XVEC_HAS_CONSTEXPR)
    {
      constexpr auto constexprLhs =
        makeSimdFromValues<TypeParam>(signedLhsValues);
      constexpr auto constexprRhs =
        makeSimdFromValues<TypeParam>(signedRhsValues);

      static_assert(
        to_array(saturating_div(constexprLhs, constexprRhs)) ==
        applyBinaryToArray(
          constexprLhs, constexprRhs, expected_div));
    }
#endif
  }
}

template<typename To, typename V>
void checkSaturatingCast(const V& value)
{
  const auto expected_cast = [](auto element) {
    return xvec::simd::detail::saturating_cast<To>(element);
  };

  BOOST_TEST(
    to_array(saturating_cast<To>(value)) ==
      applyUnaryToArray(value, expected_cast),
    boost::test_tools::per_element());
}

using FloatingCastTypes = mp11::mp_product<mp11::mp_list, FloatTypes, IntegerTypes>;

template<typename To, typename From>
concept CanSaturatingCast = requires (xvec::simd::vec<From> v) {
  xvec::simd::saturating_cast<To>(v);
};

// Unlike signed char and unsigned char, plain char is not a signed or unsigned
// integer type in [basic.fundamental], regardless of its underlying signedness.
static_assert(!CanSaturatingCast<char, int>);
static_assert(!CanSaturatingCast<char, float>);
static_assert(!CanSaturatingCast<int, char>);

template<typename TypeParam>
struct FloatingSatCastCases {
  using From = mp11::mp_first<TypeParam>;
  using To = mp11::mp_second<TypeParam>;
  using F = std::numeric_limits<From>;
  using I = std::numeric_limits<To>;

  // When the integer range contains every finite source magnitude, the
  // last representable input before saturation is simply F::max().
  static constexpr bool allFiniteFit = F::max_exponent <= I::digits;
  static constexpr double upper = 2.0 * (std::uint64_t{1} << (I::digits - 1));
  static constexpr From edge = allFiniteFit ? F::infinity() : From(upper);
  static constexpr From inside = allFiniteFit ? F::max() : From(upper - upper / 2 * F::epsilon());

  static constexpr auto values = std::to_array<From>({
    From(0.0), From(-0.0), F::quiet_NaN(), -F::quiet_NaN(), F::signaling_NaN(),
    F::infinity(), -F::infinity(),
    From(0.75), From(-0.75), From(42.75), From(-42.75),
    inside, -inside, edge, -edge, F::max(), F::lowest(),
    F::denorm_min(), -F::denorm_min(), F::min(), -F::min()
  });
  static constexpr auto expected = std::to_array<To>({
    0, 0, 0, 0, 0, I::max(), I::lowest(),
    0, 0, 42, I::is_signed ? -42 : 0,
    To(inside), I::is_signed ? To(-inside) : To(0), I::max(), I::lowest(),
    allFiniteFit ? To(F::max()) : I::max(),
    allFiniteFit && I::is_signed ? To(F::lowest()) : I::lowest(),
    0, 0, 0, 0
  });
  static_assert(values.size() == expected.size());
};

BOOST_AUTO_TEST_CASE_TEMPLATE(ScalarFloatingSatCastConstexpr, TypeParam, FloatingCastTypes)
{
  using Cases = FloatingSatCastCases<TypeParam>;
  using To = typename Cases::To;
  using xvec::simd::detail::saturating_cast;

  static_assert([] {
    for (std::size_t i = 0; i < Cases::values.size(); ++i) {
      const auto x = Cases::values[i];
      if (!__builtin_isnan(x) && saturating_cast<To>(x) != Cases::expected[i])
        return false;
    }
    return true;
  }());
  static_assert(!requires {
    typename std::integral_constant<To, saturating_cast<To>(Cases::F::quiet_NaN())>;
  });
}

BOOST_AUTO_TEST_CASE_TEMPLATE(ScalarFloatingSatCast, TypeParam, FloatingCastTypes)
{
  using Cases = FloatingSatCastCases<TypeParam>;
  using xvec::simd::detail::saturating_cast;

  for (std::size_t i = 0; i < Cases::values.size(); ++i)
    BOOST_TEST_CONTEXT("case " << i)
      BOOST_TEST(+saturating_cast<typename Cases::To>(Cases::values[i]) == +Cases::expected[i]);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(VectorFloatingSatCast, TypeParam, FloatingCastTypes)
{
  using Cases = FloatingSatCastCases<TypeParam>;
  using V = xvec::simd::vec<typename Cases::From, Cases::values.size()>;
  const auto input = xvec::simd::unchecked_load<V>(Cases::values);
  BOOST_TEST(to_array(saturating_cast<typename Cases::To>(input)) == Cases::expected,
             boost::test_tools::per_element());
}

BOOST_AUTO_TEST_CASE_TEMPLATE(ShortVectorFloatingSatCast, TypeParam, FloatingCastTypes)
{
  using Cases = FloatingSatCastCases<TypeParam>;
  auto check = []<int N>() {
    using V = xvec::simd::vec<typename Cases::From, N>;
    for (std::size_t i = 0; i < Cases::values.size(); i += N) {
      const auto count = std::min<std::size_t>(N, Cases::values.size() - i);
      const auto input = xvec::simd::partial_load<V>(Cases::values.begin() + i, count);
      const auto result = saturating_cast<typename Cases::To>(input);
      for (std::size_t j = 0; j < count; ++j)
        BOOST_TEST(+result[j] == +Cases::expected[i + j]);
    }
  };
  check.template operator()<2>();
  check.template operator()<4>();
  check.template operator()<8>();
  check.template operator()<16>();
}

#if defined(_XVEC_HAS_CONSTEXPR)
BOOST_AUTO_TEST_CASE_TEMPLATE(VectorFloatingSatCastConstexpr, TypeParam, FloatingCastTypes)
{
  using Cases = FloatingSatCastCases<TypeParam>;
  using V = xvec::simd::vec<typename Cases::From, Cases::values.size()>;
  constexpr V input([](auto i) {
    const auto x = Cases::values[i];
    return __builtin_isnan(x) ? typename Cases::From(0) : x;
  });
  static_assert(to_array(saturating_cast<typename Cases::To>(input)) == Cases::expected);
}
#endif

template<typename V>
void checkAllSaturatingCasts(const V& value)
{
  checkSaturatingCast<std::uint8_t>(value);
  checkSaturatingCast<std::int8_t>(value);

  checkSaturatingCast<std::uint16_t>(value);
  checkSaturatingCast<std::int16_t>(value);

  checkSaturatingCast<std::uint32_t>(value);
  checkSaturatingCast<std::int32_t>(value);

  checkSaturatingCast<std::uint64_t>(value);
  checkSaturatingCast<std::int64_t>(value);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(SatCast, TypeParam, IntegerSimdTypes)
{
  using _Tp = typename TypeParam::value_type;

  constexpr auto lowest = std::numeric_limits<_Tp>::min();
  constexpr auto highest = std::numeric_limits<_Tp>::max();

  // Exercise source endpoints, values adjacent to both endpoints, zero,
  // ordinary positive values, and a negative value for signed source types.
  constexpr std::array values{
    lowest,
    static_cast<_Tp>(lowest + _Tp(1)),
    std::signed_integral<_Tp> ? _Tp(-1) : _Tp(0),
    _Tp(0),
    _Tp(1),
    _Tp(42),
    static_cast<_Tp>(highest - _Tp(1)),
    highest,
  };

  const auto value = makeSimdFromValues<TypeParam>(values);
  checkAllSaturatingCasts(value);

#if defined(_XVEC_HAS_CONSTEXPR)
  {
    constexpr auto constexprValue =
      makeSimdFromValues<TypeParam>(values);

    constexpr auto expected_uint8 = [](auto element) {
      return xvec::simd::detail::saturating_cast<std::uint8_t>(element);
    };
    constexpr auto expected_int8 = [](auto element) {
      return xvec::simd::detail::saturating_cast<std::int8_t>(element);
    };
    constexpr auto expected_uint16 = [](auto element) {
      return xvec::simd::detail::saturating_cast<std::uint16_t>(element);
    };
    constexpr auto expected_int16 = [](auto element) {
      return xvec::simd::detail::saturating_cast<std::int16_t>(element);
    };
    constexpr auto expected_uint32 = [](auto element) {
      return xvec::simd::detail::saturating_cast<std::uint32_t>(element);
    };
    constexpr auto expected_int32 = [](auto element) {
      return xvec::simd::detail::saturating_cast<std::int32_t>(element);
    };
    constexpr auto expected_uint64 = [](auto element) {
      return xvec::simd::detail::saturating_cast<std::uint64_t>(element);
    };
    constexpr auto expected_int64 = [](auto element) {
      return xvec::simd::detail::saturating_cast<std::int64_t>(element);
    };

    static_assert(
      to_array(saturating_cast<std::uint8_t>(constexprValue)) ==
      applyUnaryToArray(constexprValue, expected_uint8));

    static_assert(
      to_array(saturating_cast<std::int8_t>(constexprValue)) ==
      applyUnaryToArray(constexprValue, expected_int8));

    static_assert(
      to_array(saturating_cast<std::uint16_t>(constexprValue)) ==
      applyUnaryToArray(constexprValue, expected_uint16));

    static_assert(
      to_array(saturating_cast<std::int16_t>(constexprValue)) ==
      applyUnaryToArray(constexprValue, expected_int16));

    static_assert(
      to_array(saturating_cast<std::uint32_t>(constexprValue)) ==
      applyUnaryToArray(constexprValue, expected_uint32));

    static_assert(
      to_array(saturating_cast<std::int32_t>(constexprValue)) ==
      applyUnaryToArray(constexprValue, expected_int32));

    static_assert(
      to_array(saturating_cast<std::uint64_t>(constexprValue)) ==
      applyUnaryToArray(constexprValue, expected_uint64));

    static_assert(
      to_array(saturating_cast<std::int64_t>(constexprValue)) ==
      applyUnaryToArray(constexprValue, expected_int64));
  }
#endif
}
