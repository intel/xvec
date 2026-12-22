//===----------------------------------------------------------------------===//
//
// Copyright (C) 2021 Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <bitset>
#include <concepts>     // std::same_as, std::convertible_to, std::integral, ...
#include <cstddef>      // std::size_t
#include <cstdint>      // std::uint64_t
#include <cstring>      // std::memcpy
#include <algorithm>    // std::min, std::max
#include <bit>          // std::has_single_bit, std::bit_ceil
#include <functional>   // std::less, std::greater, ... (used by mask_operator)
#include <limits>       // std::numeric_limits
#include <ranges>       // std::ranges::contiguous_range, sized_range
#include <type_traits>
#include <utility>      // std::index_sequence, std::in_range

#include <xvec/detail/config.hpp>
#include <xvec/detail/compat.hpp>
#include <xvec/detail/target_config.hpp>

namespace _XVEC_NAMESPACE::simd {

/// @brief An implementation ABI type which is used to specify a simd::vec with a fixed number of elements
/// @tparam _Np The compile-time number of elements to use in a simd::vec type.
/// @tparam _TARGET_TAG A defaulted target tag which is used to ensure that
/// inline or constexpr functions compiled for different target tags will
/// resolve to different mangled function names.
template<simd_size_type _Np, typename _TARGET_TAG = target_tag> struct simd_fixed_size_abi {
  static constexpr simd_size_type num_elements = _Np; ///< Requested number of elements
};

template<typename _Tp,       typename _Abi = simd_fixed_size_abi<detail::maxBytesInVec / sizeof(_Tp)>> class basic_vec;
template<std::size_t _Bytes, typename _Abi = simd_fixed_size_abi<detail::maxBytesInVec / _Bytes>>      class basic_mask;

/// Query the number of bytes in an element of a simd::mask.
template<class _Tp> struct simd_mask_element_size : std::integral_constant<std::size_t, 0> {};
template<std::size_t _Bytes, typename _Abi> struct simd_mask_element_size<basic_mask<_Bytes, _Abi>> : std::integral_constant<std::size_t, _Bytes> {};
template <typename _Tp> inline constexpr std::size_t simd_mask_element_size_v = simd_mask_element_size<_Tp>::value;

namespace detail {
  template<typename _Tp> inline constexpr simd_size_type max_native_size = maxBytesInVec / sizeof(_Tp);

  template <typename> inline constexpr bool is_vec_v = false;
  template <typename _Tp, typename _Abi> inline constexpr bool is_vec_v<basic_vec<_Tp, _Abi>> = true;

  template <typename> inline constexpr bool is_mask_v = false;
  template <std::size_t _Bytes, typename _Abi> inline constexpr bool is_mask_v<basic_mask<_Bytes, _Abi>> = true;
}

/// Special ABI type used to indicate that the native register size should be used.
template<typename _Tp> using simd_native_abi = simd_fixed_size_abi<detail::max_native_size<_Tp>>;

/// Query how many elements are contained in a basic_vec<_Tp, _Abi>.
// :TODO: Should be zero on unsupported types.
template<class _Tp, class _Abi = simd_native_abi<_Tp>> inline constexpr simd_size_type simd_size_v = _Abi::num_elements;

template<typename _Vp> concept vec_type = detail::is_vec_v<std::remove_cvref_t<_Vp>>;
template<typename _Mp> concept mask_type = detail::is_mask_v<std::remove_cvref_t<_Mp>>;
template<typename _Vp> concept vec_or_mask_type = vec_type<_Vp> || mask_type<_Vp>;

template<typename _V> concept vec_integral =          vec_type<_V> && std::integral<typename _V::value_type>;
template<typename _V> concept vec_signed_integral =   vec_type<_V> && std::signed_integral<typename _V::value_type>;
template<typename _V> concept vec_unsigned_integral = vec_type<_V> && std::unsigned_integral<typename _V::value_type>;

namespace detail {
  template<typename _V> concept vec_fundamental_signed_integer =
    vec_type<_V> && fundamental_signed_integer<typename _V::value_type>;
  template<typename _V> concept vec_fundamental_unsigned_integer =
    vec_type<_V> && fundamental_unsigned_integer<typename _V::value_type>;
  template<typename _V> concept vec_fundamental_integer =
    vec_fundamental_signed_integer<_V> || vec_fundamental_unsigned_integer<_V>;
}

template<typename _V> concept vec_unsigned_integer = detail::vec_fundamental_unsigned_integer<_V>;
template<typename _V> concept vec_floating_point =    vec_type<_V> && detail::is_floating_point_v<typename _V::value_type>;
template<typename _V> concept vec_complex =           vec_type<_V> && detail::complex_number<typename _V::value_type>;
template<typename _V> concept vec_arithmetic =        vec_integral<_V> || vec_floating_point<_V>;
template<typename _V> concept vec_totally_ordered = vec_type<_V> && std::totally_ordered<typename _V::value_type>;

/// Detect a vec_type with arbitrary length whose elements are of a given type.
template<typename _Vp, typename _Tp> concept vec_of = vec_type<_Vp> && std::same_as<typename _Vp::value_type, _Tp>;

/// Check that two simdable values (mask, simds, or a mixture) have the same number of elements.
template<typename _V0, typename _V1> concept simd_same_size = vec_or_mask_type<_V0> && vec_or_mask_type<_V1> && (_V0::size == _V1::size);

/// Check that the two simdable values have the same type/size of elements.
template<typename _V0, typename _V1> concept vec_or_mask_same_element_type =
    (vec_type<_V0> && vec_type<_V1> && std::same_as<typename _V0::value_type, typename _V1::value_type>) ||
    (mask_type<_V0> && mask_type<_V1> && simd_mask_element_size_v<_V0> == simd_mask_element_size_v<_V1>);

namespace detail
{

// Concepts to check whether a type is a promotable (i.e., where T op T gives something bigger).
template<class _Tp>
concept promotable_type =
  std::is_arithmetic_v<_Tp> ||
  (std::is_enum_v<_Tp> && !detail::is_scoped_enum<_Tp>);

// The op must exist; and if _Tp is not promotable then the result type must be
// exactly _Tp (no implicit promotions allowed).
template<class _Tp, class _Op>
concept supported_unary_op =
  requires(_Tp a) { _Op{}(a); } &&
  (promotable_type<_Tp> || requires(_Tp a) { { _Op{}(a) } -> std::same_as<_Tp>; });

template<class _Tp, class _Op>
concept supported_binary_op =
  requires(_Tp a, _Tp b) { _Op{}(a, b); } &&
  (promotable_type<_Tp> || requires(_Tp a, _Tp b) { { _Op{}(a, b) } -> std::same_as<_Tp>; });

template<class _Tp, class _Op>
concept supported_relational_op = (requires(_Tp a, _Tp b) { {_Op{}(a, b)} -> std::same_as<bool>; });


/// Concept to determine whether a value of one scalar type can be converted
/// to another in a way which preserves every possible value.
template<typename _From, typename _To>
inline constexpr bool value_preserving_convertible_to_v = []{
  using BareFrom = std::remove_cvref_t<_From>;
  using BareTo   = std::remove_cvref_t<_To>;

  if constexpr (std::same_as<BareFrom, BareTo>)
    return true;
  else if constexpr (complex_number<BareTo>)
  {
    using ToComponent = complex_element_type<BareTo>;
    if constexpr (complex_number<BareFrom>)
      return value_preserving_convertible_to_v<complex_element_type<BareFrom>, ToComponent>;
    else
      return value_preserving_convertible_to_v<BareFrom, ToComponent>;
  }
  else if constexpr (std::integral<BareFrom> && std::integral<BareTo>)
  {
    if constexpr (std::is_signed_v<BareFrom> == std::is_signed_v<BareTo>)
      return (sizeof(BareFrom) <= sizeof(BareTo));
    else if constexpr (std::is_unsigned_v<BareFrom> && std::is_signed_v<BareTo>)
      return (sizeof(BareFrom) < sizeof(BareTo));
    else
      return false;
  }
  else if constexpr (std::integral<BareFrom> && is_floating_point_v<BareTo>)
    return std::numeric_limits<BareTo>::digits >= std::numeric_limits<BareFrom>::digits;
  else if constexpr (is_floating_point_v<BareFrom> && is_floating_point_v<BareTo>)
    return (std::numeric_limits<BareTo>::digits       >= std::numeric_limits<BareFrom>::digits &&
            std::numeric_limits<BareTo>::max_exponent >= std::numeric_limits<BareFrom>::max_exponent &&
            std::numeric_limits<BareTo>::lowest()     <= std::numeric_limits<BareFrom>::lowest() &&
            std::numeric_limits<BareTo>::max()        >= std::numeric_limits<BareFrom>::max());
  else
    return false;
}();

template<typename _From, typename _To>
concept value_preserving_convertible_to = value_preserving_convertible_to_v<_From, _To>;

// std::convertible_to only checks implicit conversions. This concept also
// allows explicit conversions (e.g., static_cast), which is needed for types
// that have explicit constructors or explicit conversion operators.
template<class _From, class _To> concept explicitly_convertible_to =
    requires {
      static_cast<_To>(std::declval<_From>());
    };

template <typename _From, typename _To>
concept higher_floating_point_rank = is_floating_point_v<_From> && is_floating_point_v<_To>
                                     && std::same_as<std::common_type_t<_From, _To>, _From>
                                     && !std::same_as<_From, _To>;

/// This implementation cheats by assuming the size indicates the rank. For
/// practical purposes this is generally sufficient, but it will fall short of
/// the complicated rules for rank conversion in the standard.
template <typename _From, typename _To>
concept higher_integer_rank = std::integral<_From> && std::integral<_To> && (sizeof(_From) > sizeof(_To));

/// Check for contiguous range with a finite range.
template<typename _Range> concept contiguous_sized_range = std::ranges::contiguous_range<_Range> && std::ranges::sized_range<_Range>;

/// Detect a simple vectorizable type.
template<typename _Tp>
concept simple_vectorizable =
  sizeof(_Tp) <= 8 &&
  ((std::integral<_Tp> && !std::same_as<bool, _Tp>) || 
    is_floating_point_v<_Tp> ||
    std::same_as<std::byte, _Tp>);

/// Detect an extended vectorizable type. These are arithmetic types which aren't defined
/// in the standard, but which work for this implementation.
template<typename _Tp>
concept extended_vectorizable = any_same_v<_Tp, signed __int128, unsigned __int128>;

/// Detect a type which has builtin support (i.e., the library explicitly
/// handles operations on it). A pre-defined list of types whose behaviour is
/// fixed.
template<typename _Tp>
concept builtin_vectorizable =
  simple_vectorizable<_Tp>
  || extended_vectorizable<_Tp>
  || (complex_number<_Tp> && simple_vectorizable<complex_element_type<_Tp>>);

/// Trait-based form of vectorization concept.
/// \ingroup cpp29_p2964
template<typename _Tp>
inline constexpr bool disable_vectorization =
    std::is_pointer_v<_Tp> ||
    std::is_member_pointer_v<_Tp> ||
    std::is_union_v<_Tp> ||
    std::is_const_v<_Tp> ||
    std::is_volatile_v<_Tp> ||
    std::is_empty_v<_Tp> ||
    std::same_as<_Tp, long double> ||
    vec_type<_Tp>;
    // Users can specialize this for their own types
    // Implementations add specializations for specific std types

template<typename _Tp>
concept vectorizable =
    std::is_trivially_copyable_v<_Tp> &&
    (sizeof(_Tp) == 1 || sizeof(_Tp) == 2 || sizeof(_Tp) == 4 ||
     sizeof(_Tp) == 8 || sizeof(_Tp) == 16) &&
    !disable_vectorization<_Tp>;

template<typename _Tp>
concept udt_vectorizable = vectorizable<_Tp> && !builtin_vectorizable<_Tp>;

/// Determine whether a simd element conversion from _From to _To must be
/// explicit. For builtin vectorizable types (arithmetic, __int128, complex),
/// this uses the traditional value-preserving and rank-based rules from
/// [simd.ctor]. For all other types (enums, UDTs, or mixed builtin/UDT
/// conversions), P2964R2 specifies that simd defers to the type author's
/// judgment: if the scalar conversion is implicit (is_convertible_v is true),
/// the simd conversion is implicit; if the scalar conversion requires explicit
/// construction, so does the simd conversion.
template<typename _From, typename _To>
inline constexpr bool needs_explicit_conversion_v = [] {
  if constexpr (builtin_vectorizable<_From> && builtin_vectorizable<_To>)
    return !value_preserving_convertible_to<_From, _To> ||
           higher_floating_point_rank<_From, _To> ||
           higher_integer_rank<_From, _To>;
  else
    return !std::is_convertible_v<_From, _To>;
}();

template<typename _From, typename _To>
concept needs_explicit_conversion = needs_explicit_conversion_v<_From, _To>;

/// Concept to detect a type which is like a constexpr wrapper (i.e., it has a
/// static member named `value` which is the same as the default value of the
/// type, and which can be converted to the underlying type).
template<class T>
concept constexpr_wrapper_like =
  requires { T::value; } &&
  requires {
    requires std::convertible_to<T, std::remove_cvref_t<decltype(T::value)>>;
    requires std::equality_comparable_with<T, std::remove_cvref_t<decltype(T::value)>>;
    requires std::bool_constant<(T{} == T::value)>::value;
    requires std::bool_constant<
      (static_cast<std::remove_cvref_t<decltype(T::value)>>(T{}) == T::value)
    >::value;
  };

template<class From, class To>
concept roundtrippable =
  std::is_convertible_v<From, To> &&
  std::is_convertible_v<To, From> &&
  requires(From x) {
    { static_cast<From>(static_cast<To>(x)) == x } -> std::convertible_to<bool>;
  };

template<class To, class From>
requires roundtrippable<From, To>
constexpr bool roundtrip_preserves_value(From x) { return static_cast<From>(static_cast<To>(x)) == x; }

template<class Wrapper, class To>
inline constexpr bool wrapped_value_is_representable_by_v = []{
  using From = std::remove_cvref_t<decltype(Wrapper::value)>;

  if constexpr (std::is_integral_v<From> && std::is_integral_v<To>) {
    return std::in_range<To>(Wrapper::value);
  } else if constexpr (roundtrippable<From, To>) {
    return roundtrip_preserves_value<To>(Wrapper::value);
  } else {
    return false;
  }
}();

template<class Wrapper, class To>
concept wrapped_value_is_representable_by = wrapped_value_is_representable_by_v<Wrapper, To>;

template<class From, class To>
concept broadcast_constructible =
  std::convertible_to<From, To> &&
  (
    // 1) From is not arithmetic-like and not a constexpr-wrapper-like
    (!is_arithmetic_like_v<From> && !constexpr_wrapper_like<From>)

    // 2) From is arithmetic-like and conversion From -> value_type is value-preserving
    || (is_arithmetic_like_v<From> && value_preserving_convertible_to<From, To>)

    // 3) From is constexpr-wrapper-like, its ::value type is arithmetic-like,
    //    and that value is representable by value_type
    || (constexpr_wrapper_like<From> &&
          is_arithmetic_like_v<std::remove_cvref_t<decltype(From::value)>> &&
          wrapped_value_is_representable_by<From, To>)
  );

template<typename _Gen> concept index_generator_function_with_size = requires { { std::declval<_Gen>()(0, 0) } -> std::integral; };
template<typename _Gen> concept index_generator_function_without_size = requires { { std::declval<_Gen>()(0) } -> std::integral; };
template<typename _Gen> concept index_generator_function = index_generator_function_with_size<_Gen> || index_generator_function_without_size<_Gen>;

/// Concepts used to simplify some function signature requirements.
template<typename _Tp> concept vec_container_element = std::unsigned_integral<_Tp> || std::same_as<unsigned __int128, _Tp>;

/// Concepts to check that generators are correctly invocable. The value returned for every possible
/// call to the generator in the range [0..size) must produce a value which can be stored in a vec.
///@{
template<typename _From, typename _To>
concept generated_value_convertible_to =
  std::convertible_to<_From, _To> &&
  (!is_arithmetic_like_v<_From> || // !arithmetic
    detail::value_preserving_convertible_to<_From, _To>);

template<typename _Gen, typename _Tp, simd_size_type _Idx>
concept generator_invocable_at =
  requires(_Gen __gen) {
    { __gen(std::integral_constant<simd_size_type, _Idx>{}) }
      -> generated_value_convertible_to<_Tp>;
  };

template<typename _Gen, typename _Tp, int _Size>
concept generator_invocable =
  !std::constructible_from<_Tp, _Gen> && // if the generator can be used as a constructor argument, it shouldn't be used as a generator
  []<simd_size_type... _Idx>(std::integer_sequence<simd_size_type, _Idx... >) {
    // Note - avoiding folds because older compilers have size limitations with them.
    bool checks[] = { generator_invocable_at<_Gen, _Tp, _Idx>... };
    for (bool check : checks) if (!check) return false;
    return true;
  }(std::make_integer_sequence<simd_size_type, _Size>{});
///@}

template<typename Op>
concept mask_operator = any_same_v<Op,
  std::less<>, std::greater<>, std::less_equal<>, std::greater_equal<>,
  std::equal_to<>, std::not_equal_to<>,
  std::logical_and<>, std::logical_or<>, std::logical_not<>>;

// [simd.expos.defn]
template <class _Tp> using deduced_vec_t = decltype(std::declval<const _Tp&>() + std::declval<const _Tp&>());
template <class _Tp> using deduced_mask_t = typename deduced_vec_t<_Tp>::mask_type;
template<class T> concept math_floating_point = vec_floating_point<deduced_vec_t<T>>;

} // namespace detail

/**
 * @defgroup cpp26_traits C++26: SIMD type traits
 * @brief Form vector and mask types with different element types or element counts.
 *
 * @see https://eel.is/c++draft/simd.traits
 * @{
 */

/// Given a simd type (vec or mask), create a new type which has the same size but a different element.
template<class _Tp, class _Vp> struct rebind {};
template<class _Tp, class _Sp, class _Abi> struct rebind<_Tp, basic_vec<_Sp, _Abi>> {
  using type = basic_vec<_Tp, simd_fixed_size_abi<_Abi::num_elements>>;
};
template<class _Tp, std::size_t _Bytes, class _Abi> struct rebind<_Tp, basic_mask<_Bytes, _Abi>> {
  using type = basic_mask<sizeof(_Tp), simd_fixed_size_abi<_Abi::num_elements>>;
};
template<class _Tp, class _Vp> using rebind_t = typename rebind<_Tp, _Vp>::type;

/// Given a vec or mask type, create a new type which has the same element type but a different size.
template<simd_size_type _Np, class _Vp> struct resize { };
template<simd_size_type _Np, class _Tp, class _Abi> struct resize<_Np, basic_vec<_Tp, _Abi>> {
  using type = basic_vec<_Tp, simd_fixed_size_abi<_Np>>;
};
template<simd_size_type _Np, std::size_t _Bytes, class _Abi> struct resize<_Np, basic_mask<_Bytes, _Abi>> {
  using type = basic_mask<_Bytes, simd_fixed_size_abi<_Np>>;
};
template<simd_size_type _Np, class _Vp> using resize_t = typename resize<_Np, _Vp>::type;

/// @} cpp26_traits

/// Shortened alias for a vector type.
/// @ingroup cpp26_overview
template<class _Tp, simd_size_type _Np = basic_vec<_Tp>::size()> using vec = basic_vec<_Tp, simd_fixed_size_abi<_Np>>;

/// Shortened alias for a mask type.
/// @ingroup cpp26_mask_overview
template<class _Tp, simd_size_type _Np = basic_mask<sizeof(_Tp)>::size()> using mask = basic_mask<sizeof(_Tp), simd_fixed_size_abi<_Np>>;

/**
 * @defgroup cpp26_flags C++26: Load and store flags
 * @brief Flags controlling element conversion and memory alignment.
 *
 * @see https://eel.is/c++draft/simd.flags
 * @{
 */

template <class... _Flags> struct flags {
  template <class... _Others>
  friend consteval auto operator|(flags, flags<_Others...>) {
    // :TODO: Remove duplicates? What happens if overaligned is specified multiple times?
    return flags<_Flags..., _Others...>();
  }
};

/// @} cpp26_flags

namespace detail {
  class flag_convert {};
  class flag_aligned {};
  template<std::size_t _N> class flag_overaligned {};
  class flag_unchecked {};

  // Add extra flags to the existing flags.
  constexpr auto add_unchecked_flag(auto f) { return f | flags<flag_unchecked>{}; };
  constexpr auto add_convert_flag(auto f) { return f | flags<flag_convert>{}; };

  /// @brief Query whether the given flags contains the specified type.
  template<typename _F, typename... _Flags>
  constexpr bool contains_flag(flags<_Flags...>) { return (std::is_same_v<_F, _Flags> || ...); }
}

/// @addtogroup cpp26_flags
/// @{

/// Standard flags.
inline constexpr flags<> flag_default{};
inline constexpr flags<detail::flag_convert> flag_convert{};
inline constexpr flags<detail::flag_aligned> flag_aligned{};

template<std::size_t _N> requires (std::has_single_bit(_N)) inline constexpr flags<detail::flag_overaligned<_N>> flag_overaligned{};

/// @} cpp26_flags

/// @addtogroup cpp29_p2964
/// @{

/// Conversion flag, used to pass destination type to a simd_convert customisation point.
template<typename _Tp>
struct convert_to_t {
  using type = _Tp;
  constexpr explicit convert_to_t() noexcept = default;
};

template<class _Tp> inline constexpr convert_to_t<_Tp> convert_to{};

/// @} cpp29_p2964

namespace detail
{

/// Traits for standard builtin vector types.
/// @internal
template<typename _Vendor, typename _Tp, simd_size_type _Np>
struct vec_traits
{
  static_assert(isLlvm || _Np <= 256, "gcc has limits on size");

  /// The number of underlying builtin data elements.
  static constexpr simd_size_type _numDataElements = complex_number<_Tp> ? 2 * _Np : _Np;

  /// The number of storage elements. This could be bigger than the number of data elements.
  static constexpr simd_size_type _numStorageElements = isLlvm ? _numDataElements : std::bit_ceil((std::uint64_t)_numDataElements);

  /// The bare storage type used by the compiler for the elements. For
  /// arithmetic types this will typically be the same as the type itself, but
  /// for user-defined types or complex types it might be a container of raw
  /// bits instead.
  using element_type = element_storage_t<_Tp>;
  using element_container_type = container_for_type<_Tp>;

  /// The compiler's representation of the simd::vec type.
  using builtin_type __attribute__((__vector_size__(sizeof(element_type) * _numStorageElements))) = element_type;

  /// @brief The register to use for intrinsic operations on this vec (e.g., for
  /// vec<double, 3> it would be __m256d). Note that unininitialised elements
  /// may be inserted to grow the vector to a size which can be represented in a
  /// register.
  using register_type = decltype(detail::get_register_type<builtin_type>());

  /// Convert the vector data into a native register value which can be passed
  /// directly into an intrinsic. Firstly the data is expanded to full a
  /// complete native register (e.g., 128-bit, 256-bit, etc) using uninitialised
  /// bits. Secondly, the register is converted into the most appropriate native
  /// register type which can be used directly by an intrinsic. For example,
  /// vec<int, 3> would become __m128i, vec<float, 5> would become __m256, and
  /// so on. This function must not be used on a vec which is too big to fit a
  /// native register (use simd::chunk to break it into register-sized pieces).
  /// Note that while many intrinsics accept a register which contains
  /// uninitialised data, this data might lead to incorrect operation. The
  /// caller is responsible for ensuring that the uninitialised bits are set to
  /// a safe value before calling an intrinsic which requires it.
  static constexpr register_type to_register(builtin_type v) {
    constexpr auto _regSize = register_size<element_type, _numDataElements>;
    static_assert(_numDataElements <= _regSize, "Converting to a smaller register loses data");
    
    auto r = [=]<int... _Idx>(std::integer_sequence<int, _Idx...>) {
        return __builtin_shufflevector(v, v, (_Idx < _numDataElements ? _Idx : -1)...);
      }(std::make_integer_sequence<int, _regSize>());

    return register_type(r);
  }

  /// @brief A named constructor for creating a builtin type from a register value.
  /// @param r The register value from which to create the builtin value.
  /// @return A builtin type containing the values from the register.
  static constexpr builtin_type from_register(register_type r) {
    constexpr auto _regSize = register_size<element_type, _numDataElements>;
    static_assert(_numDataElements <= _regSize, "Converting from a smaller register creates undefined values");
    if constexpr (_numDataElements == _regSize)
      return builtin_type(r);
    else
    {
      // Convert to a full register of the builtin elements.
      using FullRegBuiltin = typename vec<element_type, _regSize>::builtin_type;
      auto b = FullRegBuiltin(r); 
      
      // Then shuffle down to the correct number of elements.
      return builtin_type([=]<std::size_t... _Idx>(std::index_sequence<_Idx...>) {
        return __builtin_shufflevector(b, b, _Idx...);
      }(std::make_index_sequence<_numStorageElements>()));
    }
  }

};

/// Traits for generic mask types which use a standard vector register to represent the mask.
/// @internal
template<typename _Vendor, std::size_t _Bytes, simd_size_type _Np>
struct mask_traits
{
  using element_container_type = detail::container_for_num_bytes<_Bytes>;
  using element_signed_container_type = detail::make_signed_t<element_container_type>;

  using signed_vec_for_mask = vec<element_signed_container_type, _Np>;
  using unsigned_vec_for_mask = vec<element_container_type, _Np>;

  // Round up to the next power of 2 to ensure efficient storage. Although
  // clang/icx handle arbitrary sizes, they don't handle non-byte sizes very
  // well, and introduce lots of unnecessary code.
  static constexpr int internalNp = std::bit_ceil(std::max<unsigned>(8, _Np));

#if defined (__llvm__)

  // Two different names for ExtInt/BitInt - choose one explicitly to avoid warnings about deprecations.
  #if defined(__INTEL_LLVM_COMPILER)
    #if __INTEL_LLVM_COMPILER > 20220000
      using compact_builtin_type = unsigned _BitInt(internalNp);
    #else
      using compact_builtin_type = unsigned _ExtInt(internalNp);
    #endif
  #elif defined(__clang_major__)
    #if __clang_major__ >= 14
      using compact_builtin_type = unsigned _BitInt(internalNp);
    #else
      using compact_builtin_type = unsigned _ExtInt(internalNp);
    #endif
  #else
    #error "Unknown LLVM-based compiler: choose a bit-precise integer type"
  #endif

  static constexpr auto all_bits_set = (_Np == internalNp) ? ~compact_builtin_type() : ((compact_builtin_type(1) << _Np) - 1);

#else
  using compact_builtin_type = __uint128_t;
  static constexpr auto all_bits_set = (_Np == 128) ? ~compact_builtin_type() : ((compact_builtin_type(1) << _Np) - 1);
#endif

  using builtin_type =
    std::conditional_t<has_compact_mask<_Vendor>, compact_builtin_type, typename vec_traits<_Vendor, element_container_type, _Np>::builtin_type>;

  static constexpr builtin_type truncate_to_size(builtin_type m) {
    if constexpr (has_compact_mask<_Vendor>) return m & all_bits_set;
    else return m;
  }

  static constexpr auto to_register(const builtin_type& m) noexcept {
    if constexpr (has_compact_mask<_Vendor>) return m;
    else return vec_traits<_Vendor, element_container_type, _Np>::to_register(m);
  }
};

} // namespace detail

/// @addtogroup xvec_unclassified
/// @{

/// A simd-generic version of simd_bit_cast which directly invokes std::bit_cast.
template<typename _To, typename _From>
constexpr auto simd_bit_cast(const _From& v) noexcept { return std::bit_cast<_To>(v); }

/// A simd::vec version of simd_bit_cast which allows reinterpreting the bits of
/// a simd::vec as elements of a different size.
template<detail::vectorizable _To, vec_type _From>
constexpr
auto simd_bit_cast(const _From& v) noexcept
{
  // If the user attempts to convert to a type which cannot form a whole number
  // of elements from the source then they probably misunderstood what the size
  // was. In this situation it is more helpful to raise an error to correct the
  // misunderstanding than have a constraint which prevents the bit cast from
  // even being matched.
  static_assert((_From::size() * sizeof(typename _From::value_type)) % sizeof(_To) == 0);

  // Two steps are necessary to figure out the new type - change the element type of the vec while retaining the same abi,
  // and then resize it to match the bit-size of the original object.
  constexpr int newNumElements = _From::size() * sizeof(typename _From::value_type) / sizeof(_To);
  using new_type = vec<_To, newNumElements>;
  if constexpr (detail::isLlvm)
    // LLVM/oneAPI are happy to assign any vector type to any other vector type, which is good because bit_cast doesn't work for them.
    // NOTE: If -flax-vector-conversions is enabled, this line reports an error though. Disable that option in that case.
    return new_type{v.to_builtin()};
  else
    // GCC requires a bit cast to get things to work properly. This code doesn't work on LLVM.
    return new_type{__builtin_bit_cast(typename new_type::builtin_type, v.to_builtin())};
}

/// @} xvec_unclassified

} // namespace _XVEC_NAMESPACE::simd
