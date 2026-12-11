// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <xvec/simd>

using Vec = xvec::simd::vec<std::uint8_t, 2 * xvec::simd::vec<std::uint8_t>::size()>;

// A byte add gives each native chunk useful work without hiding the cost of splitting and rejoining.
extern "C" auto xvec_chunked_invoke_u8_2x(Vec v)
{
  return chunked_invoke([](auto part) { return part + std::uint8_t{1}; }, v);
}
