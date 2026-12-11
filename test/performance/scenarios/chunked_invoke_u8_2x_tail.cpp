// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <xvec/simd>

using Vec = xvec::simd::vec<std::uint8_t, 2 * xvec::simd::vec<std::uint8_t>::size() + 1>;

// Repeat the two-chunk byte add with one extra element to exercise the partial final chunk.
extern "C" auto xvec_chunked_invoke_u8_2x_tail(Vec v)
{
  return chunked_invoke([](auto part) { return part + std::uint8_t{1}; }, v);
}
