//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include <xvec/simd>

extern "C" std::int32_t xvec_dot_u16_u16_i32(const xvec::simd::vec<std::uint16_t, 128> x,
                                             const xvec::simd::vec<std::uint16_t, 128> y,
                                             const std::int32_t init)
{
  return dot(x, y, init);
}
