// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <xvec/simd>

using xvec::simd::vec;

// Consume the concatenation in the same kernel rather than returning all 128 bytes.
extern "C" auto xvec_cat_u8_mixed_sum(vec<std::uint8_t, 35> a,
                                      vec<std::uint8_t, 54> b,
                                      vec<std::uint8_t, 39> c)
{
  const auto joined = cat(a, b, c);
  return extract<0, 64>(joined) + extract<64, 128>(joined);
}
