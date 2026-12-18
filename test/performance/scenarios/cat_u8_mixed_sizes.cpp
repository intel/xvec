// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <xvec/simd>

using xvec::simd::vec;

// Pack 128 bytes without copying input padding. The joins at bytes 35 and 89
// are unaligned even though the result fills a whole number of registers.
extern "C" auto xvec_cat_u8_mixed_sizes(vec<std::uint8_t, 35> a,
                                        vec<std::uint8_t, 54> b,
                                        vec<std::uint8_t, 39> c)
{
  return cat(a, b, c);
}
