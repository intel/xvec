// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <xvec/simd>

using xvec::simd::mask;

// Match the 128-element vector join. Compact masks must pack across bit offsets 35 and 89.
extern "C" auto xvec_cat_mask_u8_mixed_sizes(mask<std::uint8_t, 35> a,
                                             mask<std::uint8_t, 54> b,
                                             mask<std::uint8_t, 39> c)
{
  return cat(a, b, c);
}
