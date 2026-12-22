// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <xvec/simd>

using Mask = xvec::simd::vec<std::uint8_t>::mask_type;

// Match cat_u8_2x with masks to distinguish a compact bit join from a vector join.
extern "C" auto xvec_cat_mask_u8_2x(Mask a, Mask b)
{
  return cat(a, b);
}
