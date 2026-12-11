// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <xvec/simd>

using Vec = xvec::simd::vec<std::uint8_t>;

// Join two whole registers with no arithmetic to isolate the cost of cat.
extern "C" auto xvec_cat_u8_2x(Vec a, Vec b)
{
  return cat(a, b);
}
