// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <xvec/simd>

// One extra float adds a partial input chunk and crosses the 64-bit compact-mask boundary.
extern "C" auto xvec_isnan_f32_65(xvec::simd::vec<float, 65> v)
{
  return isnan(v);
}
