// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <xvec/simd>

// Classify several registers of floats; the compact result fits in one 64-bit word.
extern "C" auto xvec_isnan_f32_64(xvec::simd::vec<float, 64> v)
{
  return isnan(v);
}
