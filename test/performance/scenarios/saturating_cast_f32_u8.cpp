// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <xvec/simd>

extern "C" auto xvec_saturating_cast_f32_u8(xvec::simd::vec<float> v)
{
  return saturating_cast<std::uint8_t>(v);
}
