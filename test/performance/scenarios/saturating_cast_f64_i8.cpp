// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <xvec/simd>

extern "C" auto xvec_saturating_cast_f64_i8(xvec::simd::vec<double> v)
{
  return xvec::simd::saturating_cast<std::int8_t>(v);
}
