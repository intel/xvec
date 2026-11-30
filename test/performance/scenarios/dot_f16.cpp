//===----------------------------------------------------------------------===//
//
// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <xvec/simd>

extern "C" float xvec_dot_f16(const xvec::simd::vec<_Float16, 128> x,
                                        const xvec::simd::vec<_Float16, 128> y,
                                        const float init)
{
  return dot(x, y, init);
}
