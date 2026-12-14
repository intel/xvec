// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <xvec/simd>

using xvec::simd::vec;

// All 64 indexes are already in [0, 15]. VPERMB can select directly from
// the low 16 table bytes: vpermb zmmOut, zmmIndexes, zmmTable (Intel syntax).
extern "C" auto xvec_permute_u8_lut16_64_ready(vec<std::uint8_t, 16> table, vec<std::uint8_t, 64> indexes)
{
  return permute(table, indexes);
}
