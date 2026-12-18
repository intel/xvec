// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <xvec/simd>

using xvec::simd::vec;

// Each of 64 index bytes looks up its low nibble in the same 16-byte runtime table T.
// A ZMM byte shuffle works on four independent 128-bit blocks, so the target shape is:
//   table:   [   T    |   T    |   T    |   T    ]
//   indexes: [  0..15 | 16..31 | 32..47 | 48..63 ]  (positions, not values)
// Every block can then compute out[i] = T[indexes[i] & 15] without crossing a block boundary.
// Candidate AVX-512BW sequence (Intel syntax, indexes already masked):
//   vshufi32x4 zmmTable, zmmT, zmmT, 0   // broadcast the low 128 bits of T
//   vpshufb    zmmOut, zmmTable, zmmIdx  // all 64 byte lookups
extern "C" auto xvec_permute_u8_lut16_64(vec<std::uint8_t, 16> table, vec<std::uint8_t, 64> indexes)
{
  return permute(table, indexes & std::uint8_t{15});
}
