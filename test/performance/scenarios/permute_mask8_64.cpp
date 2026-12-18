// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <xvec/simd>

using namespace xvec::simd;

// Fan one eight-element mask out to 64 result bits: out[i] = bits[indexes[i] & 7].
// With compact masks the whole source fits in one byte. Replicating that byte
// would let a bit shuffle select 64 bits without first expanding them to byte values.
// Candidate with AVX-512 BITALG: VPBROADCASTB of the mask byte, then
// VPSHUFBITQMB with the byte indexes, producing the result directly in a mask register.
extern "C" auto xvec_permute_mask8_64(mask<std::uint8_t, 8> bits, vec<std::uint8_t, 64> indexes)
{
  return permute(bits, indexes & std::uint8_t{7});
}
