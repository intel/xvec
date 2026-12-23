# Release Notes

This page documents the version history and changes for the **xvec** library.

## xvec

### Unreleased

- Initial open-source availability, copied over from a previously private internal version of the library.
- Fixed issue which prevented the scatter/gather functions from taking signed indexes. All variants of these functions now take integral indexes, as per the C++26 working draft.
- Fixed issue with generator constructors passing the index value as the wrong type. The index is now `simd_size_type` instead of the previously incorrect `size_t` type.
- Added best-effort freestanding support on x86. An optimized `-ffreestanding` probe checks that representative operations, including arithmetic on a user-defined complex type, produce no external symbol references. This does not guarantee that every operation is runtime-free. Forced-scalar freestanding builds are not supported.
- Added `xvec::simd::x86::dpphps(a, b, acc)`, a width-independent wrapper for the Intel AVX10 `VDPPHPS` instruction. Each FP16 input must have exactly two elements per FP32 accumulator element. Callers choose how to handle an unpaired element.
- Added SIMD `shl` and `shr` ([P3793](https://wg21.link/P3793)) with scalar or per-element shift counts. Negative counts reverse direction, and overlong shifts produce zero or sign fill.
- Fixed AVX-512 scatter truncating 64-bit indexes, which could write to the wrong element even when using `partial_scatter_to`.
- Added width-independent integer dot-product intrinsics in `xvec::simd::x86`, including `pmaddwd`, `dpbusd`, `dpbusds`, `dpwssd`, `dpwssds`, `dpbssd`, `dpbuud`, `dpwusd` and `dpwuud`.
- Added `dot(lhs, rhs, init)` and `dot(lhs, rhs)` to compute the dot product of vectors of any size, following `std::linalg::dot`. Products are accumulated in the common type of the element product and `init` (integers wrap), and the result has the type of `init`. Where possible the underlying hardware intrinsics are used to accelerate these operations. The x86 VNNI byte dot-product intrinsics accept plain `char` inputs wherever their signedness matches the required operand.
- Extended `saturating_cast` to convert floating-point vectors to integer vectors, as proposed in [P4355R1](https://wg21.link/P4355R1). Values truncate toward zero and clamp to the destination range. NaNs convert to zero at runtime. On AVX10 targets, supported conversions use the native saturating instructions.
- Improved code generation for `cat` and `chunked_invoke` by copying vector elements directly into the result. This also applies to masks stored as vectors.
- Added `to_signed` and `to_unsigned` ([P3643](https://wg21.link/P3643)) for vectors of integers other than `bool` and for vectors of enums. For enums, the result is the signed or unsigned counterpart of the underlying type.
- Modern AVX2 clients such as Lunar Lake can now use their instruction set extensions in 256-bit mode without requiring AVX-512. Integer `dot` and the x86 dot-product intrinsics use AVX-VNNI, AVX-VNNI-INT8 or AVX-VNNI-INT16 when supported. On GFNI targets, `bit_reverse` uses GFNI to reverse bits within each byte. `x86::gf2p8affine` is available only on those targets.
