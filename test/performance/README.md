# Modeled performance tests

Each `scenarios/<name>.cpp` defines an `extern "C"` function `xvec_<name>`.
`check.py` compiles it for every target in `TARGETS`, runs `llvm-mca` on the
generated assembly and fails if the modeled cycle count for one execution of the
kernel (`-iterations=1`) exceeds the limit in `baselines.json`.

The `avx10` target generates code for a CPU with Intel® AVX10.2. Performance
is modeled offline; the host CPU need not support AVX10.2.

    export CXX=clang++-20                                   # use matching llvm-mca-20
    python3 test/performance/check.py                       # check everything
    python3 test/performance/check.py popcount_u32x16       # one scenario
    python3 test/performance/check.py --update [SCENARIO]   # accept current numbers

To compare GCC with Clang, use the same `llvm-mca` for both runs:

    export LLVM_MCA=llvm-mca-20
    CXX=/opt/gcc-15.3.0/bin/g++ python3 test/performance/check.py cat_u8_2x chunked_invoke_u8_2x chunked_invoke_u8_2x_tail
    CXX=clang++-20 python3 test/performance/check.py cat_u8_2x chunked_invoke_u8_2x chunked_invoke_u8_2x_tail

| Compiler | Baselines | Assembly and reports |
|---|---|---|
| Clang 20.1.8 | `baselines.json` | `build-performance/` |
| GCC 15.3.0 (x86-64 Linux) | `baselines-gcc.json` | `build-performance/gcc/` |

Each `<scenario>.<target>.s` is the input to `llvm-mca`. Its `.mca.txt` report
is next to it when the kernel is modeled. Review the assembly and report before
using `--update`, which changes only the selected compiler's baselines.

Both sets of baselines use llvm-mca 20.1.8. Set `CXX` to select the toolchain;
`llvm-mca` is derived from the `clang++` word in it (`llvm-mca-20`), so a wrapper such as `CXX='ccache clang++-20'` works. Set `LLVM_MCA` to override. `CXXFLAGS` adds options. Baselines depend
on the compiler and llvm-mca versions, so regenerate them whenever you change either.
A kernel containing a call or branch can't be modeled as straight-line code, so it is
recorded as `null` in the compiler's baselines and skipped. It fails only if a previously
modeled kernel starts containing a call or branch.
