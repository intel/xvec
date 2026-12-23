#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compare the llvm-mca cycle count of each scenario's kernel against stored limits.

The analysed assembly and llvm-mca reports are written under build-performance/.
Run with --help for usage.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASM_DIR = HERE.parents[1] / "build-performance"  # kernels to review; git-ignored

# name: (-march, llvm-mca cpu, extra defines)
TARGETS = {
    "sse": ("goldmont", "goldmont", []),
    "avx": ("core-avx-i", "ivybridge", []),
    "avx2": ("core-avx2", "haswell", []),
    "lnl": ("lunarlake", "lunarlake", []),
    "avx512": ("skylake-avx512", "skylake-avx512", []),
    "avxsnc": ("icelake-server", "icelake-server", []),
    "avxglc": ("sapphirerapids", "sapphirerapids", []),
    "avx10": ("diamondrapids", "diamondrapids", []),
}


def llvm_mca(cxx):
    """The llvm-mca matching the compiler: LLVM_MCA if set, else clang++[-N] -> llvm-mca[-N]."""
    if "LLVM_MCA" in os.environ:
        return os.environ["LLVM_MCA"]
    for arg in cxx:  # skip wrappers such as ccache
        if "clang++" in os.path.basename(arg):
            return arg.replace("clang++", "llvm-mca")
    return "llvm-mca"


def run(*cmd):
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError as error:
        raise RuntimeError(f"cannot run {cmd[0]}: {error}")
    if result.returncode:
        raise RuntimeError(f"{cmd[0]} failed:\n{result.stderr.strip()}")
    return result.stdout


def model(source, target, march, cpu, defines, cxx, clang, asm_dir):
    """Return the modeled cycles for one execution of the kernel, or None if it contains a call or branch."""
    flags = shlex.split(os.environ.get("CXXFLAGS", ""))
    name = "xvec_" + source.stem
    asm = run(
        *cxx, *(["--target=x86_64-pc-linux-gnu", "-Wno-return-type-c-linkage"] if clang else []),
        "-std=c++20", "-O3", "-Wno-psabi",
        "-march=" + march, *("-D" + d for d in defines), *flags,
        "-I", str(HERE.parents[1] / "include"), "-S", str(source), "-o", "-",
    )
    match = re.search(rf"^{name}:[^\n]*\n(.*?)^\s*\.size\s+{name},", asm, re.M | re.S)
    if not match:
        raise RuntimeError(f"{name} not found in assembly")
    body = match[1]
    kernel = "\n".join(
        line.split("#")[0] for line in body.splitlines()
        if not line.strip().startswith((".", "ret", "#")) and not line.strip().endswith(":")
    )
    asm_dir.mkdir(parents=True, exist_ok=True)
    asm_file = asm_dir / f"{source.stem}.{target}.s"
    asm_file.write_text(kernel + "\n")
    report_file = asm_file.with_suffix(".mca.txt")
    report_file.unlink(missing_ok=True)
    if re.search(r"^\s*(call|j)[a-z]*\b", kernel, re.M):
        return None  # a call or branch makes the straight-line cycle model meaningless
    if not kernel.strip():
        return 0  # nothing to execute; llvm-mca rejects empty input
    mca = [llvm_mca(cxx), "-mtriple=x86_64-pc-linux-gnu", "-mcpu=" + cpu, "-iterations=1"]
    report = run(*mca, "-json", str(asm_file))
    report_file.write_text(run(*mca, "-instruction-info", "-resource-pressure", str(asm_file)))
    summary = json.loads(report)["CodeRegions"][0]["SummaryView"]
    return summary["TotalCycles"]


def main():
    parser = argparse.ArgumentParser(
        description="Compare each scenario's llvm-mca cycle count against compiler-specific baselines.",
        epilog="Environment: CXX (default clang++), CXXFLAGS, LLVM_MCA (default: derived from CXX).",
    )
    parser.add_argument("scenarios", nargs="*", metavar="SCENARIO",
                        help="scenario names to run (default: all)")
    parser.add_argument("--update", action="store_true",
                        help="record the current cycle counts as the new baselines")
    args = parser.parse_args()

    sources = [
        p for p in sorted((HERE / "scenarios").glob("*.cpp"))
        if not args.scenarios or p.stem in args.scenarios
    ]
    if len(sources) != (len(set(args.scenarios)) or len(sources)):
        parser.error("unknown scenario name")

    cxx = shlex.split(os.environ.get("CXX", "clang++"))
    try:
        macros = run(*cxx, "-dM", "-E", "-x", "c++", os.devnull)
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")
    clang = "#define __clang__ " in macros
    if not clang and "#define __GNUC__ " not in macros:
        parser.error("expected a GCC or Clang compiler in CXX")
    baseline_file = HERE / ("baselines.json" if clang else "baselines-gcc.json")
    asm_dir = ASM_DIR if clang else ASM_DIR / "gcc"
    baselines = json.loads(baseline_file.read_text()) if baseline_file.exists() else {}
    failed = False
    for source in sources:
        for target, (march, cpu, defines) in TARGETS.items():
            try:
                actual = model(source, target, march, cpu, defines, cxx, clang, asm_dir)
            except RuntimeError as error:
                failed = True
                print(f"FAIL {source.stem} {target}: {error}")
                continue
            recorded = target in baselines.get(source.stem, {})
            limit = baselines.get(source.stem, {}).get(target)
            name = f"{source.stem} {target}"
            if args.update:
                baselines.setdefault(source.stem, {})[target] = actual
                print(f"set  {name}: " + ("call/branch, not modeled" if actual is None else f"{actual} cycles"))
            elif not recorded:
                failed = True
                print(f"FAIL {name}: no baseline")
            elif actual is None:
                if limit is None:
                    print(f"skip {name}: contains a call/branch")
                else:
                    failed = True
                    print(f"FAIL {name}: now contains a call/branch (was {limit} cycles)")
            elif limit is None:
                print(f"ok   {name}: {actual} cycles, now straight-line; run --update to track it")
            else:
                bad = actual > limit
                failed |= bad
                print(f"{'FAIL' if bad else 'ok  '} {name}: {actual} cycles, limit {limit}")
    if args.update:
        baseline_file.write_text(json.dumps(baselines, indent=1, sort_keys=True) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
