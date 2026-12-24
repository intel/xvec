#!/usr/bin/env bash
set -euo pipefail

test_name=$1
if [[ ! $test_name =~ ^[[:alnum:]_]*Test[[:alnum:]_]*$ || $test_name == TestMain || ! -f test/$test_name.cpp ]]; then
    echo "Open a test source such as test/TestSimdSmoke.cpp." >&2
    exit 1
fi

case "$2" in
    all) processors=(generic avx2 avxglc) ;;
    generic|avx2|avxglc) processors=("$2") ;;
    *) echo "Unknown test processor: $2" >&2; exit 1 ;;
esac

for processor in "${processors[@]}"; do
    cmake --build build --parallel 2 --target "$processor-$test_name"
    ctest --test-dir build --no-tests=error --output-on-failure -R "^$processor/$test_name$"
done
