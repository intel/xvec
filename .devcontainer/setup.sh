#!/usr/bin/env bash
set -euo pipefail

cmake -S test -B build \
    -DCMAKE_CXX_COMPILER=clang++ \
    -DCMAKE_BUILD_TYPE=Debug \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DXVEC_TEST_TYPE=FAST

bash .devcontainer/test.sh TestSimdSmoke generic
