#!/usr/bin/env bash
set -euo pipefail

fail() {
    printf 'Check failed: %s\n' "$1" >&2
    exit 1
}

require_tool() {
    command -v "$1" >/dev/null || fail "missing $1; run: $2"
}

cd "$(dirname "$0")/.." || fail "locate repository"
case "${1-}:$#" in
    :0|--fix-format:1) ;;
    *) fail "usage: scripts/check.sh [--fix-format]" ;;
esac

require_tool git 'brew install git'
require_tool clang-format 'brew install clang-format'
files=$(git ls-files 'core/*.c' 'core/*.h' 'tests/*.c' 'tests/*.h') || fail "format: list tracked files"
[[ -n "$files" ]] || fail "format: no tracked C files"

# Tracked C paths contain no whitespace; split the list into arguments.
if [[ "${1-}" == --fix-format ]]; then
    clang-format -i $files || fail "fix-format"
    exit 0
fi

clang-format --dry-run --Werror $files || fail "format"

require_tool cmake 'brew install cmake'
require_tool ctest 'brew install cmake'
require_tool ninja 'brew install ninja'
for preset in debug asan-ubsan release; do
    cmake --preset "$preset" || fail "$preset: configure"
    cmake --build --preset "$preset" || fail "$preset: build"
    ctest --preset "$preset" || fail "$preset: test"
done

for tool in arm-none-eabi-gcc arm-none-eabi-nm arm-none-eabi-size; do
    require_tool "$tool" 'brew install --cask gcc-arm-embedded'
done
cmake --preset cortex-m4 || fail "cortex-m4: configure"
cmake --build --preset cortex-m4 || fail "cortex-m4: build"
lib=build/cortex-m4/core/liblatentrt_core.a
cmake -DLIB="$lib" -DNM=arm-none-eabi-nm -DNO_DOUBLE=ON -P tests/check_symbols.cmake || fail "cortex-m4: symbol guard"
arm-none-eabi-size "$lib" || fail "cortex-m4: size"
printf 'Passed: format, debug, asan-ubsan, release, cortex-m4.\n'
