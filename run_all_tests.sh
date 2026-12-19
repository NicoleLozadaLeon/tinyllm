#!/usr/bin/env bash
# Builds and tests everything that this machine can run:
#   1. CPU build (no CUDA): engine, tokenizer, server and the .cu kernels through common/cuda_compat.h
#   2. ThreadSanitizer build: the server with the CPU engine
#   3. GPU build + compute-sanitizer, only if nvcc and a GPU exist
# test_reference needs TINYLLM_EXPORT (folder of the exports); without it, it prints SKIP.
set -euo pipefail
cd "$(dirname "$0")"
JOBS=$(nproc)

echo "== CPU build (no CUDA): kernels through cuda_compat.h =="
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build -j "$JOBS"
ctest --test-dir build --output-on-failure

echo "== ThreadSanitizer: the server with the CPU engine =="
cmake -S . -B build-tsan -DENABLE_TSAN=ON -DCMAKE_BUILD_TYPE=Debug > /dev/null
cmake --build build-tsan -j "$JOBS" --target test_server
# setarch -R turns ASLR off for this run: with the high-entropy ASLR of newer kernels TSan stops with
# "FATAL: ThreadSanitizer: unexpected memory mapping" before the test starts
NOASLR=""
if command -v setarch > /dev/null 2>&1; then NOASLR="setarch $(uname -m) -R"; fi
TSAN_OPTIONS="halt_on_error=1" $NOASLR ./build-tsan/test_server

if command -v nvcc > /dev/null 2>&1 && nvidia-smi > /dev/null 2>&1; then
  echo "== GPU build =="
  cmake -S . -B build-gpu -DUSE_CUDA=ON -DCMAKE_BUILD_TYPE=Release > /dev/null
  cmake --build build-gpu -j "$JOBS"
  ctest --test-dir build-gpu --output-on-failure
  if command -v compute-sanitizer > /dev/null 2>&1; then
    echo "== compute-sanitizer =="
    for tool in memcheck racecheck synccheck initcheck; do
      compute-sanitizer --tool "$tool" --error-exitcode 1 ./build-gpu/test_kernels > "build-gpu/sanitizer_$tool.txt" 2>&1 \
        && echo "  $tool test_kernels: 0 errors" \
        || { echo "  $tool test_kernels: ERRORS (build-gpu/sanitizer_$tool.txt)"; exit 1; }
    done
  else
    echo "(compute-sanitizer not found: skipped)"
  fi
else
  echo "(no nvcc or no GPU: the GPU build was skipped)"
fi
echo "ALL TESTS PASSED"
