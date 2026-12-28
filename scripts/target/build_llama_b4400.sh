#!/usr/bin/env bash
# Build llama.cpp b4400 (2024-12-31, era of the llama.cpp discussion #10879 BC-250 numbers) next to the pinned b12111,
# Vulkan backend, as bin/llama-bench-b4400. Does not touch the existing build.
set -euo pipefail
T=/home/user/bc250-tools; S=$T/src/llama.cpp-b4400
[ -d "$S" ] || git clone -q --depth 1 --branch b4400 https://github.com/ggml-org/llama.cpp.git "$S"
cd "$S"; echo "commit $(git rev-parse HEAD)"
rm -rf build
cmake -S . -B build -DCMAKE_PREFIX_PATH=$T/vk -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_NATIVE=ON > build.cmake.log 2>&1 || { tail -15 build.cmake.log; exit 1; }
cmake --build build -j16 --target llama-bench > build.log 2>&1 || { tail -30 build.log; exit 1; }
printf '#!/bin/sh\nexec "%s" "$@"\n' "$S/build/bin/llama-bench" > $T/bin/llama-bench-b4400; chmod +x $T/bin/llama-bench-b4400
echo "llama.cpp-b4400	b4400 $(git rev-parse HEAD) (comparison build, 2026-11-12)" >> $T/versions.txt
$T/bin/llama-bench-b4400 --help 2>&1 | head -3
