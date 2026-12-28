#!/usr/bin/env bash
# Build/fetch benchmark tools into ~/bc250-tools as user user. No system writes, no pacman.
# Every source is recorded with its commit/sha256 in ~/bc250-tools/versions.txt.
# Usage: build_tools.sh [all|stream|vkpeak|llama|sysbench|7z|lmbench|memtest|model]
set -uo pipefail
T=$HOME/bc250-tools; S=$T/src; B=$T/bin; mkdir -p "$S" "$B"
V=$T/versions.txt
J=6   # half the threads: keep the box responsive
rec() { printf '%s\t%s\n' "$1" "$2" >> "$V"; }
gitpin() { # url dir ref
  [ -d "$S/$2/.git" ] || git clone -q --recursive "$1" "$S/$2"
  git -C "$S/$2" fetch -q --tags 2>/dev/null || true
  [ -n "${3:-}" ] && git -C "$S/$2" checkout -q "$3" && git -C "$S/$2" submodule update -q --init --recursive
  rec "$2" "$(git -C "$S/$2" describe --tags --always 2>/dev/null) $(git -C "$S/$2" rev-parse HEAD)"
}

stream() {
  mkdir -p "$S/stream"; cd "$S/stream"
  curl -fsSLo stream.c https://www.cs.virginia.edu/stream/FTP/Code/stream.c
  # 80M doubles x 3 arrays = 1.92 GB >> any cache
  gcc -O3 -march=native -fopenmp -mcmodel=medium -DSTREAM_ARRAY_SIZE=80000000 -DNTIMES=20 stream.c -o "$B/stream"
  rec stream "sha256 $(sha256sum stream.c | cut -c1-16) ARRAY=80M NTIMES=20 gcc -O3 -march=native -fopenmp"
}

vulkan_headers() {
  # Header-only deps for ggml-vulkan, pinned to the system Vulkan loader version (e.g. 1.4.357).
  local ver; ver=$(pacman -Q vulkan-icd-loader 2>/dev/null | awk '{print $2}' | cut -d- -f1 | cut -d. -f1-3)
  [ -n "$ver" ] || ver=$(pacman -Q vulkan-tools | awk '{print $2}' | cut -d- -f1 | cut -d. -f1-3)
  gitpin https://github.com/KhronosGroup/Vulkan-Headers.git Vulkan-Headers "v$ver"
  gitpin https://github.com/KhronosGroup/SPIRV-Headers.git SPIRV-Headers "vulkan-sdk-$ver.0" || \
    gitpin https://github.com/KhronosGroup/SPIRV-Headers.git SPIRV-Headers ""
  for d in Vulkan-Headers SPIRV-Headers; do
    rm -rf "$S/$d/build"
    cmake -S "$S/$d" -B "$S/$d/build" -DCMAKE_INSTALL_PREFIX="$T/vk" >/dev/null && cmake --install "$S/$d/build" >/dev/null
  done
}

vkpeak() {
  gitpin https://github.com/nihui/vkpeak.git vkpeak ""
  cmake -S "$S/vkpeak" -B "$S/vkpeak/build" -DCMAKE_BUILD_TYPE=Release >/dev/null && \
  cmake --build "$S/vkpeak/build" -j$J >/dev/null && cp "$S/vkpeak/build/vkpeak" "$B/"
}

llama() {
  vulkan_headers
  gitpin https://github.com/ggml-org/llama.cpp.git llama.cpp ""
  rm -rf "$S/llama.cpp/build"
  cmake -S "$S/llama.cpp" -B "$S/llama.cpp/build" -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF -DVulkan_INCLUDE_DIR="$T/vk/include" -DCMAKE_PREFIX_PATH="$T/vk" >/dev/null && \
  cmake --build "$S/llama.cpp/build" -j$J --target llama-bench >/dev/null && \
  printf '#!/bin/sh\nexec "%s" "$@"\n' "$S/llama.cpp/build/bin/llama-bench" > "$B/llama-bench" && chmod +x "$B/llama-bench"
}

sysbench() {
  gitpin https://github.com/akopytov/sysbench.git sysbench 1.0.20
  cd "$S/sysbench" && ./autogen.sh >/dev/null 2>&1 && \
  ./configure -q --without-mysql --with-system-luajit --prefix="$T" >/dev/null && make -s -j$J >/dev/null && \
  cp src/sysbench "$B/"
}

sevenzip() {
  mkdir -p "$S/7z"; cd "$S/7z"
  curl -fsSLo 7z-linux-x64.tar.xz https://www.7-zip.org/a/7z2501-linux-x64.tar.xz
  tar xf 7z-linux-x64.tar.xz 7zz && cp 7zz "$B/"
  rec 7zip "official binary 7z2501-linux-x64 sha256 $(sha256sum 7z-linux-x64.tar.xz | cut -c1-16)"
}

lmbench() {
  gitpin https://github.com/intel/lmbench.git lmbench ""
  cd "$S/lmbench/src" && make -s CFLAGS="-O2 -fpermissive -std=gnu89 -Wno-error -Wno-implicit-function-declaration -Wno-int-conversion -Wno-incompatible-pointer-types -DHAVE_uint=1" >/dev/null 2>&1
  f=$(find "$S/lmbench/bin" -name lat_mem_rd -type f | head -1); [ -n "$f" ] && cp "$f" "$B/"
}

memtest() {
  mkdir -p "$S/memtest_vulkan"; cd "$S/memtest_vulkan"
  curl -fsSLo mtv.tar.xz https://github.com/GpuZelenograd/memtest_vulkan/releases/download/v0.5.0/memtest_vulkan-v0.5.0_DesktopLinux_X86_64.tar.xz
  tar xf mtv.tar.xz && cp memtest_vulkan "$B/"
  rec memtest_vulkan "v0.5.0 sha256 $(sha256sum mtv.tar.xz | cut -c1-16)"
}

model() {
  mkdir -p "$T/models"; cd "$T/models"
  [ -f llama-2-7b.Q4_0.gguf ] || curl -fsSLo llama-2-7b.Q4_0.gguf \
    https://huggingface.co/TheBloke/Llama-2-7B-GGUF/resolve/main/llama-2-7b.Q4_0.gguf
  rec model "llama-2-7b.Q4_0.gguf sha256 $(sha256sum llama-2-7b.Q4_0.gguf | awk '{print $1}')"
}

what=${1:-all}
for t in $( [ "$what" = all ] && echo stream sevenzip sysbench lmbench vkpeak llama memtest model || echo "$what"); do
  echo "== $t $(date +%T)"; ( $t ) && echo "OK $t" || echo "FAIL $t"
done
ls -la "$B"
