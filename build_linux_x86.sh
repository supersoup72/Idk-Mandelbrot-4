#!/bin/bash
# Build script for Linux x86-64
#
# Optimised for:
#   • AMD EPYC Genoa (znver4) — primary VPS target with AVX-512
#   • Falls back gracefully to AVX2+FMA on older CPUs
#
# Requirements:
#   GCC 12+  or  Clang 15+   (both know -march=znver4)
#   Go 1.22+
#
# Ubuntu/Debian:  sudo apt install golang-go gcc-12
# Arch:           sudo pacman -S go gcc
# Fedora:         sudo dnf install golang gcc
#
# If your GCC is older than 12 and rejects -march=znver4, change
# cflags_amd64.go to use -march=x86-64-v3 instead (covers AVX2+FMA).

set -e

echo "=== Mandelbrot builder for Linux x86-64 ==="
echo "Go:  $(go version)"
echo "GCC: $(gcc --version | head -1)"
echo "CPU: $(grep 'model name' /proc/cpuinfo | head -1 | cut -d: -f2 | xargs)"
echo ""

# Detect if compiler supports znver4 (GCC 12+ / Clang 15+)
if gcc -march=znver4 -x c -c /dev/null -o /dev/null 2>/dev/null; then
    echo "Compiler supports -march=znver4 (Zen4/AVX-512 path active)"
else
    echo "WARNING: compiler does not know -march=znver4"
    echo "Patching cflags_amd64.go to use -march=x86-64-v3 (AVX2+FMA fallback)"
    sed -i 's/-march=znver4/-march=x86-64-v3/g; s/-mavx512f//g; s/-mavx512dq//g; s/-mavx512bw//g; s/-mavx512vl//g' cflags_amd64.go
fi

echo ""
echo "Building..."
go build -o mandelbrot .
echo ""
echo "Done! Binary: ./mandelbrot"
echo ""
echo "Detect active SIMD path:"
echo "  Expect '8-wide AVX-512' on EPYC Genoa, '4-wide AVX2' on older x86"
echo ""
echo "Benchmark (shallow, e20 — tests AVX-512 row function):"
echo "  ./mandelbrot --no-interactive --cx=-0.7269 --cy=0.1889 --zoom=1e20 --repeat=5"
echo ""
echo "Benchmark (deep, e32 — tests BLA + AVX-512 perturbation):"
echo "  ./mandelbrot --no-interactive --cx=-1.47872828219977616902121434692406329094 --cy=-0.002575590224323645168594890744282975494392 --zoom=127396267028484819415870936250763.276032 --iter=50000 --repeat=3"
echo ""
echo "Render 1080p PNG:"
echo "  ./mandelbrot --no-interactive --cx=-0.7269 --cy=0.1889 --zoom=1e20 --1080p --pic out.png"
