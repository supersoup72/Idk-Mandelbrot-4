#!/data/data/com.termux/files/usr/bin/bash
# Build script for Termux on Samsung S20 FE (Exynos 990 / Cortex-A77)
#
# What's new in this build:
#   • float32×4 NEON path for shallow zoom (~2× throughput vs float64×2)
#   • Brent period detection in both NEON paths (catches interior pixels fast)
#   • Adaptive rebase threshold (fewer false rebases at moderate depth)
#   • 4th/5th order SA coefficients for deeper zoom efficiency
#
# One-time setup:
#   pkg install golang clang
#
# Then just run:
#   bash build_termux.sh

set -e

echo "=== Mandelbrot builder for Termux (S20 FE) ==="
echo ""

if ! command -v go &>/dev/null; then
    echo "Go not found. Installing..."
    pkg install golang -y
fi

if ! command -v clang &>/dev/null && ! command -v gcc &>/dev/null; then
    echo "C compiler not found. Installing..."
    pkg install clang -y
fi

echo "Go:   $(go version)"
echo "CC:   $(command -v clang 2>/dev/null || command -v gcc)"
echo "CPU:  $(uname -m)"
echo ""

# Verify NEON is available (always true on S20 FE but good to check)
if grep -q neon /proc/cpuinfo 2>/dev/null; then
    echo "NEON: available (float64×2 + float32×4 paths active)"
else
    echo "NEON: not detected (will use scalar fallback)"
fi
echo ""

echo "Building..."
go build -o mandelbrot .

echo ""
echo "Done! Binary: ./mandelbrot"
echo ""
echo "Quick test (shallow zoom — exercises float32×4 path at e6):"
echo "  ./mandelbrot --no-interactive --cx=-0.7269 --cy=0.1889 --zoom=1e6 --repeat=5"
echo ""
echo "Deep zoom test (exercises BLA + NEON perturbation):"
echo "  ./mandelbrot --no-interactive --cx=-0.7269 --cy=0.1889 --zoom=1e20 --repeat=5"
echo ""
echo "Interactive mode:"
echo "  ./mandelbrot"
