// cflags_arm64.go — CGO compiler flags for ARM64 (Samsung S20 FE / Exynos 990 / Cortex-A77).
//
// Exynos 990 cores:
//   • 2× Cortex-A77 @ 2.73 GHz  (big)
//   • 2× Cortex-A77 @ 2.50 GHz  (mid)
//   • 4× Cortex-A55 @ 2.00 GHz  (LITTLE)
//
// S20 FE also ships with Snapdragon 865 in some regions (Cortex-A77 big/mid).
// -mcpu=cortex-a77 is correct for both; it enables ARMv8.2-A + FP16 + dotprod.
//
// Key flags:
//   -mcpu=cortex-a77              — enables NEON, FP16, dotprod, crc32
//   -march=armv8.2-a+fp16+dotprod — explicit ISA (complements mcpu)
//   -ffast-math                   — FP reassociation; enables auto-FMA
//   -funroll-loops / -ftree-vectorize — auto-vectorise / unroll
//   -fprefetch-loop-arrays        — auto-insert PRFM instructions
//   -fomit-frame-pointer          — free x29 for allocator
//   -fno-plt / -fno-stack-protector — reduce overhead in hot paths
//   -fstrict-aliasing             — alias-analysis for better vectorisation
//   -falign-functions=64 / -falign-loops=32 — alignment for I-cache
//go:build arm64

package main

// #cgo CFLAGS: -O3 -mcpu=cortex-a77 -march=armv8.2-a+fp16+dotprod -ffast-math -funroll-loops -ftree-vectorize -fomit-frame-pointer -fno-plt -fstrict-aliasing -falign-functions=64 -falign-loops=32 -fno-stack-protector -fprefetch-loop-arrays
import "C"
