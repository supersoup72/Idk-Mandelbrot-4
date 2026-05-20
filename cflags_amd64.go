// cflags_amd64.go — CGO compiler flags for x86-64.
//
// Targets:
//   • AMD EPYC Genoa (znver4) on the VPS — AVX-512F/DQ/BW/VL/IFMA/VBMI/VNNI/BF16
//     activated via -march=znver4.  GCC 12+ / Clang 15+ required.
//     Falls back gracefully to AVX2+FMA path if compiler rejects znver4
//     (swap to -march=x86-64-v3 in that case).
//
//   • Samsung S20 FE (ARM64): see cflags_arm64.go — unchanged.
//
// Flag notes:
//   -march=znver4          — Zen4 micro-arch: enables AVX-512F/DQ/BW/VL + VNNI etc.
//   -mavx512f/dq/bw/vl     — explicit ISA enables (belt-and-suspenders)
//   -mfma                  — FMA3 (implicit in znver4 but explicit is safer)
//   -ffast-math            — FP reassociation; enables auto-FMA contraction
//   -funroll-loops         — unroll; complements manual unrolls in .c
//   -ftree-vectorize       — auto-vectorise residuals
//   -fomit-frame-pointer   — free rbp for register allocator
//   -fno-stack-protector   — skip canary in hot leaf functions
//   -fstrict-aliasing      — alias-analysis
//   -falign-functions=64   — hot functions on cache-line
//   -falign-loops=32       — inner loops on 32-byte boundary
//   -fprefetch-loop-arrays — auto-prefetch in array loops
//   -fno-plt               — avoid PLT overhead on shared-lib calls
//go:build amd64

package main

// #cgo CFLAGS: -O3 -march=znver4 -mavx512f -mavx512dq -mavx512bw -mavx512vl -mfma -ffast-math -funroll-loops -ftree-vectorize -fomit-frame-pointer -fno-stack-protector -fstrict-aliasing -falign-functions=64 -falign-loops=32 -fprefetch-loop-arrays -fno-plt
import "C"
