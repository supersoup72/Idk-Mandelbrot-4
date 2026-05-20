/*
 * mandelbrot_core.h -- C pixel engine interface for the Go/CGo bridge.
 *
 * Compile flags:
 *   x86-64 (EPYC Genoa / znver4):  -O3 -march=znver4 -mavx512f -mavx512dq -mfma -ffast-math
 *   ARM64  (S20 FE / Cortex-A77):  -O3 -mcpu=cortex-a77 -march=armv8.2-a+fp16+dotprod -ffast-math
 *
 * SIMD dispatch (selected at compile time via preprocessor):
 *   __AVX512F__ && __AVX512DQ__  →  8-wide float64 (EPYC Genoa, NEW)
 *   __AVX2__    && __FMA__       →  4-wide float64  (generic x86 fallback)
 *   __ARM_NEON                   →  2-wide float64 + 4-wide float32 shallow path (S20 FE)
 *   else                         →  scalar
 */
#ifndef MANDELBROT_CORE_H
#define MANDELBROT_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -- fast_log2 / smooth_color — IEEE-754 bit trick, ~5x faster than libm -- */
static inline double fast_log2(double x) {
    uint64_t bits;
    __builtin_memcpy(&bits, &x, 8);
    int e = (int)((bits >> 52) & 0x7FF) - 1023;
    bits = (bits & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull;
    double m;
    __builtin_memcpy(&m, &bits, 8);
    return (double)e + m * (2.0 - 0.3358287811 * m) - 1.6642;
}

static inline double smooth_color(int iter, double rx, double ry) {
    double log2mag = fast_log2(rx*rx + ry*ry) * 0.5;
    return (double)iter - fast_log2(log2mag) + 1.0;
}

/* -- Single-pixel functions (Mariani-Silver border pixels only) ----------- */
double mb_pixel_std(double px, double py, int max_iter);
double mb_pixel_julia(double zr0, double zi0, double jcx, double jcy, int max_iter);

/* -- Perturbation theory scalar inner loop -------------------------------- */
double mb_perturb_pixel(
    const double* __restrict__ ref_x,
    const double* __restrict__ ref_y,
    const double* __restrict__ ref2x,
    const double* __restrict__ ref2y,
    int ref_len,
    double dcx, double dcy,
    double dx0, double dy0,
    int sa_iter,
    double px, double py,
    int max_iter
);

/* -- BLA (Bilinear Approximation) table entry ----------------------------
 *
 * Each entry covers one "step" along the reference orbit:
 *   Ar, Ai   — linear coefficient: dc_out = A * dc_in after `step` iters
 *   r2       — validity radius²: if |dc|² < r2, this hop is safe
 *   step     — reference iterations skipped by this entry
 *   ref_iter — which reference iteration this entry starts at
 */
typedef struct {
    double ar, ai;   /* linear coefficient A */
    double r2;       /* validity radius² */
    int    step;     /* iterations skipped */
    int    ref_iter; /* starting ref iteration */
} BlaEntry;

/* -- BLA + rebasing perturbation row ------------------------------------- */
void mb_perturb_row_bla(
    double* __restrict__ out,
    int w,
    const double* __restrict__ ref_x,
    const double* __restrict__ ref_y,
    const double* __restrict__ ref2x,
    const double* __restrict__ ref2y,
    const double* __restrict__ ref_mag2,
    int ref_len,
    double dcx_base, double dcy,
    double pixel_size,
    double cx_world, double row_py,
    const BlaEntry* __restrict__ bla,
    int bla_len,
    int max_iter
);

/* -- SA + SIMD perturbation row ------------------------------------------
 *
 * CHANGED: now accepts 4th and 5th order SA coefficients (sa_dr/di, sa_er/ei).
 * Pass 0.0 for all four if only using up to 3rd order (backward compatible).
 *
 * Platform dispatch (compile-time):
 *   AVX-512 (znver4):  8 pixels per inner-loop cycle
 *   NEON    (A77):     2 pixels per inner-loop cycle
 *   scalar:            1 pixel per inner-loop cycle
 */
void mb_perturb_row_neon(
    double* __restrict__ out,       /* output: w floats */
    int w,
    const double* __restrict__ ref_x,
    const double* __restrict__ ref_y,
    const double* __restrict__ ref2x,
    const double* __restrict__ ref2y,
    int ref_len,
    double ref_px, double ref_py,
    double dcx_base, double dcy,
    double pixel_size,
    double cx_world, double row_py,
    double dx0_base, double dy0_base,
    double sa_dcx_base, double sa_dcy,
    double sa_ar, double sa_ai,
    double sa_br, double sa_bi,
    double sa_cr, double sa_ci,
    double sa_dr, double sa_di,    /* NEW: 4th order SA coefficients */
    double sa_er, double sa_ei,    /* NEW: 5th order SA coefficients */
    int sa_iter,
    int max_iter
);

/* -- SIMD shallow-zoom row (dispatches to best available path) -----------
 *
 *   AVX-512 (znver4):   8-wide float64, Brent period detection  [NEW]
 *   AVX2+FMA:           4-wide float64, Brent period detection  [FIXED]
 *   ARM NEON f64:       2-wide float64, Brent period detection
 *   ARM NEON f32:       4-wide float32, shallow zoom only       [NEW]
 *   scalar:             1 pixel per cycle
 *
 * The f32 path activates automatically on ARM when pixel_size > 4e-7.
 */
void mb_row_std_neon(
    double* __restrict__ out, int w,
    double cx_world, double py,
    double pixel_size, double half_w,
    int max_iter
);

/* -- Scalar row functions (Julia + fallback) ----------------------------- */
void mb_row_std(
    double* __restrict__ out, int w,
    double cx_world, double py,
    double pixel_size, double half_w,
    int max_iter
);

void mb_row_julia(
    double* __restrict__ out, int w,
    double cx_world, double py,
    double pixel_size, double half_w,
    double jcx, double jcy,
    int max_iter
);

/* -- 4-row interleaved batch (calls SIMD row function per row) ----------- */
void mb_row_std_x4(
    double* __restrict__ out, int w, int n_rows,
    double cx_world, double py_base,
    double pixel_size, double half_w,
    int max_iter
);

#ifdef __cplusplus
}
#endif
#endif /* MANDELBROT_CORE_H */
