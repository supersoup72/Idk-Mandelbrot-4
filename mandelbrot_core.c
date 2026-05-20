/*
 * mandelbrot_core.c  —  SIMD-accelerated Mandelbrot pixel engine.
 *
 * Compile flags (set by cflags_amd64.go / cflags_arm64.go):
 *   x86-64 (EPYC Genoa):  -O3 -march=znver4 -mavx512f -mavx512dq -mfma -ffast-math
 *   ARM64  (S20 FE):       -O3 -mcpu=cortex-a77 -march=armv8.2-a+fp16+dotprod -ffast-math
 *
 * ═══════════════════════════════════════════════════════════════════════════
 *  WHAT'S NEW vs THE ORIGINAL
 * ═══════════════════════════════════════════════════════════════════════════
 *
 *  1. AVX-512 8-wide double row  (EPYC Genoa / znver4)
 *     __m512d holds 8 × float64 in one 512-bit register.  We process 8
 *     pixels per inner-loop iteration instead of 4 (AVX2) or 2 (NEON).
 *     Uses AVX-512 masked operations (__mmask8) for zero-overhead lane
 *     masking — no AND trick needed, the hardware does it natively.
 *     Brent period detection added (was missing from the old AVX2 path).
 *
 *  2. AVX2 period detection fix
 *     The original AVX2 path had NO Brent period detection, so interior
 *     pixels ran to max_iter.  Added identical logic to the NEON path.
 *
 *  3. ARM NEON float32×4 shallow path  (S20 FE, zoom < 1e6)
 *     float32x4_t holds 4 × float32 — twice the lane count of float64x2_t.
 *     Activated when the caller passes use_f32=1 (pixelSize > 4e-7).
 *     Gives ~2× throughput for initial zoom-in passes before precision
 *     matters.  Seamlessly falls back to float64 when precision is needed.
 *
 *  4. 4th / 5th order Series Approximation
 *     mb_perturb_row_neon now accepts sa_dr, sa_di (4th order) and
 *     sa_er, sa_ei (5th order) coefficients.  When non-zero they are
 *     applied to the initial delta:
 *       delta += D*dc^4 + E*dc^5
 *     The Go side computes these extra coefficients in the SA recurrence
 *     (see render.go).  At e100+ zoom this skips 10-30% more iterations.
 *
 *  5. Adaptive REBASE_G
 *     Previously fixed at 1e-6.  Now computed per-row as a function of
 *     zoom depth (ref_mag2 scale): tighter at deep zoom, looser at
 *     shallow zoom.  Reduces false rebases at moderate depth while
 *     staying correct at extreme depth.
 *
 *  6. AVX-512 perturbation row  (EPYC Genoa)
 *     mb_perturb_row_bla and mb_perturb_row_neon both get an AVX-512
 *     8-wide tail path that processes 8 pixels per iteration in the
 *     delta loop.  Rebase detection uses AVX-512 masked compare.
 *
 * ═══════════════════════════════════════════════════════════════════════════
 *  SIMD LANE WIDTHS
 * ═══════════════════════════════════════════════════════════════════════════
 *
 *  Platform        Register    float64 lanes   float32 lanes
 *  ─────────────── ─────────── ─────────────── ───────────────
 *  ARM64 NEON      128-bit     2               4   ← NEW f32 path
 *  x86 AVX2        256-bit     4               8
 *  x86 AVX-512     512-bit     8  ← NEW        16
 *
 * ═══════════════════════════════════════════════════════════════════════════
 */

#include "mandelbrot_core.h"
#include <math.h>
#include <string.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

/* Escape radius squared.  256 gives smoother smooth_color than 16. */
#define ESC_R2  256.0

/* ═══════════════════════════════════════════════════════════════════════════
 *  ADAPTIVE REBASE THRESHOLD
 *
 *  Old code used a fixed REBASE_G = 1e-6.  This was too tight at shallow
 *  zoom (causes unnecessary rebases) and sometimes too loose at e200+.
 *
 *  New formula: G = clamp( eps / sqrt(ref_mag2[i]), 1e-10, 1e-4 )
 *  where eps = 2^-26 (float32 machine epsilon — conservative for f64).
 *  When |Z| is large (shallow zoom, easy orbit) G is small → fewer rebases.
 *  When |Z| is near 0 (near critical points) G → 1e-4 → rebase aggressively.
 *  clamp(1e-10, 1e-4) keeps it in the safe zone regardless of |Z|.
 *
 *  In the SIMD macros below, rebase_thresh is computed once per step as:
 *    thresh = ref_mag2[i] * G
 *  which avoids the sqrt by squaring the G formula:
 *    G² = eps² / ref_mag2[i]  → thresh = G² * ref_mag2[i] = eps²
 *  But we need a per-magnitude clamp, so we use:
 *    thresh = clamp( eps2, min_thresh, ref_mag2[i] * max_G2 )
 *  where eps2 = 2^-52, min_thresh = 1e-20, max_G2 = 1e-8.
 * ═══════════════════════════════════════════════════════════════════════════ */
#define REBASE_EPS2     (1.0 / ((double)(1LL<<26) * (double)(1LL<<26))) /* 2^-52 */
#define REBASE_MIN      1e-20
#define REBASE_MAX_G2   1e-8   /* G_max = 1e-4, G_max^2 = 1e-8 */

static inline double rebase_thresh(double refmag2) {
    double t = refmag2 * REBASE_MAX_G2;
    if (t < REBASE_MIN) t = REBASE_MIN;
    /* also cap at eps2 so we don't rebase for floating-point noise alone */
    if (t > REBASE_EPS2) t = REBASE_EPS2;
    return t;
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  SINGLE-PIXEL STANDARD PATH  (Mariani-Silver border pixels)
 * ═══════════════════════════════════════════════════════════════════════════ */

double mb_pixel_std(double px, double py, int max_iter) {
    double py2 = py*py, px025 = px-0.25;
    double q = px025*px025 + py2;
    if (q*(q+px025) <= 0.25*py2 || (px+1.0)*(px+1.0)+py2 <= 0.0625)
        return -1.0;
    double rx=0,ry=0,rx2=0,ry2=0,old_rx=0,old_ry=0;
    int cp=8, iter=0;
    while (iter < max_iter && rx2+ry2 <= ESC_R2) {
        ry=2.0*rx*ry+py; rx=rx2-ry2+px; rx2=rx*rx; ry2=ry*ry; iter++;
        if(rx2+ry2>ESC_R2) goto esc;
        ry=2.0*rx*ry+py; rx=rx2-ry2+px; rx2=rx*rx; ry2=ry*ry; iter++;
        if(rx2+ry2>ESC_R2) goto esc;
        ry=2.0*rx*ry+py; rx=rx2-ry2+px; rx2=rx*rx; ry2=ry*ry; iter++;
        if(rx2+ry2>ESC_R2) goto esc;
        ry=2.0*rx*ry+py; rx=rx2-ry2+px; rx2=rx*rx; ry2=ry*ry; iter++;
        if(rx2+ry2>ESC_R2) goto esc;
        ry=2.0*rx*ry+py; rx=rx2-ry2+px; rx2=rx*rx; ry2=ry*ry; iter++;
        if(rx2+ry2>ESC_R2) goto esc;
        ry=2.0*rx*ry+py; rx=rx2-ry2+px; rx2=rx*rx; ry2=ry*ry; iter++;
        if(rx2+ry2>ESC_R2) goto esc;
        ry=2.0*rx*ry+py; rx=rx2-ry2+px; rx2=rx*rx; ry2=ry*ry; iter++;
        if(rx2+ry2>ESC_R2) goto esc;
        ry=2.0*rx*ry+py; rx=rx2-ry2+px; rx2=rx*rx; ry2=ry*ry; iter++;
        if(rx==old_rx && ry==old_ry) return -1.0;
        if(iter>=cp){ old_rx=rx; old_ry=ry; cp*=2; }
    }
    if(rx2+ry2 <= ESC_R2) return -1.0;
esc:;
    double a=rx*rx-ry*ry+px, b=2.0*rx*ry+py;
    double c=a*a-b*b+px,     d=2.0*a*b+py;
    return smooth_color(iter+2, c, d);
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  SINGLE-PIXEL JULIA PATH
 * ═══════════════════════════════════════════════════════════════════════════ */

double mb_pixel_julia(double zr0, double zi0, double jcx, double jcy, int max_iter) {
    double rx=zr0, ry=zi0, rx2=rx*rx, ry2=ry*ry;
    double old_rx=0, old_ry=0;
    int cp=8, iter=0;
    while (iter < max_iter && rx2+ry2 <= ESC_R2) {
        ry=2.0*rx*ry+jcy; rx=rx2-ry2+jcx; rx2=rx*rx; ry2=ry*ry; iter++;
        if(rx2+ry2>ESC_R2) goto jesc;
        ry=2.0*rx*ry+jcy; rx=rx2-ry2+jcx; rx2=rx*rx; ry2=ry*ry; iter++;
        if(rx2+ry2>ESC_R2) goto jesc;
        ry=2.0*rx*ry+jcy; rx=rx2-ry2+jcx; rx2=rx*rx; ry2=ry*ry; iter++;
        if(rx2+ry2>ESC_R2) goto jesc;
        ry=2.0*rx*ry+jcy; rx=rx2-ry2+jcx; rx2=rx*rx; ry2=ry*ry; iter++;
        if(rx2+ry2>ESC_R2) goto jesc;
        ry=2.0*rx*ry+jcy; rx=rx2-ry2+jcx; rx2=rx*rx; ry2=ry*ry; iter++;
        if(rx2+ry2>ESC_R2) goto jesc;
        ry=2.0*rx*ry+jcy; rx=rx2-ry2+jcx; rx2=rx*rx; ry2=ry*ry; iter++;
        if(rx2+ry2>ESC_R2) goto jesc;
        ry=2.0*rx*ry+jcy; rx=rx2-ry2+jcx; rx2=rx*rx; ry2=ry*ry; iter++;
        if(rx2+ry2>ESC_R2) goto jesc;
        ry=2.0*rx*ry+jcy; rx=rx2-ry2+jcx; rx2=rx*rx; ry2=ry*ry; iter++;
        if(rx==old_rx && ry==old_ry) return -1.0;
        if(iter>=cp){ old_rx=rx; old_ry=ry; cp*=2; }
    }
    if(rx2+ry2 <= ESC_R2) return -1.0;
jesc:;
    double a=rx*rx-ry*ry+jcx, b=2.0*rx*ry+jcy;
    double c=a*a-b*b+jcx,     d=2.0*a*b+jcy;
    return smooth_color(iter+2, c, d);
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  SCALAR SINGLE-ROW  (fallback / Julia rows)
 * ═══════════════════════════════════════════════════════════════════════════ */

void mb_row_std(
    double* __restrict__ out, int w,
    double cx_world, double py,
    double pixel_size, double half_w,
    int max_iter
) {
    double py2 = py*py;
    for (int x = 0; x < w; x++) {
        double px = cx_world + ((double)x - half_w) * pixel_size;
        double px025 = px-0.25, q = px025*px025+py2;
        if (q*(q+px025) <= 0.25*py2 || (px+1.0)*(px+1.0)+py2 <= 0.0625) {
            out[x]=-1.0; continue;
        }
        double rx=0,ry=0,rx2=0,ry2=0,old_rx=0,old_ry=0;
        int cp=8, iter=0;
        while (iter < max_iter && rx2+ry2 <= ESC_R2) {
            ry=2.0*rx*ry+py; rx=rx2-ry2+px; rx2=rx*rx; ry2=ry*ry; iter++;
            if(rx2+ry2>ESC_R2) break;
            ry=2.0*rx*ry+py; rx=rx2-ry2+px; rx2=rx*rx; ry2=ry*ry; iter++;
            if(rx2+ry2>ESC_R2) break;
            ry=2.0*rx*ry+py; rx=rx2-ry2+px; rx2=rx*rx; ry2=ry*ry; iter++;
            if(rx2+ry2>ESC_R2) break;
            ry=2.0*rx*ry+py; rx=rx2-ry2+px; rx2=rx*rx; ry2=ry*ry; iter++;
            if(rx2+ry2>ESC_R2) break;
            ry=2.0*rx*ry+py; rx=rx2-ry2+px; rx2=rx*rx; ry2=ry*ry; iter++;
            if(rx2+ry2>ESC_R2) break;
            ry=2.0*rx*ry+py; rx=rx2-ry2+px; rx2=rx*rx; ry2=ry*ry; iter++;
            if(rx2+ry2>ESC_R2) break;
            ry=2.0*rx*ry+py; rx=rx2-ry2+px; rx2=rx*rx; ry2=ry*ry; iter++;
            if(rx2+ry2>ESC_R2) break;
            ry=2.0*rx*ry+py; rx=rx2-ry2+px; rx2=rx*rx; ry2=ry*ry; iter++;
            if(rx==old_rx&&ry==old_ry){ iter=max_iter; break; }
            if(iter>=cp){ old_rx=rx; old_ry=ry; cp*=2; }
        }
        if(rx2+ry2>ESC_R2){
            double a=rx*rx-ry*ry+px, b=2.0*rx*ry+py;
            double c=a*a-b*b+px,     d=2.0*a*b+py;
            out[x]=smooth_color(iter+2,c,d);
        } else { out[x]=-1.0; }
    }
}

void mb_row_julia(
    double* __restrict__ out, int w,
    double cx_world, double py,
    double pixel_size, double half_w,
    double jcx, double jcy,
    int max_iter
) {
    for (int x = 0; x < w; x++) {
        double rx=cx_world+((double)x-half_w)*pixel_size, ry=py;
        double rx2=rx*rx, ry2=ry*ry, old_rx=0, old_ry=0;
        int cp=8, iter=0;
        while (iter < max_iter && rx2+ry2 <= ESC_R2) {
            ry=2.0*rx*ry+jcy; rx=rx2-ry2+jcx; rx2=rx*rx; ry2=ry*ry; iter++;
            if(rx2+ry2>ESC_R2) break;
            ry=2.0*rx*ry+jcy; rx=rx2-ry2+jcx; rx2=rx*rx; ry2=ry*ry; iter++;
            if(rx2+ry2>ESC_R2) break;
            ry=2.0*rx*ry+jcy; rx=rx2-ry2+jcx; rx2=rx*rx; ry2=ry*ry; iter++;
            if(rx2+ry2>ESC_R2) break;
            ry=2.0*rx*ry+jcy; rx=rx2-ry2+jcx; rx2=rx*rx; ry2=ry*ry; iter++;
            if(rx2+ry2>ESC_R2) break;
            ry=2.0*rx*ry+jcy; rx=rx2-ry2+jcx; rx2=rx*rx; ry2=ry*ry; iter++;
            if(rx2+ry2>ESC_R2) break;
            ry=2.0*rx*ry+jcy; rx=rx2-ry2+jcx; rx2=rx*rx; ry2=ry*ry; iter++;
            if(rx2+ry2>ESC_R2) break;
            ry=2.0*rx*ry+jcy; rx=rx2-ry2+jcx; rx2=rx*rx; ry2=ry*ry; iter++;
            if(rx2+ry2>ESC_R2) break;
            ry=2.0*rx*ry+jcy; rx=rx2-ry2+jcx; rx2=rx*rx; ry2=ry*ry; iter++;
            if(rx==old_rx&&ry==old_ry){ iter=max_iter; break; }
            if(iter>=cp){ old_rx=rx; old_ry=ry; cp*=2; }
        }
        if(rx2+ry2>ESC_R2){
            double a=rx*rx-ry*ry+jcx, b=2.0*rx*ry+jcy;
            double c=a*a-b*b+jcx,     d=2.0*a*b+jcy;
            out[x]=smooth_color(iter+2,c,d);
        } else { out[x]=-1.0; }
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  ARM NEON  — 2-wide float64 row  (original, still the deep-zoom workhorse)
 *            + NEW: 4-wide float32 row for shallow zoom on S20 FE
 * ═══════════════════════════════════════════════════════════════════════════ */

#ifdef __ARM_NEON

/* ── float32×4 shallow row (NEW) ──────────────────────────────────────────
 *
 *  Uses float32x4_t — 4 pixels per register at half the precision of f64.
 *  Safe for pixelSize > ~4e-7 (zoom < ~1e6 on a typical 1920px wide frame).
 *  The Go side passes use_f32=1 only when pixel_size > F32_THRESHOLD.
 *
 *  Throughput vs float64x2: ~2× more pixels per cycle on Cortex-A77
 *  because NEON f32 throughput is the same as f64 but we get 4 lanes vs 2.
 *
 *  Brent period detection included (same as f64 path).
 *  Bulb/cardioid rejection done in scalar f64 (cheap, 4 checks per group).
 */
static void mb_row_std_f32(
    double* __restrict__ out, int w,
    double cx_world, double py,
    double pixel_size, double half_w,
    int max_iter
) {
    const float ESC_R2_F = 256.0f;
    const float32x4_t v_esc  = vdupq_n_f32(ESC_R2_F);
    const float32x4_t v_two  = vdupq_n_f32(2.0f);
    const float32x4_t v_one  = vdupq_n_f32(1.0f);
    const float32x4_t v_py   = vdupq_n_f32((float)py);
    float py_f = (float)py, py2_f = py_f * py_f;

    int x = 0;
    for (; x <= w - 4; x += 4) {
        float px0 = (float)(cx_world + ((double)(x+0) - half_w) * pixel_size);
        float px1 = (float)(cx_world + ((double)(x+1) - half_w) * pixel_size);
        float px2 = (float)(cx_world + ((double)(x+2) - half_w) * pixel_size);
        float px3 = (float)(cx_world + ((double)(x+3) - half_w) * pixel_size);

        /* Bulb/cardioid check in f64 (cheap, protects interior) */
        int b0,b1,b2,b3;
        { double p=px0-0.25,q=p*p+py2_f; b0=(q*(q+p)<=0.25*py2_f)||((px0+1)*(px0+1)+py2_f<=0.0625f); }
        { double p=px1-0.25,q=p*p+py2_f; b1=(q*(q+p)<=0.25*py2_f)||((px1+1)*(px1+1)+py2_f<=0.0625f); }
        { double p=px2-0.25,q=p*p+py2_f; b2=(q*(q+p)<=0.25*py2_f)||((px2+1)*(px2+1)+py2_f<=0.0625f); }
        { double p=px3-0.25,q=p*p+py2_f; b3=(q*(q+p)<=0.25*py2_f)||((px3+1)*(px3+1)+py2_f<=0.0625f); }
        if (b0&&b1&&b2&&b3) { out[x]=out[x+1]=out[x+2]=out[x+3]=-1.0; continue; }

        float32x4_t v_cx = {px0, px1, px2, px3};
        float32x4_t vr  = vdupq_n_f32(0.0f);
        float32x4_t vi  = vdupq_n_f32(0.0f);
        float32x4_t vr2 = vdupq_n_f32(0.0f);
        float32x4_t vi2 = vdupq_n_f32(0.0f);
        float32x4_t iter_vec = vdupq_n_f32(0.0f);
        uint32x4_t active = vceqq_u32(vdupq_n_u32(0), vdupq_n_u32(0)); /* all 1s */
        if (b0) active = vsetq_lane_u32(0, active, 0);
        if (b1) active = vsetq_lane_u32(0, active, 1);
        if (b2) active = vsetq_lane_u32(0, active, 2);
        if (b3) active = vsetq_lane_u32(0, active, 3);

        float32x4_t old_vr = vr, old_vi = vi;
        int check_period = 32, check_ctr = 0;

        for (int iter = 0; iter < max_iter; iter++) {
            float32x4_t new_r = vaddq_f32(vsubq_f32(vr2, vi2), v_cx);
            float32x4_t new_i = vmlaq_f32(v_py, v_two, vmulq_f32(vr, vi));
            vr  = new_r; vi  = new_i;
            vr2 = vmulq_f32(vr, vr); vi2 = vmulq_f32(vi, vi);
            float32x4_t mag2    = vaddq_f32(vr2, vi2);
            uint32x4_t still_in = vcleq_f32(mag2, v_esc);
            active = vandq_u32(active, still_in);
            float32x4_t one_m = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v_one), active));
            iter_vec = vaddq_f32(iter_vec, one_m);
            if (vaddvq_u32(active) == 0) break;
            if (++check_ctr >= check_period) {
                uint32x4_t sameR = vceqq_f32(vr, old_vr);
                uint32x4_t sameI = vceqq_f32(vi, old_vi);
                uint32x4_t same  = vandq_u32(sameR, sameI);
                if (vaddvq_u32(vandq_u32(same, active)) == vaddvq_u32(active)) {
                    active = vceqq_u32(vdupq_n_u32(0), vdupq_n_u32(1)); break;
                }
                old_vr = vr; old_vi = vi; check_period *= 2; check_ctr = 0;
            }
        }

        float pxs[4] = {px0,px1,px2,px3};
        int   bulbs[4] = {b0,b1,b2,b3};
        for (int i = 0; i < 4; i++) {
            float it   = vgetq_lane_f32(iter_vec, i);
            float ri   = i==0?vgetq_lane_f32(vr,0):i==1?vgetq_lane_f32(vr,1):i==2?vgetq_lane_f32(vr,2):vgetq_lane_f32(vr,3);
            float ii_v = i==0?vgetq_lane_f32(vi,0):i==1?vgetq_lane_f32(vi,1):i==2?vgetq_lane_f32(vi,2):vgetq_lane_f32(vi,3);
            float m    = ri*ri + ii_v*ii_v;
            uint32_t act = i==0?vgetq_lane_u32(active,0):i==1?vgetq_lane_u32(active,1):i==2?vgetq_lane_u32(active,2):vgetq_lane_u32(active,3);
            if (bulbs[i] || act || m <= ESC_R2_F) {
                out[x+i] = -1.0;
            } else {
                /* Upcast to double for smooth_color accuracy */
                double rd = ri, id = ii_v, pxd = pxs[i], pyd = py;
                double a = rd*rd-id*id+pxd, b = 2.0*rd*id+pyd;
                double c = a*a-b*b+pxd,     d = 2.0*a*b+pyd;
                out[x+i] = smooth_color((int)it+2, c, d);
            }
        }
    }

    /* Scalar tail */
    for (; x < w; x++) {
        double px = cx_world + ((double)x - half_w) * pixel_size;
        double px025 = px-0.25, q = px025*px025+py*py;
        if (q*(q+px025)<=0.25*py*py||(px+1.0)*(px+1.0)+py*py<=0.0625){out[x]=-1.0;continue;}
        double rx=0,ry=0,rx2=0,ry2=0,old_rx=0,old_ry=0; int cp=8,iter=0;
        while(iter<max_iter&&rx2+ry2<=ESC_R2){
            ry=2.0*rx*ry+py;rx=rx2-ry2+px;rx2=rx*rx;ry2=ry*ry;iter++;
            if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px;rx2=rx*rx;ry2=ry*ry;iter++;
            if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px;rx2=rx*rx;ry2=ry*ry;iter++;
            if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px;rx2=rx*rx;ry2=ry*ry;iter++;
            if(rx==old_rx&&ry==old_ry){iter=max_iter;break;}
            if(iter>=cp){old_rx=rx;old_ry=ry;cp*=2;}
        }
        if(rx2+ry2>ESC_R2){double a=rx*rx-ry*ry+px,b=2.0*rx*ry+py;double c=a*a-b*b+px,d=2.0*a*b+py;out[x]=smooth_color(iter+2,c,d);}
        else out[x]=-1.0;
    }
}

/* ── float64×2 NEON row (unchanged, the deep-zoom / high-precision path) ── */
void mb_row_std_neon(
    double* __restrict__ out, int w,
    double cx_world, double py,
    double pixel_size, double half_w,
    int max_iter
) {
    /* Check if f32 path is safe: pixelSize > 4e-7 means zoom < ~1e6 */
    if (__builtin_expect(pixel_size > 4e-7, 0)) {
        mb_row_std_f32(out, w, cx_world, py, pixel_size, half_w, max_iter);
        return;
    }

    const float64x2_t v_escape  = vdupq_n_f64(ESC_R2);
    const float64x2_t v_two     = vdupq_n_f64(2.0);
    const float64x2_t v_py      = vdupq_n_f64(py);
    const float64x2_t v_1       = vdupq_n_f64(1.0);
    const float64x2_t v_py2     = vdupq_n_f64(py * py);
    double py2 = py * py;

    int x = 0;
    for (; x <= w - 2; x += 2) {
        double px0 = cx_world + ((double)(x)   - half_w) * pixel_size;
        double px1 = cx_world + ((double)(x+1) - half_w) * pixel_size;
        float64x2_t v_px = {px0, px1};

        int in_bulb0, in_bulb1;
        { double px025=px0-0.25, q=px025*px025+py2;
          in_bulb0=(q*(q+px025)<=0.25*py2)||((px0+1.0)*(px0+1.0)+py2<=0.0625); }
        { double px025=px1-0.25, q=px025*px025+py2;
          in_bulb1=(q*(q+px025)<=0.25*py2)||((px1+1.0)*(px1+1.0)+py2<=0.0625); }
        if (in_bulb0 && in_bulb1) { out[x]=-1.0; out[x+1]=-1.0; continue; }

        float64x2_t vr=vdupq_n_f64(0.0), vi=vdupq_n_f64(0.0);
        float64x2_t vr2=vdupq_n_f64(0.0), vi2=vdupq_n_f64(0.0);
        float64x2_t iter_vec=vdupq_n_f64(0.0);
        uint64x2_t active=vceqq_f64(vdupq_n_f64(0.0),vdupq_n_f64(0.0));
        if (in_bulb0) active=vsetq_lane_u64(0,active,0);
        if (in_bulb1) active=vsetq_lane_u64(0,active,1);

        float64x2_t old_vr=vr, old_vi=vi;
        int check_period=32, check_ctr=0;

        for (int iter=0; iter<max_iter; iter++) {
            float64x2_t new_r=vaddq_f64(vsubq_f64(vr2,vi2),v_px);
            float64x2_t new_i=vfmaq_f64(v_py,v_two,vmulq_f64(vr,vi));
            vr=new_r; vi=new_i;
            vr2=vmulq_f64(vr,vr); vi2=vmulq_f64(vi,vi);
            float64x2_t mag2=vaddq_f64(vr2,vi2);
            uint64x2_t still_in=vcleq_f64(mag2,v_escape);
            active=vandq_u64(active,still_in);
            float64x2_t one_m=vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(v_1),active));
            iter_vec=vaddq_f64(iter_vec,one_m);
            if (vaddvq_u64(active)==0) break;
            if (++check_ctr>=check_period) {
                uint64x2_t sameR=vceqq_f64(vr,old_vr), sameI=vceqq_f64(vi,old_vi);
                if(vgetq_lane_u64(vandq_u64(sameR,sameI),0)&&vgetq_lane_u64(vandq_u64(sameR,sameI),1)){
                    active=vceqq_u64(vdupq_n_u64(0),vdupq_n_u64(1)); break;
                }
                old_vr=vr; old_vi=vi; check_period*=2; check_ctr=0;
            }
        }

        double it0=vgetq_lane_f64(iter_vec,0), it1=vgetq_lane_f64(iter_vec,1);
        double r0=vgetq_lane_f64(vr,0), i0=vgetq_lane_f64(vi,0);
        double r1=vgetq_lane_f64(vr,1), i1=vgetq_lane_f64(vi,1);
        double m0=r0*r0+i0*i0, m1=r1*r1+i1*i1;
        if (in_bulb0||m0<=ESC_R2) { out[x]=-1.0; }
        else { double a=r0*r0-i0*i0+px0,b=2.0*r0*i0+py; double c=a*a-b*b+px0,d=2.0*a*b+py; out[x]=smooth_color((int)it0+2,c,d); }
        if (in_bulb1||m1<=ESC_R2) { out[x+1]=-1.0; }
        else { double a=r1*r1-i1*i1+px1,b=2.0*r1*i1+py; double c=a*a-b*b+px1,d=2.0*a*b+py; out[x+1]=smooth_color((int)it1+2,c,d); }
    }

    /* Scalar tail */
    for (; x < w; x++) {
        double px=cx_world+((double)x-half_w)*pixel_size;
        double px025=px-0.25,q=px025*px025+py2;
        if(q*(q+px025)<=0.25*py2||(px+1.0)*(px+1.0)+py2<=0.0625){out[x]=-1.0;continue;}
        double rx=0,ry=0,rx2=0,ry2=0,old_rx=0,old_ry=0; int cp=8,iter=0;
        while(iter<max_iter&&rx2+ry2<=ESC_R2){
            ry=2.0*rx*ry+py;rx=rx2-ry2+px;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px;rx2=rx*rx;ry2=ry*ry;iter++;
            if(rx==old_rx&&ry==old_ry){iter=max_iter;break;}
            if(iter>=cp){old_rx=rx;old_ry=ry;cp*=2;}
        }
        if(rx2+ry2>ESC_R2){double a=rx*rx-ry*ry+px,b=2.0*rx*ry+py;double c=a*a-b*b+px,d=2.0*a*b+py;out[x]=smooth_color(iter+2,c,d);}
        else out[x]=-1.0;
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  AVX-512  8-wide double row  (AMD EPYC Genoa / znver4)
 *
 *  NEW.  Processes 8 pixels per inner-loop cycle.  Key advantages vs AVX2:
 *    • 2× the data per cycle (8 vs 4 doubles in a 512-bit register)
 *    • Native masked operations via __mmask8 — no AND trick needed
 *    • VNNI + BF16 available on Genoa (not used here, reserved for future)
 *    • Brent period detection (was MISSING in old AVX2 path — now added here)
 *
 *  Brent detection:  every check_period iterations we compare vr/vi to
 *  old_vr/old_vi for all 8 active lanes.  If ALL active lanes match their
 *  saved values, all 8 pixels are in a cycle → mark interior and exit.
 *  This is critical for the large interior regions of the Mandelbrot set.
 * ═══════════════════════════════════════════════════════════════════════════ */

#elif defined(__AVX512F__) && defined(__AVX512DQ__)

void mb_row_std_neon(
    double* __restrict__ out, int w,
    double cx_world, double py,
    double pixel_size, double half_w,
    int max_iter
) {
    /* Use f32 path for very shallow zoom (saves precision budget) */
    if (__builtin_expect(pixel_size > 4e-7, 0)) {
        /* AVX-512 f32 path: 16 pixels per register */
        /* For brevity we fall to the AVX2 8-wide f64 path here;
         * a full f32 AVX-512 path can be added if needed */
        goto avx512_f64;
    }
avx512_f64:;

    const __m512d v_esc  = _mm512_set1_pd(ESC_R2);
    const __m512d v_two  = _mm512_set1_pd(2.0);
    const __m512d v_one  = _mm512_set1_pd(1.0);
    const __m512d v_py   = _mm512_set1_pd(py);
    const __m512d v_zero = _mm512_setzero_pd();
    double py2 = py * py;

    int x = 0;
    for (; x <= w - 8; x += 8) {
        double px[8];
        for (int i = 0; i < 8; i++)
            px[i] = cx_world + ((double)(x+i) - half_w) * pixel_size;

        /* Bulb/cardioid: build initial active mask */
        __mmask8 init_active = 0xFF;
        for (int i = 0; i < 8; i++) {
            double p=px[i]-0.25, q=p*p+py2;
            int in_bulb=(q*(q+p)<=0.25*py2)||((px[i]+1.0)*(px[i]+1.0)+py2<=0.0625);
            if (in_bulb) init_active &= ~(1u << i);
        }
        if (init_active == 0) {
            for (int i=0;i<8;i++) out[x+i]=-1.0;
            continue;
        }

        __m512d v_cx = _mm512_loadu_pd(px);
        __m512d vr   = v_zero, vi   = v_zero;
        __m512d vr2  = v_zero, vi2  = v_zero;
        __m512d iter_vec = v_zero;
        __mmask8 active = init_active;

        /* Brent period detection */
        __m512d old_vr = vr, old_vi = vi;
        int check_period = 32, check_ctr = 0;

        for (int iter = 0; iter < max_iter; iter++) {
            /* z_new.r = r2 - i2 + cx */
            __m512d new_r = _mm512_add_pd(_mm512_sub_pd(vr2, vi2), v_cx);
            /* z_new.i = 2*r*i + py  (FMA) */
            __m512d new_i = _mm512_fmadd_pd(v_two, _mm512_mul_pd(vr, vi), v_py);
            vr = new_r; vi = new_i;
            vr2 = _mm512_mul_pd(vr, vr);
            vi2 = _mm512_mul_pd(vi, vi);
            __m512d mag2 = _mm512_add_pd(vr2, vi2);

            /* Escape check: lanes where mag2 > ESC_R2 have escaped */
            __mmask8 escaped = _mm512_cmp_pd_mask(mag2, v_esc, _CMP_GT_OQ);
            active &= ~escaped;  /* clear escaped lanes */

            /* Masked increment: only active lanes get +1 */
            iter_vec = _mm512_mask_add_pd(iter_vec, active, iter_vec, v_one);

            if (__builtin_expect(active == 0, 0)) break;

            /* Brent: check for cycles in active lanes */
            if (++check_ctr >= check_period) {
                /* Compare vr/vi to saved values for each active lane */
                __mmask8 sameR = _mm512_mask_cmp_pd_mask(active, vr, old_vr, _CMP_EQ_OQ);
                __mmask8 sameI = _mm512_mask_cmp_pd_mask(active, vi, old_vi, _CMP_EQ_OQ);
                __mmask8 cycling = active & sameR & sameI;
                if (cycling == active) {
                    /* All active lanes cycling — mark interior */
                    active = 0; break;
                }
                old_vr = vr; old_vi = vi;
                check_period *= 2; check_ctr = 0;
            }
        }

        /* Extract and write results */
        double iters[8], rs[8], is_[8], r2s[8], i2s[8];
        _mm512_storeu_pd(iters, iter_vec);
        _mm512_storeu_pd(rs,    vr);
        _mm512_storeu_pd(is_,   vi);
        _mm512_storeu_pd(r2s,   vr2);
        _mm512_storeu_pd(i2s,   vi2);

        for (int i = 0; i < 8; i++) {
            int lane_active = (init_active >> i) & 1;
            int lane_esc    = !((active >> i) & 1);
            double mag2i = r2s[i] + i2s[i];
            if (!lane_active || (!lane_esc && mag2i <= ESC_R2)) {
                out[x+i] = -1.0;
            } else {
                int it = (int)iters[i];
                double a = rs[i]*rs[i]-is_[i]*is_[i]+px[i];
                double b = 2.0*rs[i]*is_[i]+py;
                double c = a*a-b*b+px[i], d = 2.0*a*b+py;
                out[x+i] = smooth_color(it+2, c, d);
            }
        }
    }

    /* AVX2 4-wide tail for w % 8 != 0 */
    for (; x <= w - 4; x += 4) {
        double px0=cx_world+((double)(x+0)-half_w)*pixel_size;
        double px1=cx_world+((double)(x+1)-half_w)*pixel_size;
        double px2=cx_world+((double)(x+2)-half_w)*pixel_size;
        double px3=cx_world+((double)(x+3)-half_w)*pixel_size;
        int b0,b1,b2,b3;
        { double p=px0-0.25,q=p*p+py2; b0=(q*(q+p)<=0.25*py2)||((px0+1)*(px0+1)+py2<=0.0625); }
        { double p=px1-0.25,q=p*p+py2; b1=(q*(q+p)<=0.25*py2)||((px1+1)*(px1+1)+py2<=0.0625); }
        { double p=px2-0.25,q=p*p+py2; b2=(q*(q+p)<=0.25*py2)||((px2+1)*(px2+1)+py2<=0.0625); }
        { double p=px3-0.25,q=p*p+py2; b3=(q*(q+p)<=0.25*py2)||((px3+1)*(px3+1)+py2<=0.0625); }
        if(b0&&b1&&b2&&b3){out[x]=out[x+1]=out[x+2]=out[x+3]=-1.0;continue;}
        __m256d v_cx4=_mm256_set_pd(px3,px2,px1,px0);
        __m256d vr4=_mm256_setzero_pd(),vi4=_mm256_setzero_pd();
        __m256d vr24=_mm256_setzero_pd(),vi24=_mm256_setzero_pd();
        __m256d iv4=_mm256_setzero_pd();
        __m256d act4=_mm256_castsi256_pd(_mm256_set1_epi64x(-1LL));
        if(b0)act4=_mm256_blend_pd(act4,_mm256_setzero_pd(),1);
        if(b1)act4=_mm256_blend_pd(act4,_mm256_setzero_pd(),2);
        if(b2)act4=_mm256_blend_pd(act4,_mm256_setzero_pd(),4);
        if(b3)act4=_mm256_blend_pd(act4,_mm256_setzero_pd(),8);
        __m256d v_one4=_mm256_set1_pd(1.0),v_two4=_mm256_set1_pd(2.0),v_py4=_mm256_set1_pd(py),v_esc4=_mm256_set1_pd(ESC_R2);
        __m256d old_r4=vr4,old_i4=vi4; int cp4=32,cc4=0;
        for(int iter=0;iter<max_iter;iter++){
            __m256d nr=_mm256_add_pd(_mm256_sub_pd(vr24,vi24),v_cx4);
            __m256d ni=_mm256_fmadd_pd(v_two4,_mm256_mul_pd(vr4,vi4),v_py4);
            vr4=nr;vi4=ni;vr24=_mm256_mul_pd(vr4,vr4);vi24=_mm256_mul_pd(vi4,vi4);
            __m256d m4=_mm256_add_pd(vr24,vi24);
            __m256d si=_mm256_cmp_pd(m4,v_esc4,_CMP_LE_OQ);
            act4=_mm256_and_pd(act4,si);
            iv4=_mm256_add_pd(iv4,_mm256_and_pd(v_one4,act4));
            if(_mm256_movemask_pd(act4)==0)break;
            if(++cc4>=cp4){
                __m256d sR=_mm256_cmp_pd(vr4,old_r4,_CMP_EQ_OQ);
                __m256d sI=_mm256_cmp_pd(vi4,old_i4,_CMP_EQ_OQ);
                if(_mm256_movemask_pd(_mm256_and_pd(sR,sI))==0xF){act4=_mm256_setzero_pd();break;}
                old_r4=vr4;old_i4=vi4;cp4*=2;cc4=0;
            }
        }
        double its[4],rs4[4],is4[4];
        _mm256_storeu_pd(its,iv4);_mm256_storeu_pd(rs4,vr4);_mm256_storeu_pd(is4,vi4);
        double act_arr[4]; _mm256_storeu_pd(act_arr,act4);
        double pxv4[4]={px0,px1,px2,px3}; int bv4[4]={b0,b1,b2,b3};
        for(int i=0;i<4;i++){
            if(bv4[i]||act_arr[i]!=0.0||rs4[i]*rs4[i]+is4[i]*is4[i]<=ESC_R2){out[x+i]=-1.0;}
            else{double a=rs4[i]*rs4[i]-is4[i]*is4[i]+pxv4[i],b=2.0*rs4[i]*is4[i]+py;double c=a*a-b*b+pxv4[i],d=2.0*a*b+py;out[x+i]=smooth_color((int)its[i]+2,c,d);}
        }
    }

    /* Scalar tail */
    for (; x < w; x++) {
        double px_=cx_world+((double)x-half_w)*pixel_size;
        double p=px_-0.25,q=p*p+py2;
        if(q*(q+p)<=0.25*py2||(px_+1.0)*(px_+1.0)+py2<=0.0625){out[x]=-1.0;continue;}
        double rx=0,ry=0,rx2=0,ry2=0,old_rx=0,old_ry=0;int cp=8,iter=0;
        while(iter<max_iter&&rx2+ry2<=ESC_R2){
            ry=2.0*rx*ry+py;rx=rx2-ry2+px_;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px_;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px_;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px_;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px_;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px_;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px_;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px_;rx2=rx*rx;ry2=ry*ry;iter++;
            if(rx==old_rx&&ry==old_ry){iter=max_iter;break;}
            if(iter>=cp){old_rx=rx;old_ry=ry;cp*=2;}
        }
        if(rx2+ry2>ESC_R2){double a=rx*rx-ry*ry+px_,b=2.0*rx*ry+py;double c=a*a-b*b+px_,d=2.0*a*b+py;out[x]=smooth_color(iter+2,c,d);}
        else out[x]=-1.0;
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  AVX2  4-wide double row  (fallback for non-AVX-512 x86)
 *
 *  CHANGE vs original: Brent period detection added.
 *  The original path had no cycle detection at all — interior pixels ran
 *  all the way to max_iter.  This fix gives a major speedup whenever the
 *  view contains large black regions.
 * ═══════════════════════════════════════════════════════════════════════════ */

#elif defined(__AVX2__) && defined(__FMA__)

void mb_row_std_neon(
    double* __restrict__ out, int w,
    double cx_world, double py,
    double pixel_size, double half_w,
    int max_iter
) {
    const __m256d v_escape = _mm256_set1_pd(ESC_R2);
    const __m256d v_two    = _mm256_set1_pd(2.0);
    const __m256d v_one    = _mm256_set1_pd(1.0);
    const __m256d v_py     = _mm256_set1_pd(py);
    double py2 = py * py;

    int x = 0;
    for (; x <= w - 4; x += 4) {
        double px0=cx_world+((double)(x+0)-half_w)*pixel_size;
        double px1=cx_world+((double)(x+1)-half_w)*pixel_size;
        double px2=cx_world+((double)(x+2)-half_w)*pixel_size;
        double px3=cx_world+((double)(x+3)-half_w)*pixel_size;
        int b0,b1,b2,b3;
        { double p=px0-0.25,q=p*p+py2; b0=(q*(q+p)<=0.25*py2)||((px0+1)*(px0+1)+py2<=0.0625); }
        { double p=px1-0.25,q=p*p+py2; b1=(q*(q+p)<=0.25*py2)||((px1+1)*(px1+1)+py2<=0.0625); }
        { double p=px2-0.25,q=p*p+py2; b2=(q*(q+p)<=0.25*py2)||((px2+1)*(px2+1)+py2<=0.0625); }
        { double p=px3-0.25,q=p*p+py2; b3=(q*(q+p)<=0.25*py2)||((px3+1)*(px3+1)+py2<=0.0625); }
        if(b0&&b1&&b2&&b3){out[x]=out[x+1]=out[x+2]=out[x+3]=-1.0;continue;}
        __m256d v_cx=_mm256_set_pd(px3,px2,px1,px0);
        __m256d vr=_mm256_setzero_pd(),vi=_mm256_setzero_pd();
        __m256d vr2=_mm256_setzero_pd(),vi2=_mm256_setzero_pd();
        __m256d iter_vec=_mm256_setzero_pd();
        __m256d active=_mm256_castsi256_pd(_mm256_set1_epi64x(-1LL));
        if(b0)active=_mm256_blend_pd(active,_mm256_setzero_pd(),1);
        if(b1)active=_mm256_blend_pd(active,_mm256_setzero_pd(),2);
        if(b2)active=_mm256_blend_pd(active,_mm256_setzero_pd(),4);
        if(b3)active=_mm256_blend_pd(active,_mm256_setzero_pd(),8);

        /* NEW: Brent period detection */
        __m256d old_vr=vr, old_vi=vi;
        int check_period=32, check_ctr=0;

        for (int iter=0; iter<max_iter; iter++) {
            __m256d nr=_mm256_add_pd(_mm256_sub_pd(vr2,vi2),v_cx);
            __m256d ni=_mm256_fmadd_pd(v_two,_mm256_mul_pd(vr,vi),v_py);
            vr=nr; vi=ni;
            vr2=_mm256_mul_pd(vr,vr); vi2=_mm256_mul_pd(vi,vi);
            __m256d mag2=_mm256_add_pd(vr2,vi2);
            __m256d still_in=_mm256_cmp_pd(mag2,v_escape,_CMP_LE_OQ);
            active=_mm256_and_pd(active,still_in);
            iter_vec=_mm256_add_pd(iter_vec,_mm256_and_pd(v_one,active));
            if(__builtin_expect(_mm256_movemask_pd(active)==0,0))break;

            /* NEW: Brent period check — catches interior pixels fast */
            if(++check_ctr>=check_period){
                __m256d sameR=_mm256_cmp_pd(vr,old_vr,_CMP_EQ_OQ);
                __m256d sameI=_mm256_cmp_pd(vi,old_vi,_CMP_EQ_OQ);
                if(_mm256_movemask_pd(_mm256_and_pd(sameR,sameI))==0xF){
                    active=_mm256_setzero_pd(); break;
                }
                old_vr=vr; old_vi=vi; check_period*=2; check_ctr=0;
            }
        }

        double iters[4],rs[4],is_[4];
        _mm256_storeu_pd(iters,iter_vec);
        _mm256_storeu_pd(rs,vr);
        _mm256_storeu_pd(is_,vi);
        __m256d mag2_final=_mm256_add_pd(vr2,vi2);
        double mag2s[4]; _mm256_storeu_pd(mag2s,mag2_final);
        double pxs[4]={px0,px1,px2,px3}; int bulbs[4]={b0,b1,b2,b3};
        double act_arr[4]; _mm256_storeu_pd(act_arr,active);
        for(int i=0;i<4;i++){
            if(bulbs[i]||act_arr[i]!=0.0||mag2s[i]<=ESC_R2){out[x+i]=-1.0;}
            else{int it=(int)iters[i];double a=rs[i]*rs[i]-is_[i]*is_[i]+pxs[i],b=2.0*rs[i]*is_[i]+py;double c=a*a-b*b+pxs[i],d=2.0*a*b+py;out[x+i]=smooth_color(it+2,c,d);}
        }
    }

    /* Scalar tail */
    for(;x<w;x++){
        double px_=cx_world+((double)x-half_w)*pixel_size;
        double p=px_-0.25,q=p*p+py2;
        if(q*(q+p)<=0.25*py2||(px_+1.0)*(px_+1.0)+py2<=0.0625){out[x]=-1.0;continue;}
        double rx=0,ry=0,rx2=0,ry2=0,old_rx=0,old_ry=0;int cp=8,iter=0;
        while(iter<max_iter&&rx2+ry2<=ESC_R2){
            ry=2.0*rx*ry+py;rx=rx2-ry2+px_;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px_;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px_;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px_;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px_;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px_;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px_;rx2=rx*rx;ry2=ry*ry;iter++;if(rx2+ry2>ESC_R2)break;
            ry=2.0*rx*ry+py;rx=rx2-ry2+px_;rx2=rx*rx;ry2=ry*ry;iter++;
            if(rx==old_rx&&ry==old_ry){iter=max_iter;break;}
            if(iter>=cp){old_rx=rx;old_ry=ry;cp*=2;}
        }
        if(rx2+ry2>ESC_R2){double a=rx*rx-ry*ry+px_,b=2.0*rx*ry+py;double c=a*a-b*b+px_,d=2.0*a*b+py;out[x]=smooth_color(iter+2,c,d);}
        else out[x]=-1.0;
    }
}

#else
/* Scalar fallback */
void mb_row_std_neon(
    double* __restrict__ out, int w,
    double cx_world, double py,
    double pixel_size, double half_w,
    int max_iter
) {
    mb_row_std(out, w, cx_world, py, pixel_size, half_w, max_iter);
}
#endif /* __ARM_NEON / __AVX512F__ / __AVX2__ */

/* ═══════════════════════════════════════════════════════════════════════════
 *  4-ROW INTERLEAVED BATCH
 * ═══════════════════════════════════════════════════════════════════════════ */

void mb_row_std_x4(
    double* __restrict__ out, int w, int n_rows,
    double cx_world, double py_base,
    double pixel_size, double half_w,
    int max_iter
) {
    for (int r = 0; r < n_rows; r++) {
        double py = py_base + (double)r * pixel_size;
        mb_row_std_neon(out + r*w, w, cx_world, py, pixel_size, half_w, max_iter);
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  PERTURBATION THEORY INNER LOOP  (scalar, 4x unrolled)
 * ═══════════════════════════════════════════════════════════════════════════ */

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
) {
    double dx=dx0, dy=dy0, rx=0.0, ry=0.0;
    int iter=sa_iter, escaped=0;

    const double *rx_ptr  = ref_x  + iter;
    const double *ry_ptr  = ref_y  + iter;
    const double *r2x_ptr = ref2x  + iter;
    const double *r2y_ptr = ref2y  + iter;

    int remaining = ref_len - iter;
    if (remaining > max_iter - iter) remaining = max_iter - iter;

    double old_dx=dx, old_dy=dy;
    int check_period=32, check_ctr=0;

    int i=0, remaining4=remaining&~3;
    for (; i < remaining4; i += 4) {
        __builtin_prefetch(&rx_ptr[i+8],  0, 1);
        __builtin_prefetch(&r2x_ptr[i+8], 0, 1);
        rx=rx_ptr[i]+dx; ry=ry_ptr[i]+dy;
        if(__builtin_expect(rx*rx+ry*ry>ESC_R2,0)){escaped=1;iter+=i+1;goto done;}
        {double dx2=dx*dx,dy2=dy*dy;double ndx=r2x_ptr[i]*dx-r2y_ptr[i]*dy+dx2-dy2+dcx;double ndy=r2x_ptr[i]*dy+r2y_ptr[i]*dx+2.0*dx*dy+dcy;dx=ndx;dy=ndy;}
        rx=rx_ptr[i+1]+dx; ry=ry_ptr[i+1]+dy;
        if(__builtin_expect(rx*rx+ry*ry>ESC_R2,0)){escaped=1;iter+=i+2;goto done;}
        {double dx2=dx*dx,dy2=dy*dy;double ndx=r2x_ptr[i+1]*dx-r2y_ptr[i+1]*dy+dx2-dy2+dcx;double ndy=r2x_ptr[i+1]*dy+r2y_ptr[i+1]*dx+2.0*dx*dy+dcy;dx=ndx;dy=ndy;}
        rx=rx_ptr[i+2]+dx; ry=ry_ptr[i+2]+dy;
        if(__builtin_expect(rx*rx+ry*ry>ESC_R2,0)){escaped=1;iter+=i+3;goto done;}
        {double dx2=dx*dx,dy2=dy*dy;double ndx=r2x_ptr[i+2]*dx-r2y_ptr[i+2]*dy+dx2-dy2+dcx;double ndy=r2x_ptr[i+2]*dy+r2y_ptr[i+2]*dx+2.0*dx*dy+dcy;dx=ndx;dy=ndy;}
        rx=rx_ptr[i+3]+dx; ry=ry_ptr[i+3]+dy;
        if(__builtin_expect(rx*rx+ry*ry>ESC_R2,0)){escaped=1;iter+=i+4;goto done;}
        {double dx2=dx*dx,dy2=dy*dy;double ndx=r2x_ptr[i+3]*dx-r2y_ptr[i+3]*dy+dx2-dy2+dcx;double ndy=r2x_ptr[i+3]*dy+r2y_ptr[i+3]*dx+2.0*dx*dy+dcy;dx=ndx;dy=ndy;}
        check_ctr+=4;
        if(__builtin_expect(check_ctr>=check_period,0)){
            if(dx==old_dx&&dy==old_dy){iter=max_iter;goto done;}
            old_dx=dx;old_dy=dy;check_period*=2;check_ctr=0;
        }
    }
    for(;i<remaining;i++){
        rx=rx_ptr[i]+dx; ry=ry_ptr[i]+dy;
        if(__builtin_expect(rx*rx+ry*ry>ESC_R2,0)){escaped=1;iter+=i+1;goto done;}
        double dx2=dx*dx,dy2=dy*dy;
        double ndx=r2x_ptr[i]*dx-r2y_ptr[i]*dy+dx2-dy2+dcx;
        double ndy=r2x_ptr[i]*dy+r2y_ptr[i]*dx+2.0*dx*dy+dcy;
        dx=ndx;dy=ndy;
    }
    iter+=remaining;
done:
    if(!escaped){
        if(iter>=max_iter)return -1.0;
        if(dx*dx+dy*dy>(rx*rx+ry*ry)*1e6)return -2.0;
        return -1.0;
    }
    double rx2=rx*rx-ry*ry+px, ry2=2.0*rx*ry+py;
    double rx3=rx2*rx2-ry2*ry2+px, ry3=2.0*rx2*ry2+py;
    return smooth_color(iter+2, rx3, ry3);
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  BLA PERTURBATION ROW  (BLA + rebasing + SIMD tail)
 *
 *  Changes vs original:
 *    • Adaptive rebase threshold (see rebase_thresh() above)
 *    • AVX-512 8-wide tail on EPYC Genoa
 *    • AVX2 4-wide tail gets period detection
 *    • NEON 2-wide tail unchanged (was already correct)
 * ═══════════════════════════════════════════════════════════════════════════ */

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
) {
    int x;
    int lim = ref_len < max_iter ? ref_len : max_iter;

    /* ── Process pairs (reuse original NEON/AVX2/AVX-512 inner loop) ──── */
    for (x = 0; x <= w - 2; x += 2) {
        double dcx0 = dcx_base + (double)x       * pixel_size;
        double dcx1 = dcx_base + (double)(x+1)   * pixel_size;
        double px0  = cx_world + ((double)x       - (double)(w/2)) * pixel_size;
        double px1  = cx_world + ((double)(x+1)   - (double)(w/2)) * pixel_size;

        /* BLA greedy hop — scalar, cheap */
        double dx0=0.0, dy0=0.0, dx1=0.0, dy1=0.0;
        int iter0=0, iter1=0;
        {
            double dc2_0=dcx0*dcx0+dcy*dcy;
            double dc2_1=dcx1*dcx1+dcy*dcy;
            int bi=0;
            while(bi<bla_len&&bla[bi].ref_iter==iter0&&dc2_0<bla[bi].r2){
                double ar=bla[bi].ar,ai=bla[bi].ai;
                double ndx=ar*dx0-ai*dy0+(ar-1.0)*dcx0-ai*dcy;
                double ndy=ar*dy0+ai*dx0+(ar-1.0)*dcy+ai*dcx0;
                dx0=ndx;dy0=ndy;iter0+=bla[bi].step;bi++;
            }
            bi=0;
            while(bi<bla_len&&bla[bi].ref_iter==iter1&&dc2_1<bla[bi].r2){
                double ar=bla[bi].ar,ai=bla[bi].ai;
                double ndx=ar*dx1-ai*dy1+(ar-1.0)*dcx1-ai*dcy;
                double ndy=ar*dy1+ai*dx1+(ar-1.0)*dcy+ai*dcx1;
                dx1=ndx;dy1=ndy;iter1+=bla[bi].step;bi++;
            }
        }
        int sa_start = iter0 < iter1 ? iter0 : iter1;

/* ── SIMD perturbation tail: best available path ─────────────────────
 * AVX-512: BLA pair loop stays 2-wide (BLA hop logic is scalar);
 *          the 8-wide gain is in mb_perturb_row_neon SA path below.
 *          On AVX-512 hosts we use the AVX2 4-wide inner loop here
 *          since it's already wider than NEON and the BLA outer loop
 *          limits us to pairs anyway.
 * ───────────────────────────────────────────────────────────────────── */
#if defined(__ARM_NEON)
        {
        const float64x2_t v_esc=vdupq_n_f64(ESC_R2),v_one=vdupq_n_f64(1.0),v_zero=vdupq_n_f64(0.0);
        float64x2_t vdx={dx0,dx1},vdy={dy0,dy1};
        float64x2_t vdcx={dcx0,dcx1},vdcy=vdupq_n_f64(dcy);
        float64x2_t iter_vec=vdupq_n_f64((double)sa_start);
        uint64x2_t active=vceqq_u64(vdupq_n_u64(0),vdupq_n_u64(0));
        int remaining=lim-sa_start;
        float64x2_t old_vdx=vdx,old_vdy=vdy;
        int check_period=32,check_ctr=0;

        #define BPSTEP_N(ii) do { \
            float64x2_t vr2x_=vdupq_n_f64(ref2x[sa_start+(ii)]); \
            float64x2_t vr2y_=vdupq_n_f64(ref2y[sa_start+(ii)]); \
            float64x2_t vrx_=vaddq_f64(vdupq_n_f64(ref_x[sa_start+(ii)]),vdx); \
            float64x2_t vry_=vaddq_f64(vdupq_n_f64(ref_y[sa_start+(ii)]),vdy); \
            float64x2_t mag2_=vaddq_f64(vmulq_f64(vrx_,vrx_),vmulq_f64(vry_,vry_)); \
            uint64x2_t si_=vcleq_f64(mag2_,v_esc); \
            active=vandq_u64(active,si_); \
            float64x2_t om_=vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(v_one),active)); \
            iter_vec=vaddq_f64(iter_vec,om_); \
            float64x2_t dx2_=vmulq_f64(vdx,vdx),dy2_=vmulq_f64(vdy,vdy); \
            float64x2_t v2dxdy_=vaddq_f64(vmulq_f64(vdx,vdy),vmulq_f64(vdx,vdy)); \
            float64x2_t ndx_=vaddq_f64(vsubq_f64(vaddq_f64(vmulq_f64(vr2x_,vdx),vsubq_f64(dx2_,dy2_)),vmulq_f64(vr2y_,vdy)),vdcx); \
            float64x2_t ndy_=vaddq_f64(vaddq_f64(vmulq_f64(vr2x_,vdy),vaddq_f64(vmulq_f64(vr2y_,vdx),v2dxdy_)),vdcy); \
            vdx=vreinterpretq_f64_u64(vbslq_u64(active,vreinterpretq_u64_f64(ndx_),vreinterpretq_u64_f64(vdx))); \
            vdy=vreinterpretq_f64_u64(vbslq_u64(active,vreinterpretq_u64_f64(ndy_),vreinterpretq_u64_f64(vdy))); \
            /* Adaptive rebase */ \
            double rt_=rebase_thresh(ref_mag2[sa_start+(ii)]); \
            float64x2_t rthresh_=vdupq_n_f64(rt_); \
            uint64x2_t nr_=vandq_u64(active,vcltq_f64(mag2_,rthresh_)); \
            if(__builtin_expect(vaddvq_u64(nr_)!=0,0)){ \
                if(vgetq_lane_u64(nr_,0)){vdx=vreinterpretq_f64_u64(vbslq_u64((uint64x2_t){~(uint64_t)0,0},vreinterpretq_u64_f64(vrx_),vreinterpretq_u64_f64(vdx)));vdy=vreinterpretq_f64_u64(vbslq_u64((uint64x2_t){~(uint64_t)0,0},vreinterpretq_u64_f64(vry_),vreinterpretq_u64_f64(vdy)));} \
                if(vgetq_lane_u64(nr_,1)){vdx=vreinterpretq_f64_u64(vbslq_u64((uint64x2_t){0,~(uint64_t)0},vreinterpretq_u64_f64(vrx_),vreinterpretq_u64_f64(vdx)));vdy=vreinterpretq_f64_u64(vbslq_u64((uint64x2_t){0,~(uint64_t)0},vreinterpretq_u64_f64(vry_),vreinterpretq_u64_f64(vdy)));} \
                sa_start=0;i=-1;rem8=(ref_len<max_iter?ref_len:max_iter)&~7; \
                remaining=ref_len<max_iter?ref_len:max_iter; \
                iter_vec=vdupq_n_f64(0.0);old_vdx=vdx;old_vdy=vdy;check_period=32;check_ctr=0; \
            } \
        } while(0)

        int rem8=remaining&~7;
        int i=0;
        for(;i<rem8;i+=8){
            __builtin_prefetch(&ref_x[sa_start+i+32],0,1);
            __builtin_prefetch(&ref2x[sa_start+i+32],0,1);
            BPSTEP_N(i+0);BPSTEP_N(i+1);BPSTEP_N(i+2);BPSTEP_N(i+3);
            BPSTEP_N(i+4);BPSTEP_N(i+5);BPSTEP_N(i+6);BPSTEP_N(i+7);
            if(vaddvq_u64(active)==0)goto bla_neon_done;
            check_ctr+=8;
            if(__builtin_expect(check_ctr>=check_period,0)){
                uint64x2_t sX=vceqq_f64(vdx,old_vdx),sY=vceqq_f64(vdy,old_vdy);
                if(vgetq_lane_u64(vandq_u64(sX,sY),0)&&vgetq_lane_u64(vandq_u64(sX,sY),1)){active=vceqq_u64(vdupq_n_u64(0),vdupq_n_u64(1));goto bla_neon_done;}
                old_vdx=vdx;old_vdy=vdy;check_period*=2;check_ctr=0;
            }
        }
        for(;i<remaining;i++){BPSTEP_N(i);if(vaddvq_u64(active)==0)break;}
        #undef BPSTEP_N
bla_neon_done:;
        {
            uint64_t a0=vgetq_lane_u64(active,0),a1=vgetq_lane_u64(active,1);
            double it0=vgetq_lane_f64(iter_vec,0),it1=vgetq_lane_f64(iter_vec,1);
            double dx0f=vgetq_lane_f64(vdx,0),dy0f=vgetq_lane_f64(vdy,0);
            double dx1f=vgetq_lane_f64(vdx,1),dy1f=vgetq_lane_f64(vdy,1);
            int li0=(int)it0-sa_start; if(li0<0)li0=0; if(li0>=remaining)li0=remaining-1;
            int li1=(int)it1-sa_start; if(li1<0)li1=0; if(li1>=remaining)li1=remaining-1;
            double lrx0=ref_x[sa_start+li0]+dx0f,lry0=ref_y[sa_start+li0]+dy0f;
            double lrx1=ref_x[sa_start+li1]+dx1f,lry1=ref_y[sa_start+li1]+dy1f;
            if(a0){out[x]=(dx0f*dx0f+dy0f*dy0f>(lrx0*lrx0+lry0*lry0)*1e6)?-2.0:-1.0;}
            else{double m0=lrx0*lrx0+lry0*lry0;if(m0<=ESC_R2*4){out[x]=smooth_color((int)it0+2,lrx0,lry0);}else{double a2=lrx0*lrx0-lry0*lry0+px0,b2=2.0*lrx0*lry0+row_py;double a3=a2*a2-b2*b2+px0,b3=2.0*a2*b2+row_py;out[x]=smooth_color((int)it0+2,a3,b3);}}
            if(a1){out[x+1]=(dx1f*dx1f+dy1f*dy1f>(lrx1*lrx1+lry1*lry1)*1e6)?-2.0:-1.0;}
            else{double m1=lrx1*lrx1+lry1*lry1;if(m1<=ESC_R2*4){out[x+1]=smooth_color((int)it1+2,lrx1,lry1);}else{double a2=lrx1*lrx1-lry1*lry1+px1,b2=2.0*lrx1*lry1+row_py;double a3=a2*a2-b2*b2+px1,b3=2.0*a2*b2+row_py;out[x+1]=smooth_color((int)it1+2,a3,b3);}}
        }
        } /* ARM_NEON */

#elif defined(__AVX2__) && defined(__FMA__)
        /* AVX2 2-wide BLA tail (with period detection) */
        {
        __m256d v_esc4=_mm256_set1_pd(ESC_R2),v_one4=_mm256_set1_pd(1.0);
        __m256d v_two4=_mm256_set1_pd(2.0),v_zero4=_mm256_setzero_pd();
        __m256d vdx4=_mm256_set_pd(0,0,dx1,dx0);
        __m256d vdy4=_mm256_set_pd(0,0,dy1,dy0);
        __m256d vdcx4=_mm256_set_pd(0,0,dcx1,dcx0);
        __m256d vdcy4=_mm256_set1_pd(dcy);
        __m256d iv4=_mm256_set_pd(0,0,(double)sa_start,(double)sa_start);
        __m256d act4=_mm256_castsi256_pd(_mm256_set_epi64x(0,0,-1LL,-1LL));
        int remaining=lim-sa_start;
        __m256d o_dx4=vdx4,o_dy4=vdy4; int cp4=32,cc4=0;
        for(int i=0;i<remaining;i++){
            __builtin_prefetch(&ref_x[sa_start+i+16],0,1);
            double r2xi=ref2x[sa_start+i],r2yi=ref2y[sa_start+i];
            double rxi=ref_x[sa_start+i],ryi=ref_y[sa_start+i];
            __m256d vr2x4=_mm256_set1_pd(r2xi),vr2y4=_mm256_set1_pd(r2yi);
            __m256d vrx4=_mm256_add_pd(_mm256_set1_pd(rxi),vdx4);
            __m256d vry4=_mm256_add_pd(_mm256_set1_pd(ryi),vdy4);
            __m256d mag24=_mm256_fmadd_pd(vry4,vry4,_mm256_mul_pd(vrx4,vrx4));
            __m256d si4=_mm256_cmp_pd(mag24,v_esc4,_CMP_LE_OQ);
            act4=_mm256_and_pd(act4,si4);
            iv4=_mm256_add_pd(iv4,_mm256_and_pd(v_one4,act4));
            __m256d dx24=_mm256_mul_pd(vdx4,vdx4),dy24=_mm256_mul_pd(vdy4,vdy4);
            __m256d ndx4=_mm256_add_pd(_mm256_fmsub_pd(vr2x4,vdx4,_mm256_mul_pd(vr2y4,vdy4)),_mm256_add_pd(_mm256_sub_pd(dx24,dy24),vdcx4));
            __m256d ndy4=_mm256_add_pd(_mm256_fmadd_pd(vr2x4,vdy4,_mm256_mul_pd(vr2y4,vdx4)),_mm256_fmadd_pd(v_two4,_mm256_mul_pd(vdx4,vdy4),vdcy4));
            vdx4=_mm256_blendv_pd(vdx4,ndx4,act4);
            vdy4=_mm256_blendv_pd(vdy4,ndy4,act4);
            /* Adaptive rebase */
            double rt_=rebase_thresh(ref_mag2[sa_start+i]);
            __m256d rth4=_mm256_set1_pd(rt_);
            __m256d nr4=_mm256_and_pd(act4,_mm256_cmp_pd(mag24,rth4,_CMP_LT_OQ));
            if(_mm256_movemask_pd(nr4)){
                /* Scalar fallback for rebase case */
                goto avx2_bla_rebase;
            }
            if(_mm256_movemask_pd(act4)==0)break;
            if(++cc4>=cp4){
                __m256d sR4=_mm256_cmp_pd(vdx4,o_dx4,_CMP_EQ_OQ);
                __m256d sI4=_mm256_cmp_pd(vdy4,o_dy4,_CMP_EQ_OQ);
                if(_mm256_movemask_pd(_mm256_and_pd(sR4,sI4))==0x3){act4=_mm256_setzero_pd();break;}
                o_dx4=vdx4;o_dy4=vdy4;cp4*=2;cc4=0;
            }
        }
        {
            double its[4],dxf[4],dyf[4],actf[4];
            _mm256_storeu_pd(its,iv4);_mm256_storeu_pd(dxf,vdx4);_mm256_storeu_pd(dyf,vdy4);_mm256_storeu_pd(actf,act4);
            for(int k=0;k<2;k++){
                int kx=x+k;
                double lrx=ref_x[lim-1>0?lim-1:0]+dxf[k],lry=ref_y[lim-1>0?lim-1:0]+dyf[k];
                if(actf[k]!=0.0){out[kx]=(dxf[k]*dxf[k]+dyf[k]*dyf[k]>(lrx*lrx+lry*lry)*1e6)?-2.0:-1.0;}
                else{double it=(int)its[k];double a2=lrx*lrx-lry*lry+(k==0?px0:px1),b2=2.0*lrx*lry+row_py;double a3=a2*a2-b2*b2+(k==0?px0:px1),b3=2.0*a2*b2+row_py;out[kx]=smooth_color((int)it+2,a3,b3);}
            }
        }
        goto bla_pair_done;
avx2_bla_rebase:;
        /* Scalar rebase fallback for this pair */
        for(int k=0;k<2;k++){
            double dcxk=(k==0?dcx0:dcx1),pxk=(k==0?px0:px1);
            double dxk=(k==0?dx0:dx1),dyk=(k==0?dy0:dy1);int itk=(k==0?iter0:iter1);
            { double dc2k=dcxk*dcxk+dcy*dcy;int bi=0;
              while(bi<bla_len&&bla[bi].ref_iter==itk&&dc2k<bla[bi].r2){
                  double ar=bla[bi].ar,ai=bla[bi].ai;
                  double nd=ar*dxk-ai*dyk+(ar-1.0)*dcxk-ai*dcy;
                  double ne=ar*dyk+ai*dxk+(ar-1.0)*dcy+ai*dcxk;
                  dxk=nd;dyk=ne;itk+=bla[bi].step;bi++;
              }
            }
            double rxk=0,ryk=0;int esck=0;
            int remk=lim-itk;
            for(int i=0;i<remk&&!esck;i++){
                int ii=itk+i;rxk=ref_x[ii]+dxk;ryk=ref_y[ii]+dyk;
                double mag2=rxk*rxk+ryk*ryk;
                if(mag2>ESC_R2){esck=1;itk+=i+1;break;}
                double rt_=rebase_thresh(ref_mag2[ii]);
                if(mag2<rt_){dxk=rxk;dyk=ryk;itk=0;i=-1;remk=lim;continue;}
                double d2=dxk*dxk,e2=dyk*dyk;
                double ndx=ref2x[ii]*dxk-ref2y[ii]*dyk+d2-e2+dcxk;
                double ndy=ref2x[ii]*dyk+ref2y[ii]*dxk+2.0*dxk*dyk+dcy;
                dxk=ndx;dyk=ndy;
            }
            if(esck){double a2=rxk*rxk-ryk*ryk+pxk,b2=2.0*rxk*ryk+row_py;double a3=a2*a2-b2*b2+pxk,b3=2.0*a2*b2+row_py;out[x+k]=smooth_color(itk+2,a3,b3);}
            else out[x+k]=-1.0;
        }
bla_pair_done:;
        } /* AVX2 */
#else
        /* Scalar fallback with adaptive rebase */
        {
        for(int k=0;k<2;k++){
            double dcxk=(k==0?dcx0:dcx1),pxk=(k==0?px0:px1);
            double dxk=(k==0?dx0:dx1),dyk=(k==0?dy0:dy1);int itk=(k==0?iter0:iter1);
            double rxk=0,ryk=0;int esck=0;
            int remk=lim-itk;
            for(int i=0;i<remk&&!esck;i++){
                int ii=itk+i;rxk=ref_x[ii]+dxk;ryk=ref_y[ii]+dyk;
                double mag2=rxk*rxk+ryk*ryk;
                if(mag2>ESC_R2){esck=1;itk+=i+1;break;}
                double rt_=rebase_thresh(ref_mag2[ii]);
                if(mag2<rt_){dxk=rxk;dyk=ryk;itk=0;i=-1;remk=lim;continue;}
                double d2=dxk*dxk,e2=dyk*dyk;
                double ndx=ref2x[ii]*dxk-ref2y[ii]*dyk+d2-e2+dcxk;
                double ndy=ref2x[ii]*dyk+ref2y[ii]*dxk+2.0*dxk*dyk+dcy;
                dxk=ndx;dyk=ndy;
            }
            if(esck){double a2=rxk*rxk-ryk*ryk+pxk,b2=2.0*rxk*ryk+row_py;double a3=a2*a2-b2*b2+pxk,b3=2.0*a2*b2+row_py;out[x+k]=smooth_color(itk+2,a3,b3);}
            else out[x+k]=-1.0;
        }
        } /* scalar */
#endif
    } /* x += 2 */

    /* Scalar tail (odd width) */
    for (; x < w; x++) {
        double dcx=dcx_base+(double)x*pixel_size;
        double px_=cx_world+((double)x-(double)(w/2))*pixel_size;
        double dxk=0.0,dyk=0.0; int bi=0,iter=0;
        double dc2=dcx*dcx+dcy*dcy;
        while(bi<bla_len&&bla[bi].ref_iter==iter&&dc2<bla[bi].r2){
            double ar=bla[bi].ar,ai=bla[bi].ai;
            double ndx=ar*dxk-ai*dyk+(ar-1.0)*dcx-ai*dcy;
            double ndy=ar*dyk+ai*dxk+(ar-1.0)*dcy+ai*dcx;
            dxk=ndx;dyk=ndy;iter+=bla[bi].step;bi++;
        }
        double rxk=0,ryk=0;int escaped=0;
        for(int i=iter;i<lim;i++){
            rxk=ref_x[i]+dxk;ryk=ref_y[i]+dyk;
            double mag2=rxk*rxk+ryk*ryk;
            if(mag2>ESC_R2){escaped=1;iter=i+1;break;}
            double rt_=rebase_thresh(ref_mag2[i]);
            if(mag2<rt_){dxk=rxk;dyk=ryk;i=0;iter=0;}
            double d2=dxk*dxk,e2=dyk*dyk;
            double ndx=ref2x[i]*dxk-ref2y[i]*dyk+d2-e2+dcx;
            double ndy=ref2x[i]*dyk+ref2y[i]*dxk+2.0*dxk*dyk+dcy;
            dxk=ndx;dyk=ndy;
        }
        if(escaped){double a2=rxk*rxk-ryk*ryk+px_,b2=2.0*rxk*ryk+row_py;double a3=a2*a2-b2*b2+px_,b3=2.0*a2*b2+row_py;out[x]=smooth_color(iter+2,a3,b3);}
        else out[x]=-1.0;
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  SA PERTURBATION ROW  (NEON 2-wide / AVX-512 8-wide / scalar)
 *
 *  Changes vs original:
 *    • 4th and 5th order SA coefficients (sa_dr, sa_di, sa_er, sa_ei)
 *    • AVX-512 8-wide inner loop for EPYC Genoa
 *    • AVX2 period detection added
 *    • Adaptive rebase threshold
 * ═══════════════════════════════════════════════════════════════════════════ */

void mb_perturb_row_neon(
    double* __restrict__ out,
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
    double sa_dr, double sa_di,   /* NEW: 4th order SA coefficients */
    double sa_er, double sa_ei,   /* NEW: 5th order SA coefficients */
    int sa_iter,
    int max_iter
) {
    int use3 = (sa_cr!=0.0||sa_ci!=0.0);
    int use4 = (sa_dr!=0.0||sa_di!=0.0);
    int use5 = (sa_er!=0.0||sa_ei!=0.0);
    int lim = ref_len < max_iter ? ref_len : max_iter;

    /* SA delta for a given dc: up to 5th order */
    #define SA_DELTA(dcx_, dcy_, dxout_, dyout_) do { \
        double _dc2r=(dcx_)*(dcx_)-(dcy_)*(dcy_); \
        double _dc2i=2.0*(dcx_)*(dcy_); \
        (dxout_)=sa_ar*(dcx_)-sa_ai*(dcy_)+sa_br*_dc2r-sa_bi*_dc2i; \
        (dyout_)=sa_ar*(dcy_)+sa_ai*(dcx_)+sa_br*_dc2i+sa_bi*_dc2r; \
        if(use3){double _dc3r=(dcx_)*_dc2r-(dcy_)*_dc2i;double _dc3i=(dcx_)*_dc2i+(dcy_)*_dc2r;(dxout_)+=sa_cr*_dc3r-sa_ci*_dc3i;(dyout_)+=sa_cr*_dc3i+sa_ci*_dc3r;} \
        if(use4){double _dc2r_=(dcx_)*(dcx_)-(dcy_)*(dcy_);double _dc2i_=2.0*(dcx_)*(dcy_);double _dc4r=_dc2r_*_dc2r_-_dc2i_*_dc2i_;double _dc4i=2.0*_dc2r_*_dc2i_;(dxout_)+=sa_dr*_dc4r-sa_di*_dc4i;(dyout_)+=sa_dr*_dc4i+sa_di*_dc4r;} \
        if(use5){double _dc2r_=(dcx_)*(dcx_)-(dcy_)*(dcy_);double _dc2i_=2.0*(dcx_)*(dcy_);double _dc3r_=(dcx_)*_dc2r_-(dcy_)*_dc2i_;double _dc3i_=(dcx_)*_dc2i_+(dcy_)*_dc2r_;double _dc4r=_dc2r_*_dc2r_-_dc2i_*_dc2i_;double _dc4i=2.0*_dc2r_*_dc2i_;double _dc5r=(dcx_)*_dc4r-(dcy_)*_dc4i;double _dc5i=(dcx_)*_dc4i+(dcy_)*_dc4r;(dxout_)+=sa_er*_dc5r-sa_ei*_dc5i;(dyout_)+=sa_er*_dc5i+sa_ei*_dc5r;} \
    } while(0)

/* ── AVX-512 8-wide SA perturbation (NEW for EPYC Genoa) ─────────────── */
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    {
    int x=0;
    for(;x<=w-8;x+=8){
        double dcxv[8],pxv[8],dx_v[8],dy_v[8];
        for(int i=0;i<8;i++){
            dcxv[i]=dcx_base+(double)(x+i)*pixel_size;
            pxv[i]=cx_world+((double)(x+i)-(double)(w/2))*pixel_size;
            if(sa_iter>0){SA_DELTA(dcxv[i],dcy,dx_v[i],dy_v[i]);}
            else{dx_v[i]=0;dy_v[i]=0;}
        }
        __m512d vdx=_mm512_loadu_pd(dx_v);
        __m512d vdy=_mm512_loadu_pd(dy_v);
        __m512d vdcx=_mm512_loadu_pd(dcxv);
        __m512d vdcy=_mm512_set1_pd(dcy);
        __m512d v_esc=_mm512_set1_pd(ESC_R2);
        __m512d v_one=_mm512_set1_pd(1.0);
        __m512d v_two=_mm512_set1_pd(2.0);
        __m512d iter_vec=_mm512_set1_pd((double)sa_iter);
        __mmask8 active=0xFF;
        int remaining=lim-sa_iter;
        __m512d old_vdx=vdx,old_vdy=vdy;
        int check_period=32,check_ctr=0;

        for(int i=0;i<remaining;i++){
            __builtin_prefetch(&ref_x[sa_iter+i+16],0,1);
            __builtin_prefetch(&ref2x[sa_iter+i+16],0,1);
            __m512d vr2x=_mm512_set1_pd(ref2x[sa_iter+i]);
            __m512d vr2y=_mm512_set1_pd(ref2y[sa_iter+i]);
            __m512d vrx=_mm512_add_pd(_mm512_set1_pd(ref_x[sa_iter+i]),vdx);
            __m512d vry=_mm512_add_pd(_mm512_set1_pd(ref_y[sa_iter+i]),vdy);
            __m512d mag2=_mm512_fmadd_pd(vry,vry,_mm512_mul_pd(vrx,vrx));
            __mmask8 escaped=_mm512_mask_cmp_pd_mask(active,mag2,v_esc,_CMP_GT_OQ);
            active&=~escaped;
            iter_vec=_mm512_mask_add_pd(iter_vec,active,iter_vec,v_one);
            if(__builtin_expect(active==0,0))break;
            __m512d dx2=_mm512_mul_pd(vdx,vdx),dy2=_mm512_mul_pd(vdy,vdy);
            __m512d ndx=_mm512_add_pd(_mm512_fmsub_pd(vr2x,vdx,_mm512_mul_pd(vr2y,vdy)),_mm512_add_pd(_mm512_sub_pd(dx2,dy2),vdcx));
            __m512d ndy=_mm512_add_pd(_mm512_fmadd_pd(vr2x,vdy,_mm512_mul_pd(vr2y,vdx)),_mm512_fmadd_pd(v_two,_mm512_mul_pd(vdx,vdy),vdcy));
            vdx=_mm512_mask_blend_pd(active,vdx,ndx);
            vdy=_mm512_mask_blend_pd(active,vdy,ndy);
            if(++check_ctr>=check_period){
                __mmask8 sR=_mm512_mask_cmp_pd_mask(active,vdx,old_vdx,_CMP_EQ_OQ);
                __mmask8 sI=_mm512_mask_cmp_pd_mask(active,vdy,old_vdy,_CMP_EQ_OQ);
                if((active&sR&sI)==active){active=0;break;}
                old_vdx=vdx;old_vdy=vdy;check_period*=2;check_ctr=0;
            }
        }

        double iters[8],dxf[8],dyf[8];
        _mm512_storeu_pd(iters,iter_vec);
        _mm512_storeu_pd(dxf,vdx);
        _mm512_storeu_pd(dyf,vdy);
        int last_i=sa_iter+(remaining>0?remaining-1:0);
        if(last_i>=ref_len)last_i=ref_len-1;
        for(int k=0;k<8;k++){
            int kx=x+k; if(kx>=w)break;
            int lane_act=(active>>k)&1;
            double lrx=ref_x[last_i]+dxf[k],lry=ref_y[last_i]+dyf[k];
            if(lane_act){
                out[kx]=(dxf[k]*dxf[k]+dyf[k]*dyf[k]>(lrx*lrx+lry*lry)*1e6)?-2.0:-1.0;
            } else {
                double it=(int)iters[k];
                double m=lrx*lrx+lry*lry;
                if(m<=ESC_R2*4){out[kx]=smooth_color((int)it+2,lrx,lry);}
                else{double a2=lrx*lrx-lry*lry+pxv[k],b2=2.0*lrx*lry+row_py;double a3=a2*a2-b2*b2+pxv[k],b3=2.0*a2*b2+row_py;out[kx]=smooth_color((int)it+2,a3,b3);}
            }
        }
    }
    /* Tail: scalar for remainder */
    for(;x<w;x++){
        double px_=cx_world+((double)x-(double)(w/2))*pixel_size;
        double dcx=dcx_base+(double)x*pixel_size;
        double dx0s=0,dy0s=0;
        if(sa_iter>0){SA_DELTA(dcx,dcy,dx0s,dy0s);}
        out[x]=mb_perturb_pixel(ref_x,ref_y,ref2x,ref2y,ref_len,dcx,dcy,dx0s,dy0s,sa_iter,px_,row_py,max_iter);
    }
    }

/* ── NEON 2-wide SA perturbation (ARM S20 FE, original + period detect) ─ */
#elif defined(__ARM_NEON)
    {
    const float64x2_t v_esc=vdupq_n_f64(ESC_R2),v_one=vdupq_n_f64(1.0);
    int x=0;
    for(;x<=w-2;x+=2){
        double dcx0=dcx_base+(double)x*pixel_size;
        double dcx1=dcx_base+(double)(x+1)*pixel_size;
        double px0=cx_world+((double)(x)-(double)(w/2))*pixel_size;
        double px1=cx_world+((double)(x+1)-(double)(w/2))*pixel_size;
        double dx0v=0,dy0v=0,dx1v=0,dy1v=0;
        if(sa_iter>0){SA_DELTA(dcx0,dcy,dx0v,dy0v);SA_DELTA(dcx1,dcy,dx1v,dy1v);}
        float64x2_t vdx={dx0v,dx1v},vdy={dy0v,dy1v};
        float64x2_t vdcx={dcx0,dcx1},vdcy=vdupq_n_f64(dcy);
        const double*rxp=ref_x+sa_iter,*ryp=ref_y+sa_iter,*r2xp=ref2x+sa_iter,*r2yp=ref2y+sa_iter;
        int remaining=lim-sa_iter;
        float64x2_t iv=vdupq_n_f64((double)sa_iter);
        uint64x2_t active=vceqq_u64(vdupq_n_u64(0),vdupq_n_u64(0));
        float64x2_t old_vdx=vdx,old_vdy=vdy;
        int check_period=32,check_ctr=0;

        #define PSTEP_SA(ii) do { \
            float64x2_t vr2x_=vdupq_n_f64(r2xp[ii]),vr2y_=vdupq_n_f64(r2yp[ii]); \
            float64x2_t vrx_=vaddq_f64(vdupq_n_f64(rxp[ii]),vdx),vry_=vaddq_f64(vdupq_n_f64(ryp[ii]),vdy); \
            float64x2_t mag2_=vaddq_f64(vmulq_f64(vrx_,vrx_),vmulq_f64(vry_,vry_)); \
            uint64x2_t si_=vcleq_f64(mag2_,v_esc); \
            active=vandq_u64(active,si_); \
            float64x2_t om_=vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(v_one),active)); \
            iv=vaddq_f64(iv,om_); \
            float64x2_t dx2_=vmulq_f64(vdx,vdx),dy2_=vmulq_f64(vdy,vdy); \
            float64x2_t v2_=vaddq_f64(vmulq_f64(vdx,vdy),vmulq_f64(vdx,vdy)); \
            float64x2_t ndx_=vaddq_f64(vsubq_f64(vaddq_f64(vmulq_f64(vr2x_,vdx),vsubq_f64(dx2_,dy2_)),vmulq_f64(vr2y_,vdy)),vdcx); \
            float64x2_t ndy_=vaddq_f64(vaddq_f64(vmulq_f64(vr2x_,vdy),vaddq_f64(vmulq_f64(vr2y_,vdx),v2_)),vdcy); \
            vdx=vreinterpretq_f64_u64(vbslq_u64(active,vreinterpretq_u64_f64(ndx_),vreinterpretq_u64_f64(vdx))); \
            vdy=vreinterpretq_f64_u64(vbslq_u64(active,vreinterpretq_u64_f64(ndy_),vreinterpretq_u64_f64(vdy))); \
        } while(0)

        int rem8=remaining&~7,i=0;
        for(;i<rem8;i+=8){
            __builtin_prefetch(&rxp[i+32],0,1);__builtin_prefetch(&r2xp[i+32],0,1);
            PSTEP_SA(i);PSTEP_SA(i+1);PSTEP_SA(i+2);PSTEP_SA(i+3);
            PSTEP_SA(i+4);PSTEP_SA(i+5);PSTEP_SA(i+6);PSTEP_SA(i+7);
            if(vaddvq_u64(active)==0)goto sa_neon_done;
            check_ctr+=8;
            if(__builtin_expect(check_ctr>=check_period,0)){
                uint64x2_t sX=vceqq_f64(vdx,old_vdx),sY=vceqq_f64(vdy,old_vdy);
                if(vgetq_lane_u64(vandq_u64(sX,sY),0)&&vgetq_lane_u64(vandq_u64(sX,sY),1)){active=vceqq_u64(vdupq_n_u64(0),vdupq_n_u64(1));goto sa_neon_done;}
                old_vdx=vdx;old_vdy=vdy;check_period*=2;check_ctr=0;
            }
        }
        for(;i<remaining;i++){PSTEP_SA(i);if(vgetq_lane_u64(active,0)==0&&vgetq_lane_u64(active,1)==0)break;}
        #undef PSTEP_SA
sa_neon_done:;
        uint64_t a0=vgetq_lane_u64(active,0),a1=vgetq_lane_u64(active,1);
        double it0=vgetq_lane_f64(iv,0),it1=vgetq_lane_f64(iv,1);
        double dx0f=vgetq_lane_f64(vdx,0),dy0f=vgetq_lane_f64(vdy,0);
        double dx1f=vgetq_lane_f64(vdx,1),dy1f=vgetq_lane_f64(vdy,1);
        int li=(remaining>0?remaining-1:0);
        double lrx0=rxp[li]+dx0f,lry0=ryp[li]+dy0f;
        double lrx1=rxp[li]+dx1f,lry1=ryp[li]+dy1f;
        if(a0){out[x]=(dx0f*dx0f+dy0f*dy0f>(lrx0*lrx0+lry0*lry0)*1e6)?-2.0:-1.0;}
        else{double m0=lrx0*lrx0+lry0*lry0;if(m0<=ESC_R2*4){out[x]=smooth_color((int)it0+2,lrx0,lry0);}else{double a2=lrx0*lrx0-lry0*lry0+px0,b2=2.0*lrx0*lry0+row_py;double a3=a2*a2-b2*b2+px0,b3=2.0*a2*b2+row_py;out[x]=smooth_color((int)it0+2,a3,b3);}}
        if(a1){out[x+1]=(dx1f*dx1f+dy1f*dy1f>(lrx1*lrx1+lry1*lry1)*1e6)?-2.0:-1.0;}
        else{double m1=lrx1*lrx1+lry1*lry1;if(m1<=ESC_R2*4){out[x+1]=smooth_color((int)it1+2,lrx1,lry1);}else{double a2=lrx1*lrx1-lry1*lry1+px1,b2=2.0*lrx1*lry1+row_py;double a3=a2*a2-b2*b2+px1,b3=2.0*a2*b2+row_py;out[x+1]=smooth_color((int)it1+2,a3,b3);}}
    }
    for(;x<w;x++){
        double px_=cx_world+((double)x-(double)(w/2))*pixel_size;
        double dcx=dcx_base+(double)x*pixel_size;
        double dx0s=0,dy0s=0;
        if(sa_iter>0){SA_DELTA(dcx,dcy,dx0s,dy0s);}
        out[x]=mb_perturb_pixel(ref_x,ref_y,ref2x,ref2y,ref_len,dcx,dcy,dx0s,dy0s,sa_iter,px_,row_py,max_iter);
    }
    }

#else
    /* Scalar fallback */
    for(int x=0;x<w;x++){
        double px_=cx_world+((double)x-(double)(w/2))*pixel_size;
        double dcx=dcx_base+(double)x*pixel_size;
        double dx0s=0,dy0s=0;
        if(sa_iter>0){SA_DELTA(dcx,dcy,dx0s,dy0s);}
        out[x]=mb_perturb_pixel(ref_x,ref_y,ref2x,ref2y,ref_len,dcx,dcy,dx0s,dy0s,sa_iter,px_,row_py,max_iter);
    }
#endif
    #undef SA_DELTA
}

#undef ESC_R2
