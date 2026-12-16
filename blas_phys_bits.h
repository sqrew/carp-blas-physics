#ifndef CARP_BLAS_PHYS_BITS_H
#define CARP_BLAS_PHYS_BITS_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../carp-blas/blas_bits.h"

#define CBPHYS_FOLD_BIT       0x80000000u
#define CBPHYS_LEAF_BIT       0x40000000u
#define CBPHYS_FOLD_LIQ_BIT   0x10000000u /* bit 28 (`phase == 1` Liquid; zero collision with `damage_q5` bits 23..27!) */
#define CBPHYS_FOLD_PHASE_MSK 0x30000000u /* bits 28..29 (`0 = Solid`, `1 = Liquid`, `2 = Gas/Steam`) */
#define CBPHYS_PAYLOAD30      0x3FFFFFFFu

/* 4x4x4 Brick Face & Bitplane Masks (`bit = x | (y << 2) | (z << 4)`) */
#define CBPHYS_FACE_NX 0x1111111111111111ULL
#define CBPHYS_FACE_PX 0x8888888888888888ULL
#define CBPHYS_FACE_NY 0x000F000F000F000FULL
#define CBPHYS_FACE_PY 0xF000F000F000F000ULL
#define CBPHYS_FACE_NZ 0x000000000000FFFFULL
#define CBPHYS_FACE_PZ 0xFFFF000000000000ULL

#define CBPHYS_X1 0x2222222222222222ULL
#define CBPHYS_X2 0x4444444444444444ULL
#define CBPHYS_X3 0x8888888888888888ULL

#define CBPHYS_Y1 0x00F000F000F000F0ULL
#define CBPHYS_Y2 0x0F000F000F000F00ULL
#define CBPHYS_Y3 0xF000F000F000F000ULL

#define CBPHYS_Z1 0x00000000FFFF0000ULL
#define CBPHYS_Z2 0x0000FFFF00000000ULL
#define CBPHYS_Z3 0xFFFF000000000000ULL

typedef struct {
    int64_t n;
    double  sx, sy, sz;
    double  sxx, syy, szz;
    double  sxy, syz, szx;
} CbphysMoments;

static inline uint64_t cbphys_pack64(uint32_t lo, uint32_t hi) {
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static inline uint64_t cbphys_dilate64(uint64_t s, uint64_t valid) {
    uint64_t n = s
               | ((s & ~CBPHYS_FACE_PX) << 1)
               | ((s & ~CBPHYS_FACE_NX) >> 1)
               | ((s & ~CBPHYS_FACE_PY) << 4)
               | ((s & ~CBPHYS_FACE_NY) >> 4)
               | ((s & ~CBPHYS_FACE_PZ) << 16)
               | ((s & ~CBPHYS_FACE_NZ) >> 16);
    return n & valid;
}

/* ============================================================================
 * 1. Loop-Free 64-Bit Bitplane `POPCNT` + `FOLD_BIT` Solid-Cube Inertia Tensor
 * ============================================================================ */
static inline void cbphys_accum_bitplane64(CbphysMoments* M, uint64_t m, double x0, double y0, double z0) {
    if (m == 0ULL) return;
    int n = __builtin_popcountll(m);
    double fn = (double)n;

    int cx1 = __builtin_popcountll(m & CBPHYS_X1), cx2 = __builtin_popcountll(m & CBPHYS_X2), cx3 = __builtin_popcountll(m & CBPHYS_X3);
    int cy1 = __builtin_popcountll(m & CBPHYS_Y1), cy2 = __builtin_popcountll(m & CBPHYS_Y2), cy3 = __builtin_popcountll(m & CBPHYS_Y3);
    int cz1 = __builtin_popcountll(m & CBPHYS_Z1), cz2 = __builtin_popcountll(m & CBPHYS_Z2), cz3 = __builtin_popcountll(m & CBPHYS_Z3);

    double lx  = (double)(cx1 + 2*cx2 + 3*cx3);
    double ly  = (double)(cy1 + 2*cy2 + 3*cy3);
    double lz  = (double)(cz1 + 2*cz2 + 3*cz3);
    double lxx = (double)(cx1 + 4*cx2 + 9*cx3);
    double lyy = (double)(cy1 + 4*cy2 + 9*cy3);
    double lzz = (double)(cz1 + 4*cz2 + 9*cz3);

    static const uint64_t XM[3] = {CBPHYS_X1, CBPHYS_X2, CBPHYS_X3};
    static const uint64_t YM[3] = {CBPHYS_Y1, CBPHYS_Y2, CBPHYS_Y3};
    static const uint64_t ZM[3] = {CBPHYS_Z1, CBPHYS_Z2, CBPHYS_Z3};
    int ixy = 0, iyz = 0, izx = 0;
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            int w = (a + 1) * (b + 1);
            ixy += w * __builtin_popcountll(m & XM[a] & YM[b]);
            iyz += w * __builtin_popcountll(m & YM[a] & ZM[b]);
            izx += w * __builtin_popcountll(m & ZM[a] & XM[b]);
        }
    }

    M->n   += n;
    M->sx  += fn * x0 + lx;
    M->sy  += fn * y0 + ly;
    M->sz  += fn * z0 + lz;
    M->sxx += fn * x0 * x0 + 2.0 * x0 * lx + lxx;
    M->syy += fn * y0 * y0 + 2.0 * y0 * ly + lyy;
    M->szz += fn * z0 * z0 + 2.0 * z0 * lz + lzz;
    M->sxy += fn * x0 * y0 + x0 * ly + y0 * lx + (double)ixy;
    M->syz += fn * y0 * z0 + y0 * lz + z0 * ly + (double)iyz;
    M->szx += fn * z0 * x0 + z0 * lx + x0 * lz + (double)izx;
}

static inline void cbphys_accum_solid_cube(CbphysMoments* M, double x0, double y0, double z0, int W) {
    double w   = (double)W;
    double w2  = w * w;
    double sk  = 0.5 * w * (w - 1.0);
    double sk2 = ((w - 1.0) * w * (2.0 * w - 1.0)) / 6.0;
    double sx1 = w * x0 + sk, sy1 = w * y0 + sk, sz1 = w * z0 + sk;

    M->n   += (int64_t)W * (int64_t)W * (int64_t)W;
    M->sx  += w2 * sx1;
    M->sy  += w2 * sy1;
    M->sz  += w2 * sz1;
    M->sxx += w2 * (w * x0 * x0 + 2.0 * x0 * sk + sk2);
    M->syy += w2 * (w * y0 * y0 + 2.0 * y0 * sk + sk2);
    M->szz += w2 * (w * z0 * z0 + 2.0 * z0 * sk + sk2);
    M->sxy += w * sx1 * sy1;
    M->syz += w * sy1 * sz1;
    M->szx += w * sz1 * sx1;
}

static inline void cbphys_invert_3x3(const double I[9], double inv[9]) {
    double scale = fmax(fabs(I[0]), fmax(fabs(I[4]), fabs(I[8])));
    if (scale < 1.0e-300) {
        memset(inv, 0, 9 * sizeof(double));
        inv[0] = inv[4] = inv[8] = 1.0;
        return;
    }
    double s_inv = 1.0 / scale;
    double a = I[0] * s_inv, b = I[1] * s_inv, c = I[2] * s_inv;
    double d = I[3] * s_inv, e = I[4] * s_inv, f = I[5] * s_inv;
    double g = I[6] * s_inv, h = I[7] * s_inv, k = I[8] * s_inv;
    double c00 =  (e*k - f*h), c01 = -(d*k - f*g), c02 =  (d*h - e*g);
    double c10 = -(b*k - c*h), c11 =  (a*k - c*g), c12 = -(a*h - b*g);
    double c20 =  (b*f - c*e), c21 = -(a*f - c*d), c22 =  (a*e - b*d);
    double det = a*c00 + b*c01 + c*c02;
    if (fabs(det) < 1.0e-18) {
        memset(inv, 0, 9 * sizeof(double));
        inv[0] = inv[4] = inv[8] = 1.0 / scale;
        return;
    }
    double id = s_inv / det;
    inv[0] = c00 * id; inv[1] = c10 * id; inv[2] = c20 * id;
    inv[3] = c01 * id; inv[4] = c11 * id; inv[5] = c21 * id;
    inv[6] = c02 * id; inv[7] = c12 * id; inv[8] = c22 * id;
}

/* Finalize `out_d[0..21]`:
 *   [0]      = mass
 *   [1..3]   = com.x, com.y, com.z (meters relative to BLAS geometric center `[-hext..+hext]^3`)
 *   [4..12]  = I_com[0..8] (3x3 row-major)
 *   [13..21] = I_inv[0..8] (3x3 row-major) */
static inline int64_t cbphys_finalize_moments(const CbphysMoments* M, int dim, double vsize, double density, double* out_d) {
    memset(out_d, 0, 22 * sizeof(double));
    if (M->n <= 0) {
        out_d[0]  = 0.0;
        out_d[4]  = out_d[8]  = out_d[12] = 1.0;
        out_d[13] = out_d[17] = out_d[21] = 1.0;
        return 0;
    }
    double fn   = (double)M->n;
    double m0   = density * vsize * vsize * vsize;
    double mass = fn * m0;
    double hext = 0.5 * (double)dim * vsize;
    double ox   = -hext + 0.5 * vsize;
    double mx   = M->sx / fn, my = M->sy / fn, mz = M->sz / fn;

    out_d[0] = mass;
    out_d[1] = ox + mx * vsize;
    out_d[2] = ox + my * vsize;
    out_d[3] = ox + mz * vsize;

    double vxx = fmax(0.05 * fn, (M->sxx - M->sx * mx) + fn * (1.0 / 12.0));
    double vyy = fmax(0.05 * fn, (M->syy - M->sy * my) + fn * (1.0 / 12.0));
    double vzz = fmax(0.05 * fn, (M->szz - M->sz * mz) + fn * (1.0 / 12.0));
    double vxy = M->sxy - M->sx * my;
    double vyz = M->syz - M->sy * mz;
    double vzx = M->szx - M->sz * mx;

    double sc = m0 * vsize * vsize;
    double* I = &out_d[4];
    I[0] =  sc * (vyy + vzz); I[1] = -sc * vxy;         I[2] = -sc * vzx;
    I[3] = -sc * vxy;         I[4] =  sc * (vzz + vxx); I[5] = -sc * vyz;
    I[6] = -sc * vzx;         I[7] = -sc * vyz;         I[8] =  sc * (vxx + vyy);
    cbphys_invert_3x3(I, &out_d[13]);
    return M->n;
}

/* Exact mass properties of a `PyramidBlas64` (`solid_only != 0` counts only solid bricks/bits!) */
static inline int64_t cbphys_pyramid_mass_props(
    const uint32_t* dir,
    const uint32_t* hdr_words,
    int bdim,
    int solid_only,
    double vsize,
    double density,
    double* out_d
) {
    CbphysMoments M;
    memset(&M, 0, sizeof(M));
    for (int bz = 0; bz < bdim; bz++) {
        for (int by = 0; by < bdim; by++) {
            for (int bx = 0; bx < bdim; bx++) {
                uint32_t slot = dir[(bz * bdim + by) * bdim + bx];
                if (slot == 0u) continue;
                double x0 = (double)(bx * 4), y0 = (double)(by * 4), z0 = (double)(bz * 4);
                if ((slot & CBPHYS_FOLD_BIT) != 0u) {
                    if (solid_only && ((slot & CBPHYS_FOLD_PHASE_MSK) != 0u)) continue;
                    cbphys_accum_solid_cube(&M, x0, y0, z0, 4);
                } else {
                    uint32_t pid = slot & CBPHYS_PAYLOAD30;
                    uint64_t m = solid_only
                        ? cbphys_pack64(hdr_words[pid * 8u + 2u], hdr_words[pid * 8u + 3u])
                        : cbphys_pack64(hdr_words[pid * 8u + 0u], hdr_words[pid * 8u + 1u]);
                    cbphys_accum_bitplane64(&M, m, x0, y0, z0);
                }
            }
        }
    }
    return cbphys_finalize_moments(&M, bdim * 4, vsize, density, out_d);
}

/* ============================================================================
 * 1B. Multi-Material `dens_lut256` Weighted Mass, Shifted CoM, & 3x3 Inertia!
 *   - `FOLD_BIT` uniform bricks read `mat_id = slot & 0xFFu` in O(1) (`0` pool reads!)
 *   - Unfolded surface bricks read `mat_id = pool_words[pid * 64 + bit] & 0xFFu`
 * ============================================================================ */
typedef struct {
    int64_t n;
    double  w_sum;
    double  wx, wy, wz;
    double  wxx, wyy, wzz;
    double  wxy, wyz, wzx;
} CbphysWeightedMoments;

static inline int64_t cbphys_pyramid_mass_props_lut(
    const uint32_t* dir,
    const uint32_t* hdr_words,
    const uint32_t* pool_words,
    int bdim,
    int solid_only,
    double vsize,
    const float* dens_lut256,
    double fallback_dens,
    double* out_d
) {
    if (!dens_lut256 || !pool_words) {
        return cbphys_pyramid_mass_props(dir, hdr_words, bdim, solid_only, vsize, fallback_dens, out_d);
    }
    CbphysWeightedMoments W;
    memset(&W, 0, sizeof(W));
    double fb = (fallback_dens > 1.0e-6) ? fallback_dens : 1000.0;

    for (int bz = 0; bz < bdim; bz++) {
        for (int by = 0; by < bdim; by++) {
            for (int bx = 0; bx < bdim; bx++) {
                uint32_t slot = dir[(bz * bdim + by) * bdim + bx];
                if (slot == 0u) continue;
                double x0 = (double)(bx * 4), y0 = (double)(by * 4), z0 = (double)(bz * 4);
                if ((slot & CBPHYS_FOLD_BIT) != 0u) {
                    if (solid_only && ((slot & CBPHYS_FOLD_PHASE_MSK) != 0u)) continue;
                    uint32_t mid = slot & 0xFFu;
                    double rho = (dens_lut256[mid] > 1.0e-6f) ? (double)dens_lut256[mid] : fb;
                    /* 4x4x4 cube analytical moments weighted by `rho` (`sk = 6.0`, `sk2 = 14.0`) */
                    double sx1 = 4.0 * x0 + 6.0, sy1 = 4.0 * y0 + 6.0, sz1 = 4.0 * z0 + 6.0;
                    W.n     += 64;
                    W.w_sum += 64.0 * rho;
                    W.wx    += rho * 16.0 * sx1;
                    W.wy    += rho * 16.0 * sy1;
                    W.wz    += rho * 16.0 * sz1;
                    W.wxx   += rho * 16.0 * (4.0 * x0 * x0 + 12.0 * x0 + 14.0);
                    W.wyy   += rho * 16.0 * (4.0 * y0 * y0 + 12.0 * y0 + 14.0);
                    W.wzz   += rho * 16.0 * (4.0 * z0 * z0 + 12.0 * z0 + 14.0);
                    W.wxy   += rho * 4.0 * sx1 * sy1;
                    W.wyz   += rho * 4.0 * sy1 * sz1;
                    W.wzx   += rho * 4.0 * sz1 * sx1;
                } else {
                    uint32_t pid = slot & CBPHYS_PAYLOAD30;
                    uint64_t m = solid_only
                        ? cbphys_pack64(hdr_words[pid * 8u + 2u], hdr_words[pid * 8u + 3u])
                        : cbphys_pack64(hdr_words[pid * 8u + 0u], hdr_words[pid * 8u + 1u]);
                    const uint32_t* p64 = &pool_words[(size_t)pid * 64u];
                    while (m != 0ULL) {
                        int bit = __builtin_ctzll(m);
                        m &= (m - 1ULL);
                        uint32_t mid = p64[bit] & 0xFFu;
                        double rho = (dens_lut256[mid] > 1.0e-6f) ? (double)dens_lut256[mid] : fb;
                        double gx = x0 + (double)(bit & 3);
                        double gy = y0 + (double)((bit >> 2) & 3);
                        double gz = z0 + (double)((bit >> 4) & 3);
                        W.n     += 1;
                        W.w_sum += rho;
                        W.wx    += rho * gx;
                        W.wy    += rho * gy;
                        W.wz    += rho * gz;
                        W.wxx   += rho * gx * gx;
                        W.wyy   += rho * gy * gy;
                        W.wzz   += rho * gz * gz;
                        W.wxy   += rho * gx * gy;
                        W.wyz   += rho * gy * gz;
                        W.wzx   += rho * gz * gx;
                    }
                }
            }
        }
    }

    memset(out_d, 0, 22 * sizeof(double));
    if (W.n <= 0 || W.w_sum <= 1.0e-30) {
        out_d[0]  = 0.0;
        out_d[4]  = out_d[8]  = out_d[12] = 1.0;
        out_d[13] = out_d[17] = out_d[21] = 1.0;
        return 0;
    }

    int dim     = bdim * 4;
    double v3   = vsize * vsize * vsize;
    double mass = W.w_sum * v3;
    double hext = 0.5 * (double)dim * vsize;
    double ox   = -hext + 0.5 * vsize;
    double mx   = W.wx / W.w_sum, my = W.wy / W.w_sum, mz = W.wz / W.w_sum;

    out_d[0] = mass;
    out_d[1] = ox + mx * vsize;
    out_d[2] = ox + my * vsize;
    out_d[3] = ox + mz * vsize;

    double vxx = fmax(0.05 * W.w_sum, (W.wxx - W.wx * mx) + W.w_sum * (1.0 / 12.0));
    double vyy = fmax(0.05 * W.w_sum, (W.wyy - W.wy * my) + W.w_sum * (1.0 / 12.0));
    double vzz = fmax(0.05 * W.w_sum, (W.wzz - W.wz * mz) + W.w_sum * (1.0 / 12.0));
    double vxy = W.wxy - W.wx * my;
    double vyz = W.wyz - W.wy * mz;
    double vzx = W.wzx - W.wz * mx;

    double sc = v3 * vsize * vsize;
    double* I = &out_d[4];
    I[0] =  sc * (vyy + vzz); I[1] = -sc * vxy;         I[2] = -sc * vzx;
    I[3] = -sc * vxy;         I[4] =  sc * (vzz + vxx); I[5] = -sc * vyz;
    I[6] = -sc * vzx;         I[7] = -sc * vyz;         I[8] =  sc * (vxx + vyy);
    cbphys_invert_3x3(I, &out_d[13]);
    return W.n;
}

static inline void cbphys_tree_moments_rec(
    const uint32_t* nw,
    uint32_t lo, uint32_t hi, uint32_t ptr,
    int level, int x0, int y0, int z0,
    CbphysMoments* M
) {
    uint64_t mask = cbphys_pack64(lo, hi);
    if (mask == 0ULL) return;
    int sub_w  = 1 << ((level - 1) * 2);
    int node_w = sub_w * 4;

    if ((ptr & CBPHYS_FOLD_BIT) != 0u) {
        if (mask == 0xFFFFFFFFFFFFFFFFULL) {
            cbphys_accum_solid_cube(M, (double)x0, (double)y0, (double)z0, node_w);
            return;
        }
        uint64_t rem = mask;
        while (rem != 0ULL) {
            int b = __builtin_ctzll(rem);
            cbphys_accum_solid_cube(M, (double)(x0 + (b & 3) * sub_w),
                                       (double)(y0 + ((b >> 2) & 3) * sub_w),
                                       (double)(z0 + ((b >> 4) & 3) * sub_w), sub_w);
            rem &= (rem - 1ULL);
        }
        return;
    }
    if (level == 1 || ((ptr & CBPHYS_LEAF_BIT) != 0u)) {
        cbphys_accum_bitplane64(M, mask, (double)x0, (double)y0, (double)z0);
        return;
    }
    uint32_t base = ptr & CBPHYS_PAYLOAD30;
    uint64_t rem  = mask;
    int rk = 0;
    while (rem != 0ULL) {
        int b = __builtin_ctzll(rem);
        uint32_t co = (base + (uint32_t)rk++) * 3u;
        cbphys_tree_moments_rec(nw, nw[co], nw[co + 1u], nw[co + 2u],
                                level - 1,
                                x0 + (b & 3) * sub_w,
                                y0 + ((b >> 2) & 3) * sub_w,
                                z0 + ((b >> 4) & 3) * sub_w, M);
        rem &= (rem - 1ULL);
    }
}

static inline int64_t cbphys_tree_mass_props(
    const uint32_t* nw,
    uint32_t rlo, uint32_t rhi, uint32_t rptr,
    int depth, double vsize, double density, double* out_d
) {
    CbphysMoments M;
    memset(&M, 0, sizeof(M));
    cbphys_tree_moments_rec(nw, rlo, rhi, rptr, depth, 0, 0, 0, &M);
    return cbphys_finalize_moments(&M, 1 << (depth * 2), vsize, density, out_d);
}

/* ============================================================================
 * 2. Re-Entrant 64-Bit `SWAR` `dilate64` + 6-Face Union-Find Island Analyzer
 *    Finds all connected solid (or occupied) islands in a `PyramidBlas64`.
 *    Writes per-brick island masks (`2 u32s` per brick per island up to `max_islands`)
 *    into `out_brick_masks` (`max_islands * num_bricks * 2` u32s) and voxel counts
 *    into `out_island_voxels[0..max_islands-1]`, sorted largest-island-first!
 * ============================================================================ */
typedef struct {
    int32_t  bx, by, bz;
    uint64_t mask;
    int32_t  uf_parent;
    int32_t  next_in_cell;
    int32_t  comp_slot;
} CbphysPatch;

static inline int32_t cbphys_uf_find(CbphysPatch* p, int32_t i) {
    while (p[i].uf_parent != i) {
        p[i].uf_parent = p[p[i].uf_parent].uf_parent;
        i = p[i].uf_parent;
    }
    return i;
}

static inline void cbphys_uf_union(CbphysPatch* p, int32_t a, int32_t b) {
    int32_t ra = cbphys_uf_find(p, a), rb = cbphys_uf_find(p, b);
    if (ra != rb) p[rb].uf_parent = ra;
}

static inline int cbphys_analyze_pyramid_islands(
    const uint32_t* dir,
    const uint32_t* hdr_words,
    int bdim,
    int solid_only,
    int max_islands,
    uint32_t* out_brick_masks,  /* [max_islands * num_bricks * 2] u32s */
    int* out_island_voxels      /* [max_islands] ints */
) {
    const int num_bricks = bdim * bdim * bdim;
    if (out_brick_masks && max_islands > 0) {
        memset(out_brick_masks, 0, (size_t)max_islands * (size_t)num_bricks * 2u * sizeof(uint32_t));
    }
    if (out_island_voxels && max_islands > 0) {
        memset(out_island_voxels, 0, (size_t)max_islands * sizeof(int));
    }

    /* Count upper-bound patches first */
    int cap_patches = 64;
    for (int b = 0; b < num_bricks; b++) {
        if (dir[b] != 0u) cap_patches += 4;
    }
    CbphysPatch* patches = (CbphysPatch*)malloc((size_t)cap_patches * sizeof(CbphysPatch));
    int32_t* cell_head   = (int32_t*)malloc((size_t)num_bricks * sizeof(int32_t));
    if (!patches || !cell_head) {
        free(patches); free(cell_head);
        return 0;
    }
    memset(cell_head, -1, (size_t)num_bricks * sizeof(int32_t));

    int n_patches = 0;
    for (int bz = 0; bz < bdim; bz++) {
        for (int by = 0; by < bdim; by++) {
            for (int bx = 0; bx < bdim; bx++) {
                int b_idx = (bz * bdim + by) * bdim + bx;
                uint32_t slot = dir[b_idx];
                if (slot == 0u) continue;
                uint64_t m = 0ULL;
                if ((slot & CBPHYS_FOLD_BIT) != 0u) {
                    if (solid_only && ((slot & CBPHYS_FOLD_PHASE_MSK) != 0u)) continue;
                    m = 0xFFFFFFFFFFFFFFFFULL;
                } else {
                    uint32_t pid = slot & CBPHYS_PAYLOAD30;
                    m = solid_only
                        ? cbphys_pack64(hdr_words[pid * 8u + 2u], hdr_words[pid * 8u + 3u])
                        : cbphys_pack64(hdr_words[pid * 8u + 0u], hdr_words[pid * 8u + 1u]);
                }
                if (m == 0ULL) continue;

                uint64_t rem = m;
                while (rem != 0ULL) {
                    if (n_patches >= cap_patches) {
                        cap_patches *= 2;
                        CbphysPatch* np = (CbphysPatch*)realloc(patches, (size_t)cap_patches * sizeof(CbphysPatch));
                        if (!np) { free(patches); free(cell_head); return 0; }
                        patches = np;
                    }
                    uint64_t comp = (rem == 0xFFFFFFFFFFFFFFFFULL) ? rem : (rem & (~rem + 1ULL));
                    if (comp != 0xFFFFFFFFFFFFFFFFULL) {
                        while (true) {
                            uint64_t nxt = cbphys_dilate64(comp, rem);
                            if (nxt == comp) break;
                            comp = nxt;
                        }
                    }
                    rem &= ~comp;
                    int idx = n_patches++;
                    patches[idx].bx = bx; patches[idx].by = by; patches[idx].bz = bz;
                    patches[idx].mask = comp;
                    patches[idx].uf_parent = idx;
                    patches[idx].comp_slot = -1;
                    patches[idx].next_in_cell = cell_head[b_idx];
                    cell_head[b_idx] = idx;
                }
            }
        }
    }

    if (n_patches == 0) {
        free(patches); free(cell_head);
        return 0;
    }

    /* 6-Face Bitmask Neighbor Union-Find */
    for (int i = 0; i < n_patches; i++) {
        int bx = patches[i].bx, by = patches[i].by, bz = patches[i].bz;
        uint64_t m = patches[i].mask;
        if (bx + 1 < bdim && (m & CBPHYS_FACE_PX)) {
            uint64_t sh = (m & CBPHYS_FACE_PX) >> 3;
            int nb = (bz * bdim + by) * bdim + (bx + 1);
            for (int j = cell_head[nb]; j >= 0; j = patches[j].next_in_cell)
                if (sh & (patches[j].mask & CBPHYS_FACE_NX)) cbphys_uf_union(patches, i, j);
        }
        if (by + 1 < bdim && (m & CBPHYS_FACE_PY)) {
            uint64_t sh = (m & CBPHYS_FACE_PY) >> 12;
            int nb = (bz * bdim + (by + 1)) * bdim + bx;
            for (int j = cell_head[nb]; j >= 0; j = patches[j].next_in_cell)
                if (sh & (patches[j].mask & CBPHYS_FACE_NY)) cbphys_uf_union(patches, i, j);
        }
        if (bz + 1 < bdim && (m & CBPHYS_FACE_PZ)) {
            uint64_t sh = (m & CBPHYS_FACE_PZ) >> 48;
            int nb = ((bz + 1) * bdim + by) * bdim + bx;
            for (int j = cell_head[nb]; j >= 0; j = patches[j].next_in_cell)
                if (sh & (patches[j].mask & CBPHYS_FACE_NZ)) cbphys_uf_union(patches, i, j);
        }
    }

    /* Group by root and sort largest-island-first (`island 0` = main parent body!) */
    int32_t roots[256];
    int     vcounts[256];
    int     n_comp = 0;
    for (int i = 0; i < n_patches; i++) {
        int32_t r = cbphys_uf_find(patches, i);
        int slot = -1;
        for (int k = 0; k < n_comp; k++) if (roots[k] == r) { slot = k; break; }
        if (slot < 0) {
            if (n_comp < 256) { slot = n_comp++; roots[slot] = r; vcounts[slot] = 0; }
            else slot = 255;
        }
        patches[i].comp_slot = slot;
        vcounts[slot] += __builtin_popcountll(patches[i].mask);
    }

    int order[256];
    for (int k = 0; k < n_comp; k++) order[k] = k;
    for (int a = 0; a < n_comp; a++) {
        for (int b = a + 1; b < n_comp; b++) {
            if (vcounts[order[b]] > vcounts[order[a]]) {
                int t = order[a]; order[a] = order[b]; order[b] = t;
            }
        }
    }
    int inv_order[256];
    for (int rank = 0; rank < n_comp; rank++) inv_order[order[rank]] = rank;

    int kept = (n_comp < max_islands) ? n_comp : max_islands;
    if (out_island_voxels) {
        for (int r = 0; r < kept; r++) out_island_voxels[r] = vcounts[order[r]];
    }
    if (out_brick_masks && kept > 0) {
        for (int i = 0; i < n_patches; i++) {
            int rank = inv_order[patches[i].comp_slot];
            if (rank >= kept) rank = 0; /* fold excess tiny dust back into parent */
            int b_idx = (patches[i].bz * bdim + patches[i].by) * bdim + patches[i].bx;
            size_t base = ((size_t)rank * (size_t)num_bricks + (size_t)b_idx) * 2u;
            out_brick_masks[base + 0u] |= (uint32_t)(patches[i].mask & 0xFFFFFFFFULL);
            out_brick_masks[base + 1u] |= (uint32_t)(patches[i].mask >> 32);
        }
    }

    free(patches);
    free(cell_head);
    return n_comp;
}

/* ============================================================================
 * 3. Direct Surface-Strided Dual-`PyramidBlas64` Bitmask Voxel-vs-Voxel Narrowphase
 *    Returns number of generated contacts (`0 .. max_contacts`), writing 7 doubles
 *    per contact into `out_contacts`: `[px, py, pz, nx, ny, nz, depth]`.
 *    Normal `n` points from B -> A (pushes A out of B).
 * ============================================================================ */
static inline void cbphys_qrot(const double q[4], double vx, double vy, double vz, double* ox, double* oy, double* oz) {
    double tx = 2.0 * (q[1]*vz - q[2]*vy);
    double ty = 2.0 * (q[2]*vx - q[0]*vz);
    double tz = 2.0 * (q[0]*vy - q[1]*vx);
    *ox = vx + q[3]*tx + (q[1]*tz - q[2]*ty);
    *oy = vy + q[3]*ty + (q[2]*tx - q[0]*tz);
    *oz = vz + q[3]*tz + (q[0]*ty - q[1]*tx);
}

static inline int cbphys_pyr_solid_at(const uint32_t* dir, const uint32_t* hdr, int bdim, int solid_only, int vx, int vy, int vz) {
    int dim = bdim * 4;
    if (vx < 0 || vy < 0 || vz < 0 || vx >= dim || vy >= dim || vz >= dim) return 0;
    uint32_t slot = dir[((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2)];
    if (slot == 0u) return 0;
    if ((slot & CBPHYS_FOLD_BIT) != 0u) {
        return (solid_only && ((slot & CBPHYS_FOLD_PHASE_MSK) != 0u)) ? 0 : 1;
    }
    uint32_t pid = slot & CBPHYS_PAYLOAD30;
    uint64_t m = solid_only
        ? cbphys_pack64(hdr[pid * 8u + 2u], hdr[pid * 8u + 3u])
        : cbphys_pack64(hdr[pid * 8u + 0u], hdr[pid * 8u + 1u]);
    int bit = (vx & 3) | ((vy & 3) << 2) | ((vz & 3) << 4);
    return (int)((m >> bit) & 1ULL);
}

static inline int cbphys_collide_pyramids_fine_into_coarse(
    const uint32_t* dir_A, const uint32_t* hdr_A, int bdim_A, const double pose_A[12], /* vs_A <= vs_B */
    const uint32_t* dir_B, const uint32_t* hdr_B, int bdim_B, const double pose_B[12],
    int solid_only,
    int max_contacts,
    double normal_sign,
    double* out_contacts /* 7 * max_contacts */
) {
    if (max_contacts <= 0) return 0;
    const int dim_A = bdim_A * 4, dim_B = bdim_B * 4;
    const double vs_A = pose_A[11], vs_B = pose_B[11];
    const double inv_vs_B = 1.0 / vs_B;
    const double half_A = 0.5 * (double)dim_A, half_B = 0.5 * (double)dim_B;
    const double rad_B  = half_B * vs_B * 1.7320508075688772;
    const double max_r2 = (rad_B + 4.5 * vs_A) * (rad_B + 4.5 * vs_A);
    const double r_voxB = (3.55 * vs_A) * inv_vs_B + 0.55;
    int n_out = 0;

    /* Whole-body `O(1)` `A`-sphere-in-`dir_B` occupancy prune before scanning `bdim_A^3` (`4,096`) `dir_A` bricks:
     * Any voxel (+ `0.5 * vs_A` skin) of A lies within `(half_A * sqrt(3) + 0.55) * vs_A` of `pose_A[0..2]`.
     * Transforming `pose_A[0..2]` once into B's brick grid skips all `4,096` `dir_A` bricks when A orbits in empty air! */
    {
        double relAx = pose_A[0] - pose_B[0];
        double relAy = pose_A[1] - pose_B[1];
        double relAz = pose_A[2] - pose_B[2];
        double locAx, locAy, locAz;
        cbphys_qrot(&pose_B[7], relAx, relAy, relAz, &locAx, &locAy, &locAz);
        double cvxA = locAx * inv_vs_B + half_B;
        double cvyA = locAy * inv_vs_B + half_B;
        double cvzA = locAz * inv_vs_B + half_B;
        double r_allB = ((half_A * 1.7320508075688772 + 0.55) * vs_A) * inv_vs_B + 0.55;
        if (cvxA + r_allB < 0.0 || cvxA - r_allB >= (double)dim_B ||
            cvyA + r_allB < 0.0 || cvyA - r_allB >= (double)dim_B ||
            cvzA + r_allB < 0.0 || cvzA - r_allB >= (double)dim_B) return 0;
        int g0x = ((int)floor(cvxA - r_allB)) >> 2; if (g0x < 0) g0x = 0;
        int g1x = ((int)floor(cvxA + r_allB)) >> 2; if (g1x >= bdim_B) g1x = bdim_B - 1;
        int g0y = ((int)floor(cvyA - r_allB)) >> 2; if (g0y < 0) g0y = 0;
        int g1y = ((int)floor(cvyA + r_allB)) >> 2; if (g1y >= bdim_B) g1y = bdim_B - 1;
        int g0z = ((int)floor(cvzA - r_allB)) >> 2; if (g0z < 0) g0z = 0;
        int g1z = ((int)floor(cvzA + r_allB)) >> 2; if (g1z >= bdim_B) g1z = bdim_B - 1;
        if (g0x > g1x || g0y > g1y || g0z > g1z) return 0;
        int any_w = 0;
        for (int qz = g0z; qz <= g1z && !any_w; qz++) {
            for (int qy = g0y; qy <= g1y && !any_w; qy++) {
                const uint32_t* rowB = &dir_B[(qz * bdim_B + qy) * bdim_B];
                for (int qx = g0x; qx <= g1x; qx++) {
                    if (rowB[qx] != 0u) { any_w = 1; break; }
                }
            }
        }
        if (!any_w) return 0;
    }

    /* Precompute rigid `A -> World` (`eA*`, `oAW`) and `A -> B-local` (`eB*`, `oBL`) affine bases ONCE per pair
     * (`0` quaternion rotations inside the `4,096`-brick and `64`-voxel inner loops!) */
    double eAxx, eAxy, eAxz, eAyx, eAyy, eAyz, eAzx, eAzy, eAzz;
    cbphys_qrot(&pose_A[3], vs_A, 0.0,  0.0,  &eAxx, &eAxy, &eAxz);
    cbphys_qrot(&pose_A[3], 0.0,  vs_A, 0.0,  &eAyx, &eAyy, &eAyz);
    cbphys_qrot(&pose_A[3], 0.0,  0.0,  vs_A, &eAzx, &eAzy, &eAzz);
    const double oAWx = pose_A[0] - half_A * (eAxx + eAyx + eAzx);
    const double oAWy = pose_A[1] - half_A * (eAxy + eAyy + eAzy);
    const double oAWz = pose_A[2] - half_A * (eAxz + eAyz + eAzz);

    double eBxx, eBxy, eBxz, eByx, eByy, eByz, eBzx, eBzy, eBzz, oBLx, oBLy, oBLz;
    cbphys_qrot(&pose_B[7], eAxx, eAxy, eAxz, &eBxx, &eBxy, &eBxz);
    cbphys_qrot(&pose_B[7], eAyx, eAyy, eAyz, &eByx, &eByy, &eByz);
    cbphys_qrot(&pose_B[7], eAzx, eAzy, eAzz, &eBzx, &eBzy, &eBzz);
    cbphys_qrot(&pose_B[7], oAWx - pose_B[0], oAWy - pose_B[1], oAWz - pose_B[2], &oBLx, &oBLy, &oBLz);

    /* Symmetric `B`-sphere-in-`dir_A` brick window `[az0..az1] x [ay0..ay1] x [ax0..ax1]` (strict superset of `max_r2`)! */
    int ax0 = 0, ax1 = bdim_A - 1;
    int ay0 = 0, ay1 = bdim_A - 1;
    int az0 = 0, az1 = bdim_A - 1;
    {
        double locBx, locBy, locBz;
        cbphys_qrot(&pose_A[7], pose_B[0] - pose_A[0], pose_B[1] - pose_A[1], pose_B[2] - pose_A[2], &locBx, &locBy, &locBz);
        const double inv_vs_A = 1.0 / vs_A;
        const double cvxB   = locBx * inv_vs_A + half_A;
        const double cvyB   = locBy * inv_vs_A + half_A;
        const double cvzB   = locBz * inv_vs_A + half_A;
        const double r_allA = (rad_B + 4.5 * vs_A) * inv_vs_A + 3.5;
        int b0x = ((int)floor(cvxB - r_allA)) >> 2; if (b0x > ax0) ax0 = b0x;
        int b1x = ((int)floor(cvxB + r_allA)) >> 2; if (b1x < ax1) ax1 = b1x;
        int b0y = ((int)floor(cvyB - r_allA)) >> 2; if (b0y > ay0) ay0 = b0y;
        int b1y = ((int)floor(cvyB + r_allA)) >> 2; if (b1y < ay1) ay1 = b1y;
        int b0z = ((int)floor(cvzB - r_allA)) >> 2; if (b0z > az0) az0 = b0z;
        int b1z = ((int)floor(cvzB + r_allA)) >> 2; if (b1z < az1) az1 = b1z;
        if (ax0 > ax1 || ay0 > ay1 || az0 > az1) return 0;
    }

    for (int bz = az0; bz <= az1 && n_out < max_contacts; bz++) {
        const double pcz = (double)(bz * 4 + 2);
        for (int by = ay0; by <= ay1 && n_out < max_contacts; by++) {
            const double pcy = (double)(by * 4 + 2);
            const uint32_t* rowA = &dir_A[(bz * bdim_A + by) * bdim_A];
            for (int bx = ax0; bx <= ax1 && n_out < max_contacts; bx++) {
                uint32_t slotA = rowA[bx];
                if (slotA == 0u) continue;
                uint64_t mA = 0ULL;
                if ((slotA & CBPHYS_FOLD_BIT) != 0u) {
                    if (solid_only && ((slotA & CBPHYS_FOLD_PHASE_MSK) != 0u)) continue;
                    /* Skip completely buried interior bricks! */
                    if (bx > 0 && bx + 1 < bdim_A && by > 0 && by + 1 < bdim_A && bz > 0 && bz + 1 < bdim_A) {
                        if ((rowA[bx - 1] & CBPHYS_FOLD_BIT) &&
                            (rowA[bx + 1] & CBPHYS_FOLD_BIT) &&
                            (dir_A[(bz*bdim_A+(by-1))*bdim_A+bx] & CBPHYS_FOLD_BIT) &&
                            (dir_A[(bz*bdim_A+(by+1))*bdim_A+bx] & CBPHYS_FOLD_BIT) &&
                            (dir_A[((bz-1)*bdim_A+by)*bdim_A+bx] & CBPHYS_FOLD_BIT) &&
                            (dir_A[((bz+1)*bdim_A+by)*bdim_A+bx] & CBPHYS_FOLD_BIT)) continue;
                    }
                    mA = 0xFFFFFFFFFFFFFFFFULL;
                } else {
                    uint32_t pidA = slotA & CBPHYS_PAYLOAD30;
                    mA = solid_only
                        ? cbphys_pack64(hdr_A[pidA * 8u + 2u], hdr_A[pidA * 8u + 3u])
                        : cbphys_pack64(hdr_A[pidA * 8u + 0u], hdr_A[pidA * 8u + 1u]);
                }
                if (mA == 0ULL) continue;

                /* Direct `O(1)` affine brick-center transform into B-local (`3` FMAs, `0` quaternion ops!) */
                const double pcx   = (double)(bx * 4 + 2);
                const double bc_xB = oBLx + pcx * eBxx + pcy * eByx + pcz * eBzx;
                const double bc_yB = oBLy + pcx * eBxy + pcy * eByy + pcz * eBzy;
                const double bc_zB = oBLz + pcx * eBxz + pcy * eByz + pcz * eBzz;
                if (bc_xB * bc_xB + bc_yB * bc_yB + bc_zB * bc_zB > max_r2) continue;

                /* Exact `O(1)` brick-in-`dir_B` occupancy prune (`vs_A <= vs_B` => `<= 3x3x3` `dir_B` slots!):
                 * Skips all 64 voxel transforms & 6-neighbor surface tests when brick A maps into empty air of B! */
                {
                    double cvxB = bc_xB * inv_vs_B + half_B;
                    double cvyB = bc_yB * inv_vs_B + half_B;
                    double cvzB = bc_zB * inv_vs_B + half_B;
                    if (cvxB + r_voxB < 0.0 || cvxB - r_voxB >= (double)dim_B ||
                        cvyB + r_voxB < 0.0 || cvyB - r_voxB >= (double)dim_B ||
                        cvzB + r_voxB < 0.0 || cvzB - r_voxB >= (double)dim_B) continue;
                    int b0x = ((int)floor(cvxB - r_voxB)) >> 2; if (b0x < 0) b0x = 0;
                    int b1x = ((int)floor(cvxB + r_voxB)) >> 2; if (b1x >= bdim_B) b1x = bdim_B - 1;
                    int b0y = ((int)floor(cvyB - r_voxB)) >> 2; if (b0y < 0) b0y = 0;
                    int b1y = ((int)floor(cvyB + r_voxB)) >> 2; if (b1y >= bdim_B) b1y = bdim_B - 1;
                    int b0z = ((int)floor(cvzB - r_voxB)) >> 2; if (b0z < 0) b0z = 0;
                    int b1z = ((int)floor(cvzB + r_voxB)) >> 2; if (b1z >= bdim_B) b1z = bdim_B - 1;
                    if ((b1x - b0x + 1) * (b1y - b0y + 1) * (b1z - b0z + 1) <= 64) {
                        int any_b = 0;
                        for (int qz = b0z; qz <= b1z && !any_b; qz++) {
                            for (int qy = b0y; qy <= b1y && !any_b; qy++) {
                                const uint32_t* rowB = &dir_B[(qz * bdim_B + qy) * bdim_B];
                                for (int qx = b0x; qx <= b1x; qx++) {
                                    if (rowB[qx] != 0u) { any_b = 1; break; }
                                }
                            }
                        }
                        if (!any_b) continue;
                    }
                }

                uint64_t rem = mA;
                while (rem != 0ULL && n_out < max_contacts) {
                    int bit = __builtin_ctzll(rem);
                    rem &= (rem - 1ULL);
                    int vxA = bx * 4 + (bit & 3);
                    int vyA = by * 4 + ((bit >> 2) & 3);
                    int vzA = bz * 4 + ((bit >> 4) & 3);

                    /* Skip buried interior voxels of A so only true surface shell emits contacts */
                    if (cbphys_pyr_solid_at(dir_A, hdr_A, bdim_A, solid_only, vxA - 1, vyA, vzA) &&
                        cbphys_pyr_solid_at(dir_A, hdr_A, bdim_A, solid_only, vxA + 1, vyA, vzA) &&
                        cbphys_pyr_solid_at(dir_A, hdr_A, bdim_A, solid_only, vxA, vyA - 1, vzA) &&
                        cbphys_pyr_solid_at(dir_A, hdr_A, bdim_A, solid_only, vxA, vyA + 1, vzA) &&
                        cbphys_pyr_solid_at(dir_A, hdr_A, bdim_A, solid_only, vxA, vyA, vzA - 1) &&
                        cbphys_pyr_solid_at(dir_A, hdr_A, bdim_A, solid_only, vxA, vyA, vzA + 1)) {
                        continue;
                    }

                    const double pxA = (double)vxA + 0.5;
                    const double pyA = (double)vyA + 0.5;
                    const double pzA = (double)vzA + 0.5;
                    const double bxL = oBLx + pxA * eBxx + pyA * eByx + pzA * eBzx;
                    const double byL = oBLy + pxA * eBxy + pyA * eByy + pzA * eBzy;
                    const double bzL = oBLz + pxA * eBxz + pyA * eByz + pzA * eBzz;
                    const double fvxB = bxL * inv_vs_B + half_B;
                    const double fvyB = byL * inv_vs_B + half_B;
                    const double fvzB = bzL * inv_vs_B + half_B;
                    int vxB = (int)floor(fvxB), vyB = (int)floor(fvyB), vzB = (int)floor(fvzB);

                    const double wx = oAWx + pxA * eAxx + pyA * eAyx + pzA * eAzx;
                    const double wy = oAWy + pxA * eAxy + pyA * eAyy + pzA * eAzy;
                    const double wz = oAWz + pxA * eAxz + pyA * eAyz + pzA * eAzz;
                    const double relx = wx - pose_B[0], rely = wy - pose_B[1], relz = wz - pose_B[2];

                    if (cbphys_pyr_solid_at(dir_B, hdr_B, bdim_B, solid_only, vxB, vyB, vzB)) {
                        int s_nx = cbphys_pyr_solid_at(dir_B, hdr_B, bdim_B, solid_only, vxB - 1, vyB, vzB);
                        int s_px = cbphys_pyr_solid_at(dir_B, hdr_B, bdim_B, solid_only, vxB + 1, vyB, vzB);
                        int s_ny = cbphys_pyr_solid_at(dir_B, hdr_B, bdim_B, solid_only, vxB, vyB - 1, vzB);
                        int s_py = cbphys_pyr_solid_at(dir_B, hdr_B, bdim_B, solid_only, vxB, vyB + 1, vzB);
                        int s_nz = cbphys_pyr_solid_at(dir_B, hdr_B, bdim_B, solid_only, vxB, vyB, vzB - 1);
                        int s_pz = cbphys_pyr_solid_at(dir_B, hdr_B, bdim_B, solid_only, vxB, vyB, vzB + 1);

                        /* Measure exact sub-voxel distance to nearest exposed air face of `vxB`! */
                        double fx = fvxB - (double)vxB;
                        double fy = fvyB - (double)vyB;
                        double fz = fvzB - (double)vzB;
                        double best_d = 1.0e30;
                        double fnx = 0.0, fny = 0.0, fnz = 0.0;
                        if (!s_nx && fx * vs_B < best_d)         { best_d = fx * vs_B;         fnx = -1.0; fny =  0.0; fnz =  0.0; }
                        if (!s_px && (1.0 - fx) * vs_B < best_d) { best_d = (1.0 - fx) * vs_B; fnx =  1.0; fny =  0.0; fnz =  0.0; }
                        if (!s_ny && fy * vs_B < best_d)         { best_d = fy * vs_B;         fnx =  0.0; fny = -1.0; fnz =  0.0; }
                        if (!s_py && (1.0 - fy) * vs_B < best_d) { best_d = (1.0 - fy) * vs_B; fnx =  0.0; fny =  1.0; fnz =  0.0; }
                        if (!s_nz && fz * vs_B < best_d)         { best_d = fz * vs_B;         fnx =  0.0; fny =  0.0; fnz = -1.0; }
                        if (!s_pz && (1.0 - fz) * vs_B < best_d) { best_d = (1.0 - fz) * vs_B; fnx =  0.0; fny =  0.0; fnz =  1.0; }

                        double gx = (double)(s_nx - s_px);
                        double gy = (double)(s_ny - s_py);
                        double gz = (double)(s_nz - s_pz);
                        double gl = sqrt(gx*gx + gy*gy + gz*gz);
                        double nwx, nwy, nwz;
                        int open_faces = (!s_nx) + (!s_px) + (!s_ny) + (!s_py) + (!s_nz) + (!s_pz);
                        if (open_faces == 1) {
                            /* Flat voxel wall -> exact face normal prevents stair-step snagging */
                            cbphys_qrot(&pose_B[3], fnx, fny, fnz, &nwx, &nwy, &nwz);
                        } else if (gl > 1.0e-6) {
                            cbphys_qrot(&pose_B[3], gx / gl, gy / gl, gz / gl, &nwx, &nwy, &nwz);
                        } else {
                            double rl = sqrt(relx*relx + rely*rely + relz*relz);
                            if (rl > 1.0e-9) { nwx = relx / rl; nwy = rely / rl; nwz = relz / rl; }
                            else { nwx = 0.0; nwy = 1.0; nwz = 0.0; }
                        }

                        double pen = ((best_d < 1.0e20) ? best_d : (0.5 * vs_B)) + 0.5 * vs_A;
                        if (pen < 0.001 * vs_A) pen = 0.001 * vs_A;
                        if (pen > 1.5 * vs_B)   pen = 1.5 * vs_B;

                        double* dst = &out_contacts[n_out * 7];
                        dst[0] = wx;
                        dst[1] = wy;
                        dst[2] = wz;
                        dst[3] = nwx * normal_sign;
                        dst[4] = nwy * normal_sign;
                        dst[5] = nwz * normal_sign;
                        dst[6] = pen;
                        n_out++;
                    } else {
                        /* Outer `0.5 * vs_A` voxel-skin test (`C^0`-continuous with inner sub-voxel branch!):
                         * Since `vs_A <= vs_B`, `h_rat = 0.5 * vs_A / vs_B <= 0.5` spans at most 2 cells/axis. */
                        const double rad_skin = 0.5 * vs_A;
                        const double h_rat    = rad_skin / vs_B;
                        int x0 = (int)floor(fvxB - h_rat), x1 = (int)floor(fvxB + h_rat);
                        int y0 = (int)floor(fvyB - h_rat), y1 = (int)floor(fvyB + h_rat);
                        int z0 = (int)floor(fvzB - h_rat), z1 = (int)floor(fvzB + h_rat);
                        double best_d2 = rad_skin * rad_skin;
                        double best_dx = 0.0, best_dy = 0.0, best_dz = 0.0;
                        int    hit_skin = 0;

                        for (int cz = z0; cz <= z1; cz++) {
                            for (int cy = y0; cy <= y1; cy++) {
                                for (int cx = x0; cx <= x1; cx++) {
                                    if (!cbphys_pyr_solid_at(dir_B, hdr_B, bdim_B, solid_only, cx, cy, cz)) continue;
                                    double bmin_x = ((double)cx - half_B) * vs_B, bmax_x = bmin_x + vs_B;
                                    double bmin_y = ((double)cy - half_B) * vs_B, bmax_y = bmin_y + vs_B;
                                    double bmin_z = ((double)cz - half_B) * vs_B, bmax_z = bmin_z + vs_B;
                                    double px = (bxL < bmin_x) ? bmin_x : ((bxL > bmax_x) ? bmax_x : bxL);
                                    double py = (byL < bmin_y) ? bmin_y : ((byL > bmax_y) ? bmax_y : byL);
                                    double pz = (bzL < bmin_z) ? bmin_z : ((bzL > bmax_z) ? bmax_z : bzL);
                                    double sdx = bxL - px, sdy = byL - py, sdz = bzL - pz;
                                    double d2 = sdx*sdx + sdy*sdy + sdz*sdz;
                                    if (d2 < best_d2 && d2 > 1.0e-24) {
                                        best_d2  = d2;
                                        best_dx  = sdx;
                                        best_dy  = sdy;
                                        best_dz  = sdz;
                                        hit_skin = 1;
                                    }
                                }
                            }
                        }

                        if (hit_skin) {
                            double dist = sqrt(best_d2);
                            double invd = 1.0 / dist;
                            double nwx, nwy, nwz;
                            cbphys_qrot(&pose_B[3], best_dx * invd, best_dy * invd, best_dz * invd, &nwx, &nwy, &nwz);
                            double pen = rad_skin - dist;
                            if (pen > 1.0e-7 * vs_A) {
                                double* dst = &out_contacts[n_out * 7];
                                dst[0] = wx - nwx * dist;
                                dst[1] = wy - nwy * dist;
                                dst[2] = wz - nwz * dist;
                                dst[3] = nwx * normal_sign;
                                dst[4] = nwy * normal_sign;
                                dst[5] = nwz * normal_sign;
                                dst[6] = pen;
                                n_out++;
                            }
                        }
                    }
                }
            }
        }
    }
    return n_out;
}

/* Scale-order-symmetric narrowphase wrapper: always marches the finer-voxel body (`vs_fine <= vs_coarse`)
 * and flips contact normals so `normal` always points from `B -> A` (pushing `A` out of `B`)! */
static inline int cbphys_collide_pyramids(
    const uint32_t* dir_A, const uint32_t* hdr_A, int bdim_A, const double pose_A[12],
    const uint32_t* dir_B, const uint32_t* hdr_B, int bdim_B, const double pose_B[12],
    int solid_only,
    int max_contacts,
    double* out_contacts
) {
    if (pose_A[11] <= pose_B[11]) {
        return cbphys_collide_pyramids_fine_into_coarse(
            dir_A, hdr_A, bdim_A, pose_A,
            dir_B, hdr_B, bdim_B, pose_B,
            solid_only, max_contacts, 1.0, out_contacts);
    } else {
        return cbphys_collide_pyramids_fine_into_coarse(
            dir_B, hdr_B, bdim_B, pose_B,
            dir_A, hdr_A, bdim_A, pose_A,
            solid_only, max_contacts, -1.0, out_contacts);
    }
}

/* ============================================================================
 * 4. 1D `SWAR` Axis-Projection Tight Bounds & Void-Slab Bisect Pre-Filter
 *    Projects a `PyramidBlas64` (`dim <= 256`) onto 3 x 256-bit axis bitmasks
 *    in pure 64-bit register ops; writes `out_bounds[9]`:
 *      `[empty_flag, min_x, max_x, min_y, max_y, min_z, max_z, split_axis, split_coord]`
 *    (`split_axis == -1` if contiguous on all 3 axes; `0/1/2` if a void slab bisects!)
 * ============================================================================ */
static inline void cbphys_axis_project_pyramid(
    const uint32_t* dir,
    const uint32_t* hdr_words,
    int bdim,
    int solid_only,
    int out_info[9]
) {
    uint64_t px[4] = {0, 0, 0, 0};
    uint64_t py[4] = {0, 0, 0, 0};
    uint64_t pz[4] = {0, 0, 0, 0};

    for (int bz = 0; bz < bdim; bz++) {
        for (int by = 0; by < bdim; by++) {
            for (int bx = 0; bx < bdim; bx++) {
                uint32_t slot = dir[(bz * bdim + by) * bdim + bx];
                if (slot == 0u) continue;
                uint64_t px4 = 0ULL, py4 = 0ULL, pz4 = 0ULL;
                if ((slot & CBPHYS_FOLD_BIT) != 0u) {
                    if (solid_only && ((slot & CBPHYS_FOLD_PHASE_MSK) != 0u)) continue;
                    px4 = 0xFULL; py4 = 0xFULL; pz4 = 0xFULL;
                } else {
                    uint32_t pid = slot & CBPHYS_PAYLOAD30;
                    uint64_t m = solid_only
                        ? cbphys_pack64(hdr_words[pid * 8u + 2u], hdr_words[pid * 8u + 3u])
                        : cbphys_pack64(hdr_words[pid * 8u + 0u], hdr_words[pid * 8u + 1u]);
                    if (m == 0ULL) continue;
                    uint64_t m16 = (m | (m >> 16) | (m >> 32) | (m >> 48)) & 0xFFFFULL;
                    px4 = (m16 | (m16 >> 4) | (m16 >> 8) | (m16 >> 12)) & 0xFULL;
                    py4 = ((m16 & 0x000FULL) ? 1ULL : 0ULL)
                        | (((m16 & 0x00F0ULL) ? 1ULL : 0ULL) << 1)
                        | (((m16 & 0x0F00ULL) ? 1ULL : 0ULL) << 2)
                        | (((m16 & 0xF000ULL) ? 1ULL : 0ULL) << 3);
                    pz4 = ((m & 0xFFFFULL) ? 1ULL : 0ULL)
                        | ((((m >> 16) & 0xFFFFULL) ? 1ULL : 0ULL) << 1)
                        | ((((m >> 32) & 0xFFFFULL) ? 1ULL : 0ULL) << 2)
                        | ((((m >> 48) & 0xFFFFULL) ? 1ULL : 0ULL) << 3);
                }
                int vx0 = bx * 4, vy0 = by * 4, vz0 = bz * 4;
                px[vx0 >> 6] |= (px4 << (vx0 & 63));
                py[vy0 >> 6] |= (py4 << (vy0 & 63));
                pz[vz0 >> 6] |= (pz4 << (vz0 & 63));
            }
        }
    }

    const uint64_t* axes[3] = { px, py, pz };
    int mins[3] = {-1, -1, -1}, maxs[3] = {-1, -1, -1};
    int split_ax = -1, split_c = -1;
    int dim = bdim * 4;

    for (int a = 0; a < 3; a++) {
        for (int c = 0; c < dim; c++) {
            int bit = (int)((axes[a][c >> 6] >> (c & 63)) & 1ULL);
            if (bit) {
                if (mins[a] < 0) mins[a] = c;
                maxs[a] = c;
            }
        }
        if (mins[a] < 0) {
            out_info[0] = 1; /* empty */
            for (int k = 1; k < 7; k++) out_info[k] = 0;
            out_info[7] = -1; out_info[8] = -1;
            return;
        }
        if (split_ax < 0) {
            for (int c = mins[a] + 1; c < maxs[a]; c++) {
                int bit = (int)((axes[a][c >> 6] >> (c & 63)) & 1ULL);
                if (!bit) { split_ax = a; split_c = c; break; }
            }
        }
    }

    out_info[0] = 0;
    out_info[1] = mins[0]; out_info[2] = maxs[0];
    out_info[3] = mins[1]; out_info[4] = maxs[1];
    out_info[5] = mins[2]; out_info[6] = maxs[2];
    out_info[7] = split_ax;
    out_info[8] = split_c;
}

/* Solve regularized 3x3 symmetric positive-(semi)definite Delassus system `K * x = rhs` */
static inline void cbphys_solve_sym3x3(const double K[9], const double rhs[3], double out_x[3]) {
    double tr  = fabs(K[0]) + fabs(K[4]) + fabs(K[8]);
    double reg = fmax(1.0e-28, 1.0e-10 * tr);
    double Kr[9] = {
        K[0] + reg, K[1],       K[2],
        K[3],       K[4] + reg, K[5],
        K[6],       K[7],       K[8] + reg
    };
    double inv[9];
    cbphys_invert_3x3(Kr, inv);
    out_x[0] = inv[0] * rhs[0] + inv[1] * rhs[1] + inv[2] * rhs[2];
    out_x[1] = inv[3] * rhs[0] + inv[4] * rhs[1] + inv[5] * rhs[2];
    out_x[2] = inv[6] * rhs[0] + inv[7] * rhs[1] + inv[8] * rhs[2];
}

/* ============================================================================
 * 5. Tight-Fit `sdf_q8` Island Upsampler (`2x..8x` Finer `voxel_size` per
 *    Cleave/Whittle) & `2x` Rim Box Expander for `64^3` `PyramidBlas64`
 *    - Preserves full 30-bit solid voxel attributes (`mat_u8 | sdf_q8 | temp_q7 | damage_q5`)
 *    - Folds uniform interior `4x4x4` bricks into `FOLD_BIT` (`0` RingPool slots!)
 * ============================================================================ */
static inline int cbphys_plan_tight_refinement(
    int min_vx, int max_vx,
    int min_vy, int max_vy,
    int min_vz, int max_vz,
    int par_dim, double par_vs, int is_single_carve,
    double* out_plan5
) {
    if (!out_plan5) return 0;
    out_plan5[0] = par_vs;
    out_plan5[1] = 0.0;
    out_plan5[2] = 0.0;
    out_plan5[3] = 0.0;
    out_plan5[4] = 0.5 * (double)par_dim * par_vs;

    if (par_dim <= 0 || par_vs <= 1.0e-75 || min_vx > max_vx || min_vy > max_vy || min_vz > max_vz) {
        return 0;
    }

    double par_span = (double)par_dim * par_vs;
    double hext_par = 0.5 * par_span;

    double mnx = -hext_par + (double)min_vx * par_vs;
    double mxx = -hext_par + (double)(max_vx + 1) * par_vs;
    double mny = -hext_par + (double)min_vy * par_vs;
    double mxy = -hext_par + (double)(max_vy + 1) * par_vs;
    double mnz = -hext_par + (double)min_vz * par_vs;
    double mxz = -hext_par + (double)(max_vz + 1) * par_vs;

    double sx = mxx - mnx;
    double sy = mxy - mny;
    double sz = mxz - mnz;
    double raw_span = fmax(sx, fmax(sy, sz));
    if (raw_span <= 0.0) return 0;

    double pad_span = raw_span * 1.32 + 3.0 * par_vs;
    double thresh   = (is_single_carve != 0) ? (0.46 * par_span) : (0.78 * par_span);
    if (pad_span >= thresh) return 0;

    double min_vs = fmax(1.0e-78, par_vs * 0.125);
    double new_vs = fmin(par_vs * 0.92, fmax(min_vs, pad_span / 64.0));
    if (new_vs >= par_vs * 0.96) return 0;

    double hdiag = fmax(3.5 * new_vs, 0.55 * sqrt(sx * sx + sy * sy + sz * sz) + 1.5 * new_vs);
    out_plan5[0] = new_vs;
    out_plan5[1] = 0.5 * (mnx + mxx);
    out_plan5[2] = 0.5 * (mny + mxy);
    out_plan5[3] = 0.5 * (mnz + mxz);
    out_plan5[4] = hdiag;
    return 1;
}

static inline float cbphys_sample_parent_trilinear(
    const uint32_t* dir, const uint32_t* headers, const uint32_t* pool_cells,
    int dim, int bdim,
    float ux, float uy, float uz,
    bool downsample_mode,
    uint8_t* out_mat, float* out_temp_k, int* out_dq5
) {
    int ix0 = (int)floorf(ux);
    int iy0 = (int)floorf(uy);
    int iz0 = (int)floorf(uz);
    float fx = ux - (float)ix0;
    float fy = uy - (float)iy0;
    float fz = uz - (float)iz0;

    float   d[8];
    float   best_d   = 1.0e9f;
    uint8_t best_mat = 1u;
    float   w_sum    = 0.0f;
    float   tk_sum   = 0.0f;
    int     max_dq   = 0;
    float   min_d8   = 1.45f;

    for (int dz = 0; dz < 2; dz++) {
        int vz = iz0 + dz;
        float wz = (dz == 0) ? (1.0f - fz) : fz;
        for (int dy = 0; dy < 2; dy++) {
            int vy = iy0 + dy;
            float wyz = wz * ((dy == 0) ? (1.0f - fy) : fy);
            for (int dx = 0; dx < 2; dx++) {
                int vx = ix0 + dx;
                int c  = (dz << 2) | (dy << 1) | dx;
                float w = wyz * ((dx == 0) ? (1.0f - fx) : fx);
                uint32_t raw = cblas_pyramid_get_u32(dir, headers, pool_cells, dim, bdim, vx, vy, vz);
                float dv = 1.45f;
                if (raw != 0u) {
                    dv = cblas_decode_sdf_q8(raw);
                    uint8_t m = (uint8_t)(raw & 0xFFu);
                    if (m == 0u) m = 1u;
                    float score = dv - 0.12f * w;
                    if (score < best_d) {
                        best_d   = score;
                        best_mat = m;
                    }
                    if (dv <= 0.35f) {
                        float sw = fmaxf(0.05f, w);
                        w_sum  += sw;
                        tk_sum += sw * cblas_get_voxel_temp_k(raw);
                        int dq = cblas_get_voxel_damage_q5(raw);
                        if (dq > max_dq) max_dq = dq;
                    }
                }
                if (dv < min_d8) min_d8 = dv;
                d[c] = dv;
            }
        }
    }

    *out_mat    = best_mat;
    *out_temp_k = (w_sum > 1.0e-5f) ? (tk_sum / w_sum) : 295.0f;
    *out_dq5    = max_dq;

    float c00 = d[0] + fx * (d[1] - d[0]);
    float c10 = d[2] + fx * (d[3] - d[2]);
    float c01 = d[4] + fx * (d[5] - d[4]);
    float c11 = d[6] + fx * (d[7] - d[6]);
    float c0  = c00 + fy * (c10 - c00);
    float c1  = c01 + fy * (c11 - c01);
    float d_tri = c0 + fz * (c1 - c0);

    if (downsample_mode && d_tri > 0.0f && min_d8 <= -0.15f) {
        return fminf(d_tri, min_d8 + 0.72f);
    }
    return d_tri;
}

static inline int cbphys_eval_resampled_brick(
    const uint32_t* src_dir, const uint32_t* src_hdr, const uint32_t* pool_cells,
    int src_dim, int src_bdim,
    double par_vs, double bcx, double bcy, double bcz, double new_vs,
    int add_cleave_facets,
    int dst_bx, int dst_by, int dst_bz,
    uint32_t* out_info5, uint32_t* out_words64
) {
    if (!src_dir || !src_hdr || !pool_cells || !out_info5 || !out_words64) return 0;
    if (par_vs <= 1.0e-78 || new_vs <= 1.0e-78) return 0;

    const double hext_par = 0.5 * (double)src_dim * par_vs;
    const double hext_new = 32.0 * new_vs;
    const double inv_pv   = 1.0 / par_vs;
    const double inv_nv   = 1.0 / new_vs;

    double b_mnx = bcx - hext_new + (double)(dst_bx * 4) * new_vs;
    double b_mny = bcy - hext_new + (double)(dst_by * 4) * new_vs;
    double b_mnz = bcz - hext_new + (double)(dst_bz * 4) * new_vs;
    double b_spn = 4.0 * new_vs;
    double halo_m = 1.35 * fmax(par_vs, new_vs);

    int pvx0 = (int)floor((b_mnx - halo_m + hext_par) * inv_pv) - 1;
    int pvy0 = (int)floor((b_mny - halo_m + hext_par) * inv_pv) - 1;
    int pvz0 = (int)floor((b_mnz - halo_m + hext_par) * inv_pv) - 1;
    int pvx1 = (int)floor((b_mnx + b_spn + halo_m + hext_par) * inv_pv) + 1;
    int pvy1 = (int)floor((b_mny + b_spn + halo_m + hext_par) * inv_pv) + 1;
    int pvz1 = (int)floor((b_mnz + b_spn + halo_m + hext_par) * inv_pv) + 1;

    if (pvx1 < 0 || pvx0 >= src_dim ||
        pvy1 < 0 || pvy0 >= src_dim ||
        pvz1 < 0 || pvz0 >= src_dim) {
        return 0;
    }

    int sbx0 = (pvx0 < 0) ? 0 : (pvx0 >> 2);
    int sby0 = (pvy0 < 0) ? 0 : (pvy0 >> 2);
    int sbz0 = (pvz0 < 0) ? 0 : (pvz0 >> 2);
    int sbx1 = (pvx1 >= src_dim) ? (src_bdim - 1) : (pvx1 >> 2);
    int sby1 = (pvy1 >= src_dim) ? (src_bdim - 1) : (pvy1 >> 2);
    int sbz1 = (pvz1 >= src_dim) ? (src_bdim - 1) : (pvz1 >> 2);

    bool any_parent_brick = false;
    for (int bz = sbz0; bz <= sbz1 && !any_parent_brick; bz++) {
        for (int by = sby0; by <= sby1 && !any_parent_brick; by++) {
            int row = (bz * src_bdim + by) * src_bdim;
            for (int bx = sbx0; bx <= sbx1; bx++) {
                if (src_dir[row + bx] != 0u) {
                    any_parent_brick = true;
                    break;
                }
            }
        }
    }
    if (!any_parent_brick) return 0;

    const bool   upsamp = (new_vs < 0.85 * par_vs);
    const bool   downsp = (new_vs > 1.05 * par_vs);
    const double freq   = 2.15 * inv_nv;

    uint32_t occ_lo = 0u, occ_hi = 0u;
    uint32_t sol_lo = 0u, sol_hi = 0u;
    uint32_t first_w = 0u;
    bool     can_fold = true;

    for (int lz = 0; lz < 4; lz++) {
        double pz = b_mnz + ((double)lz + 0.5) * new_vs;
        float  uz = (float)((pz + hext_par) * inv_pv - 0.5);
        for (int ly = 0; ly < 4; ly++) {
            double py = b_mny + ((double)ly + 0.5) * new_vs;
            float  uy = (float)((py + hext_par) * inv_pv - 0.5);
            for (int lx = 0; lx < 4; lx++) {
                double px = b_mnx + ((double)lx + 0.5) * new_vs;
                float  ux = (float)((px + hext_par) * inv_pv - 0.5);
                int    bit = cblas_child_bit(lx, ly, lz);

                uint8_t mat = 1u;
                float   tk  = 295.0f;
                int     dq5 = 0;
                float   d_pv = cbphys_sample_parent_trilinear(
                    src_dir, src_hdr, pool_cells, src_dim, src_bdim,
                    ux, uy, uz, downsp, &mat, &tk, &dq5);
                double  d_met = (double)d_pv * par_vs;

                if (upsamp && add_cleave_facets != 0 &&
                    (mat == 1u || mat == 4u || mat == 8u) && fabsf(d_pv) < 1.35f) {
                    double qx = px * freq, qy = py * freq, qz = pz * freq;
                    double crag = sin(qx + 1.65 * cos(qy)) * cos(qy + 1.65 * sin(qz)) * sin(qz + 1.65 * cos(qx));
                    double gate = 1.0 - ((double)fabsf(d_pv) / 1.35);
                    d_met += 0.18 * (par_vs - new_vs) * gate * crag;
                }

                float d_nv = (float)(d_met * inv_nv);
                if (d_nv <= 1.18f) {
                    uint32_t w = cblas_pack_solid_full_voxel((uint32_t)(mat > 0u ? mat : 1u), d_nv, tk, dq5);
                    out_words64[bit] = w;
                    uint32_t msk = 1u << (uint32_t)(bit & 31);
                    if (bit < 32) occ_lo |= msk; else occ_hi |= msk;
                    if (d_nv <= 0.0f) {
                        if (bit < 32) sol_lo |= msk; else sol_hi |= msk;
                        if (first_w == 0u) first_w = w;
                        else if (w != first_w) can_fold = false;
                    } else {
                        can_fold = false;
                    }
                } else {
                    out_words64[bit] = 0u;
                    can_fold = false;
                }
            }
        }
    }

    if (occ_lo == 0u && occ_hi == 0u) return 0;

    out_info5[0] = occ_lo;
    out_info5[1] = occ_hi;
    out_info5[2] = sol_lo;
    out_info5[3] = sol_hi;
    out_info5[4] = first_w;

    if (can_fold && first_w != 0u &&
        occ_lo == 0xFFFFFFFFu && occ_hi == 0xFFFFFFFFu &&
        sol_lo == 0xFFFFFFFFu && sol_hi == 0xFFFFFFFFu) {
        return 2;
    }
    return 1;
}

#endif /* CARP_BLAS_PHYS_BITS_H */
